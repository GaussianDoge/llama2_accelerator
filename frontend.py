#!/usr/bin/env python3
"""PYNQ-Z2 ARM CPU frontend for the Stories260K FPGA accelerator.

Handles:
  1. Pure-Python BPE tokenization and detokenization using tok512.bin
     (exact parity with llama2.c's build_tokenizer / encode / decode).
  2. AXI4-Lite MMIO driver matching axi_lite_accel.sv (greedy mode on FPGA
     or optional temperature/top-p sampling on the ARM CPU).
  3. Built-in --mock mode to verify the tokenizer and register handshake
     without hardware.

Example usage on PYNQ-Z2:
  sudo python3 pynq_frontend.py --bitstream stories260k.bit --ip axi_lite_accel_0 \
      --tokenizer tok512.bin --prompt "Once upon a time" --max-new 32

Example local self-test (no FPGA required):
  python3 pynq_frontend.py --mock --tokenizer llama2/tok512.bin --prompt "" --max-new 8
"""

from __future__ import annotations

import argparse
import math
import random
import re
import struct
import sys
import time
from pathlib import Path
from typing import Iterator

# AXI4-Lite register byte offsets (must match axi_lite_accel.sv)
REG_CTRL         = 0x00  # [0] START, [1] SAMPLE_ON_ARM, [2] SOFT_RST
REG_CONFIG       = 0x04  # Low bytes [7:0] PROMPT_LEN, [15:8] MAX_NEW
                         # High bits [17:16] PROMPT_LEN, [19:18] MAX_NEW
REG_STATUS       = 0x08  # [0] BUSY, [1] DONE_STICKY, [2] ERROR, [3] START_READY,
                         # [4] PROMPT_READY, [5] OUT_VALID, [6] SAMPLE_REQUEST
REG_PROMPT_TOKEN = 0x0C  # [8:0] prompt token ID
REG_OUT_TOKEN    = 0x10  # [8:0] out_token, [31] out_valid (pop-on-read)
REG_SAMPLE_TOKEN = 0x14  # [8:0] ARM-sampled token ID
REG_LOGIT_ADDR   = 0x18  # [8:0] logit index 0..511
REG_LOGIT_DATA   = 0x1C  # [31:0] signed Q16.16 logit

STATUS_BUSY           = 1 << 0
STATUS_DONE           = 1 << 1
STATUS_ERROR          = 1 << 2
STATUS_START_READY    = 1 << 3
STATUS_PROMPT_READY   = 1 << 4
STATUS_OUT_VALID      = 1 << 5
STATUS_SAMPLE_REQUEST = 1 << 6

BOS_ID = 1
MAX_CONTEXT = 512
VOCAB_SIZE = 512


class Tokenizer:
    """Pure-Python llama2.c binary tokenizer (compatible with tok512.bin)."""

    _BYTE_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")

    def __init__(self, path: Path, vocab_size: int = VOCAB_SIZE) -> None:
        raw = path.read_bytes()
        off = 0
        (self.max_token_length,) = struct.unpack_from("<i", raw, off)
        off += 4

        self.vocab: list[str] = []
        self.scores: list[float] = []
        self.str_to_id: dict[str, int] = {}

        for i in range(vocab_size):
            (score, length) = struct.unpack_from("<fi", raw, off)
            off += 8
            piece = raw[off : off + length].decode("utf-8", errors="replace")
            off += length
            self.scores.append(score)
            self.vocab.append(piece)
            self.str_to_id[piece] = i

    def encode(self, text: str, bos: bool = True, eos: bool = False) -> list[int]:
        tokens: list[int] = []
        if bos:
            tokens.append(BOS_ID)
        if text:
            space_id = self.str_to_id.get(" ")
            if space_id is not None:
                tokens.append(space_id)

        for ch in text:
            tid = self.str_to_id.get(ch)
            if tid is not None:
                tokens.append(tid)
            else:
                for b in ch.encode("utf-8"):
                    tokens.append(b + 3)

        # Greedy BPE merge matching llama2.c
        while len(tokens) >= 2:
            best_score = -1e10
            best_id = -1
            best_idx = -1
            for i in range(len(tokens) - 1):
                merged = self.vocab[tokens[i]] + self.vocab[tokens[i + 1]]
                tid = self.str_to_id.get(merged)
                if tid is not None and self.scores[tid] > best_score:
                    best_score = self.scores[tid]
                    best_id = tid
                    best_idx = i
            if best_idx == -1:
                break
            tokens[best_idx] = best_id
            del tokens[best_idx + 1]

        if eos:
            tokens.append(2)
        return tokens

    def decode(self, prev_token: int, token: int) -> str:
        piece = self.vocab[token]
        if prev_token == BOS_ID and piece.startswith(" "):
            piece = piece[1:]
        m = self._BYTE_RE.match(piece)
        if m:
            b = int(m.group(1), 16)
            return chr(b) if (32 <= b <= 126 or b in (9, 10, 13)) else ""
        return piece


def sample_logits(logits_f32: list[float], temperature: float, topp: float) -> int:
    """Greedy, temperature, or top-p (nucleus) sampler matching llama2.c."""
    if temperature <= 0.0:
        return max(range(len(logits_f32)), key=lambda i: (logits_f32[i], -i))

    scaled = [v / temperature for v in logits_f32]
    m = max(scaled)
    exps = [math.exp(v - m) for v in scaled]
    s = sum(exps)
    probs = [e / s for e in exps]

    if 0.0 < topp < 1.0:
        cutoff = (1.0 - topp) / (len(probs) - 1)
        cands = sorted(((p, i) for i, p in enumerate(probs) if p >= cutoff), reverse=True)
        cum = 0.0
        kept: list[tuple[float, int]] = []
        for p, i in cands:
            kept.append((p, i))
            cum += p
            if cum > topp:
                break
        r = random.random() * cum
        acc = 0.0
        for p, i in kept:
            acc += p
            if r < acc:
                return i
        return kept[-1][1]

    r = random.random()
    acc = 0.0
    for i, p in enumerate(probs):
        acc += p
        if r < acc:
            return i
    return len(probs) - 1


class MockMMIO:
    """Software mock of axi_lite_accel.sv returning the ISA.md bring-up tokens."""

    BRINGUP_TOKENS = [403, 407, 261, 378, 432, 383, 286, 261]

    def __init__(self) -> None:
        self.prompt_len = 1
        self.max_new = 8
        self.sample_on_arm = False
        self.busy = False
        self.done = False
        self.error = False
        self.prompts: list[int] = []
        self.outputs: list[int] = []

    def write(self, offset: int, value: int) -> None:
        if offset == REG_CTRL:
            if value & 4:  # SOFT_RST
                self.busy = self.done = self.error = False
                self.prompts.clear()
                self.outputs.clear()
                return
            self.sample_on_arm = bool(value & 2)
            if value & 1:  # START
                if self.prompt_len == 0 or self.prompt_len > MAX_CONTEXT:
                    self.error = True
                    self.done = True
                    self.busy = False
                else:
                    self.error = False
                    self.done = False
                    self.busy = True
                    self.prompts.clear()
                    self.outputs.clear()
        elif offset == REG_CONFIG:
            self.prompt_len = (value & 0xFF) | ((value >> 8) & 0x300)
            self.max_new = ((value >> 8) & 0xFF) | ((value >> 10) & 0x300)
        elif offset == REG_STATUS:
            if value & STATUS_DONE:
                self.done = False
        elif offset == REG_PROMPT_TOKEN:
            self.prompts.append(value & 0x1FF)
            if len(self.prompts) == self.prompt_len:
                n_emit = min(self.max_new, MAX_CONTEXT - self.prompt_len + 1)
                self.outputs = [
                    self.BRINGUP_TOKENS[i % len(self.BRINGUP_TOKENS)]
                    for i in range(n_emit)
                ]
                if not self.outputs:
                    self.busy = False
                    self.done = True

    def read(self, offset: int) -> int:
        if offset == REG_STATUS:
            st = 0
            if self.busy:
                st |= STATUS_BUSY
            if self.done:
                st |= STATUS_DONE
            if self.error:
                st |= STATUS_ERROR
            if not self.busy:
                st |= STATUS_START_READY
            if self.busy and len(self.prompts) < self.prompt_len:
                st |= STATUS_PROMPT_READY
            if self.busy and self.outputs:
                st |= STATUS_OUT_VALID
            return st
        if offset == REG_OUT_TOKEN:
            if self.busy and self.outputs:
                tok = self.outputs.pop(0)
                if not self.outputs:
                    self.busy = False
                    self.done = True
                return (1 << 31) | tok
            return 0
        return 0


class AcceleratorDriver:
    """AXI4-Lite MMIO driver for axi_lite_accel.sv."""

    def __init__(self, mmio, timeout_s: float = 10.0) -> None:
        self.mmio = mmio
        self.timeout_s = timeout_s

    def reset(self) -> None:
        self.mmio.write(REG_CTRL, 1 << 2)  # assert SOFT_RST
        self.mmio.write(REG_CTRL, 0)       # release SOFT_RST

    def _read_logits_f32(self) -> list[float]:
        logits: list[float] = []
        for idx in range(VOCAB_SIZE):
            self.mmio.write(REG_LOGIT_ADDR, idx)
            raw = self.mmio.read(REG_LOGIT_DATA)
            if raw & 0x8000_0000:
                raw -= 0x1_0000_0000
            logits.append(raw / 65536.0)
        return logits

    def run_tokens(
        self,
        prompt_tokens: list[int],
        max_new: int = 32,
        sample_on_arm: bool = False,
        temperature: float = 0.0,
        topp: float = 0.9,
    ) -> Iterator[int]:
        prompt_len = len(prompt_tokens)
        if not (1 <= prompt_len <= MAX_CONTEXT):
            raise ValueError(f"Prompt length must be 1..{MAX_CONTEXT}, got {prompt_len}")
        if not (0 <= max_new <= MAX_CONTEXT):
            raise ValueError(f"max_new must be 0..{MAX_CONTEXT}, got {max_new}")

        deadline = time.monotonic() + self.timeout_s
        while not (self.mmio.read(REG_STATUS) & STATUS_START_READY):
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out waiting for accelerator start_ready")

        config = (prompt_len & 0xFF) | ((max_new & 0xFF) << 8)
        config |= ((prompt_len & 0x300) << 8) | ((max_new & 0x300) << 10)
        self.mmio.write(REG_CONFIG, config)
        ctrl = 1 | ((1 << 1) if sample_on_arm else 0)
        self.mmio.write(REG_CTRL, ctrl)

        # Stream prompt token IDs (prefill)
        for tid in prompt_tokens:
            while not (self.mmio.read(REG_STATUS) & STATUS_PROMPT_READY):
                st = self.mmio.read(REG_STATUS)
                if st & STATUS_ERROR:
                    raise RuntimeError("Accelerator reported invalid configuration error")
                if time.monotonic() > deadline:
                    raise TimeoutError("Timed out waiting for prompt_ready")
            self.mmio.write(REG_PROMPT_TOKEN, tid & 0x1FF)

        # Stream generated token IDs (decode)
        while True:
            st = self.mmio.read(REG_STATUS)
            if st & STATUS_ERROR:
                raise RuntimeError("Accelerator reported error during execution")

            if sample_on_arm and (st & STATUS_SAMPLE_REQUEST):
                logits = self._read_logits_f32()
                picked = sample_logits(logits, temperature, topp)
                self.mmio.write(REG_SAMPLE_TOKEN, picked & 0x1FF)
                continue

            if st & STATUS_OUT_VALID:
                word = self.mmio.read(REG_OUT_TOKEN)
                if word & 0x8000_0000:
                    yield word & 0x1FF
                continue

            if st & STATUS_DONE:
                self.mmio.write(REG_STATUS, STATUS_DONE)  # W1C
                break

            if time.monotonic() > deadline:
                raise TimeoutError("Timed out waiting for generated tokens")


def open_mmio(bitstream: str | None, ip_name: str, mock: bool):
    if mock:
        return MockMMIO()
    if not bitstream:
        raise ValueError("Provide --bitstream <file.bit> or use --mock")
    from pynq import Overlay  # type: ignore

    ol = Overlay(bitstream)
    return getattr(ol, ip_name).mmio


def generate_and_print(
    driver: AcceleratorDriver,
    tok: Tokenizer,
    prompt: str,
    max_new: int,
    sample_on_arm: bool,
    temperature: float,
    topp: float,
) -> list[int]:
    prompt_ids = tok.encode(prompt, bos=True, eos=False)
    if len(prompt_ids) > MAX_CONTEXT:
        prompt_ids = prompt_ids[:MAX_CONTEXT]

    if prompt:
        sys.stdout.write(prompt)
        sys.stdout.flush()

    prev = prompt_ids[-1]
    generated: list[int] = []
    t0 = time.monotonic()
    for tid in driver.run_tokens(
        prompt_ids,
        max_new=max_new,
        sample_on_arm=sample_on_arm,
        temperature=temperature,
        topp=topp,
    ):
        generated.append(tid)
        sys.stdout.write(tok.decode(prev, tid))
        sys.stdout.flush()
        prev = tid
    elapsed = time.monotonic() - t0
    tps = len(generated) / elapsed if elapsed > 0 else 0.0
    print(f"\n[{len(prompt_ids)} prompt + {len(generated)} generated tokens in {elapsed*1000:.1f} ms ({tps:.1f} tok/s)]")
    return generated


def main() -> None:
    p = argparse.ArgumentParser(description="PYNQ-Z2 ARM frontend for Stories260K FPGA accelerator")
    p.add_argument("--bitstream", type=str, default=None, help="Path to Vivado .bit file on PYNQ-Z2")
    p.add_argument("--ip", type=str, default="axi_lite_accel_0", help="AXI IP block name in Overlay")
    p.add_argument("--tokenizer", type=Path, default=Path("tok512.bin"), help="Path to tok512.bin")
    p.add_argument("--prompt", type=str, default="", help="Input prompt text")
    p.add_argument("--max-new", type=int, default=32, help=f"Maximum new tokens (0..{MAX_CONTEXT})")
    p.add_argument("--sample-on-arm", action="store_true", help="Sample logits on ARM instead of FPGA greedy")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (with --sample-on-arm)")
    p.add_argument("--topp", type=float, default=0.9, help="Nucleus top-p (with --sample-on-arm)")
    p.add_argument("--interactive", action="store_true", help="Run an interactive terminal REPL")
    p.add_argument("--mock", action="store_true", help="Run against software mock MMIO (no FPGA)")
    args = p.parse_args()

    tok = Tokenizer(args.tokenizer)
    mmio = open_mmio(args.bitstream, args.ip, args.mock)
    driver = AcceleratorDriver(mmio)
    driver.reset()

    if args.interactive:
        print("TinyLlama PYNQ-Z2 ready. Type a prompt (empty line = BOS only, Ctrl-D to exit).")
        while True:
            try:
                line = input("\n> ")
            except EOFError:
                break
            generate_and_print(driver, tok, line, args.max_new, args.sample_on_arm, args.temperature, args.topp)
    else:
        generate_and_print(driver, tok, args.prompt, args.max_new, args.sample_on_arm, args.temperature, args.topp)


if __name__ == "__main__":
    main()
