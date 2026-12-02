#!/usr/bin/env python3
"""Tokenize a text prompt, run tb_frontend in Vivado, and detokenize its output."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

from frontend import MAX_CONTEXT, Tokenizer

ROOT = Path(__file__).resolve().parent
RTL_MODULES = """
    mem mac mmu_core mmu matmul main_mem matmul_exec skid_buffer fetch decoder
    execute controller embedding_layer rmsnorm_layer rmsnorm_exec
    rope_exec kv_store_exec attention expo softmax_reciprocal softmax softmax_exec
    attn_mix_exec swiglu elementwise_exec accelerator_top axi_lite_accel
""".split()


def pack_model(run_dir: Path) -> None:
    """Pack the Stories260K INT8 export for main_mem.sv."""
    export = ROOT / "llama2" / "weights_export"
    metadata = json.loads((export / "int8.json").read_text())
    model = (export / "int8.bin").read_bytes()
    tensors = metadata["tensors"]
    if metadata["matrix_weight_bits"] != 8 or metadata["aliases"]["classifier"] != "embedding":
        raise ValueError("Expected the INT8 Stories260K export with a tied classifier.")

    def tensor_bytes(entry: dict) -> bytes:
        start = entry["offset_bytes"]
        return model[start : start + entry["size_bytes"]]

    matrices = ["embedding"]
    for layer in range(5):
        matrices.extend(f"{name}_layer{layer}" for name in ("wq", "wk", "wv", "wo", "w1", "w3", "w2"))

    tiles = []
    constants = bytearray()
    for name in matrices:
        tensor = tensors[name]
        rows, cols = tensor["shape"]
        weights = tensor_bytes(tensor["weights"])
        constants.extend(tensor_bytes(tensor["row_scales"]))

        # Address by input tile, then output tile. Each 512-bit word
        # stores eight output bytes per input lane, starting at the LSB.
        for col_base in range(0, cols, 8):
            for row_base in range(0, rows, 8):
                tile = bytearray(64)
                for col in range(col_base, min(col_base + 8, cols)):
                    for row in range(row_base, min(row_base + 8, rows)):
                        offset = (col - col_base) * 8 + (row - row_base)
                        tile[offset] = weights[row * cols + col]
                tiles.append(tile[::-1].hex() + "\n")

    for name in ("attention_norm", "ffn_norm", "final_norm", "rope_cos", "rope_sin"):
        constants.extend(tensor_bytes(tensors[name]))

    const_words = 4216 + 8 * MAX_CONTEXT  # Four cosines and four sines per position.
    if len(tiles) != 4112 or len(constants) != 2 * const_words:
        raise ValueError("Export does not match the weight and constant memories in main_mem.sv.")
    (run_dir / "weights_b_main.mem").write_text("".join(tiles[:4096]))
    (run_dir / "weights_b_tail.mem").write_text("".join(tiles[4096:]))
    (run_dir / "consts_rom.mem").write_text(
        "".join(f"{value:04x}\n" for (value,) in struct.iter_unpack("<H", constants))
    )


def run_command(
    command: list[str | Path], run_dir: Path, log_name: str, env: dict[str, str] | None = None
) -> None:
    log_path = run_dir / log_name
    with log_path.open("w") as log:
        result = subprocess.run(command, cwd=run_dir, stdout=log, stderr=subprocess.STDOUT, env=env)
    if result.returncode:
        tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-15:])
        raise RuntimeError(f"{Path(command[0]).name} failed. See {log_path}\n{tail}")


def run_xsim(vivado: Path, run_dir: Path) -> None:
    windows = os.name == "nt"
    suffix = ".bat" if windows else ""
    bin_dir = vivado / "bin"
    src = ROOT / "src"
    rope = src / "rope_heads.sv"
    if not rope.exists():
        rope = src / "rope.sv"
    sources = [src / f"{module}.sv" for module in RTL_MODULES]
    sources += [rope, ROOT / "tb" / "tb_frontend.sv"]
    run_command([bin_dir / f"xvlog{suffix}", "-sv", "-i", src, *sources], run_dir, "compile.log")

    snapshot = "frontend_sim"
    elaborate = [bin_dir / f"xelab{suffix}", "-mt", "off", "-s", snapshot]
    if windows:
        # Build the standalone XSim snapshot with Vivado's bundled MinGW.
        # Vivado 2025.1's default C compilation fails on this Windows setup.
        compilers = (vivado / "tps" / "mingw").glob("*/win64.o/nt/bin/gcc.exe")
        gcc = max(
            compilers,
            key=lambda path: tuple(map(int, path.parents[3].name.split("."))),
            default=None,
        )
        if gcc is None:
            raise RuntimeError(f"Bundled MinGW GCC was not found under {vivado}.")

        run_command(
            [*elaborate, "-a", "--cc", "gcc", "-nocc", "-keep_objdir", "tb_frontend"],
            run_dir,
            "elaborate.log",
        )
        sim_dir = run_dir / "xsim.dir" / snapshot
        generated_c = sorted((sim_dir / "obj").glob("xsim_*.c"))
        library = vivado / "lib" / "win64.o"
        executable = sim_dir / "axsim.exe"
        run_command(
            [
                gcc, "-std=gnu11", "-O1", "-w", "-D_asm=__asm__", "-DXILINX_SIMULATOR",
                "-I", vivado / "data" / "xsim" / "include", *generated_c,
                library / "xv_simulator_kernel.dll", "-o", executable,
            ],
            run_dir,
            "link.log",
        )
        env = os.environ.copy()
        env["XILINX_VIVADO"] = str(vivado)
        env["PATH"] = os.pathsep.join((str(library), str(bin_dir / "unwrapped" / "win64.o"), env["PATH"]))
        run_command([executable], run_dir, "run.log", env)
    else:
        run_command([*elaborate, "tb_frontend"], run_dir, "elaborate.log")
        run_command([bin_dir / "xsim", snapshot, "-runall"], run_dir, "run.log")

    if "PASS tb_frontend" not in (run_dir / "run.log").read_text(errors="replace"):
        raise RuntimeError(f"Simulation did not finish successfully. See {run_dir / 'run.log'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="Once upon")
    parser.add_argument("--max-new", type=int, default=2)
    parser.add_argument("--vivado-dir", type=Path, help="Vivado installation directory")
    args = parser.parse_args()
    if not 0 <= args.max_new <= MAX_CONTEXT:
        parser.error(f"--max-new must be in 0..{MAX_CONTEXT}")

    vivado = args.vivado_dir or os.environ.get("XILINX_VIVADO")
    if not vivado:
        xvlog = shutil.which("xvlog.bat" if os.name == "nt" else "xvlog")
        if not xvlog:
            parser.error("Set --vivado-dir or run from a Vivado shell.")
        vivado = Path(xvlog).parent.parent

    tokenizer = Tokenizer(ROOT / "llama2" / "tok512.bin")
    prompt_ids = tokenizer.encode(args.prompt, bos=True, eos=False)
    if len(prompt_ids) > MAX_CONTEXT:
        parser.error(f"Prompt has {len(prompt_ids)} tokens including BOS. Limit is {MAX_CONTEXT}.")

    tmp = ROOT / "tmp"
    tmp.mkdir(exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="frontend-", dir=tmp))
    print(f"Prompt IDs       {prompt_ids}")
    print(f"Simulation files {run_dir}", flush=True)

    prompt_image = [len(prompt_ids), args.max_new, *prompt_ids]
    prompt_image += [0] * (MAX_CONTEXT - len(prompt_ids))
    (run_dir / "prompt.mem").write_text("".join(f"{value:03x}\n" for value in prompt_image))
    shutil.copyfile(ROOT / "isa" / "forward.mem", run_dir / "forward.mem")
    shutil.copyfile(ROOT / "src" / "swiglu_lut.mem", run_dir / "swiglu_lut.mem")
    try:
        pack_model(run_dir)
        run_xsim(Path(vivado).resolve(), run_dir)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    generated_ids = [int(word, 16) for word in (run_dir / "generated.mem").read_text().split()]
    previous = prompt_ids[-1]
    pieces = []
    for token in generated_ids:
        pieces.append(tokenizer.decode(previous, token))
        previous = token
    print(f"Generated IDs   {generated_ids}")
    print(f"Text            {args.prompt}{''.join(pieces)}")


if __name__ == "__main__":
    main()
