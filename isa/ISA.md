# Stories260K accelerator instruction set

One 32-bit instruction launches a tensor operation. The controller reads [forward.mem](forward.mem) from instruction BRAM and issues one instruction at a time. A single 24-word program (96 bytes) handles prompt prefill and token-by-token decode. The ARM supplies prompt token IDs over AXI. In greedy mode the FPGA runs the five layers, chooses the next ID, and feeds it back for decode.

## Instruction word

| Bits | Field | Meaning |
|---|---|---|
| 31–24 | `OP` | Opcode |
| 23–16 | `D` | Destination tensor ID |
| 15–8 | `A` | First source tensor ID |
| 7–0 | `B` | Second source tensor ID |

The PC counts **words**. Tensor descriptors hold **byte addresses**. The decoder looks up a descriptor by tensor ID and, for layer-specific weights, by `LAYER`. This fits three operands in the existing `inst[31:0]` port. Unused fields are zero. `LAYER_NEXT` uses `A` and `B` as absolute word PCs. The controller assumes a prevalidated instruction ROM. The testbench checks every word of the supplied program, including tensor IDs and branch targets.

## Opcodes

| Hex | Assembly | Operation |
|---|---|---|
| `01` | `EMBED D,A` | Look up row `TOKEN` of embedding table `A`, apply that row's scale, and write 64 values to `D`. |
| `02` | `RMSNORM D,A,B` | Normalize vector `A` using its mean square, epsilon `1e-5`, and gain vector `B`. |
| `03` | `MATMUL D,A,B` | Compute `D = A × Bᵀ`, where `B` denotes a checkpoint weight matrix. Pack the activation, run the INT8 array, and apply each output row's weight scale. |
| `04` | `ROPE D,A` | Rotate adjacent pairs of `A` for `POS`, restarting the four angles at each 8-element head. Write to `D`. The program rotates Q and K separately. |
| `05` | `KV_STORE A,B` | Store rotated K from `A` and unrotated V from `B` in their respective caches at `[LAYER, POS]`. `D=0`. |
| `06` | `ATTN_SCORE D,A,B` | For each query head in `A`, dot it with the corresponding cached keys in `B` at times `0..POS`, scale by `1/√8`, and write one score row to `D`. |
| `07` | `SOFTMAX D` | Apply the existing in-place softmax to each of eight head rows in `D`, using exactly `POS+1` elements per row. |
| `08` | `ATTN_MIX D,A,B` | Use probabilities in `A` to sum cached values in `B` over `0..POS`. Concatenate the eight 8-element results in head order into `D`. |
| `09` | `ADD D,A,B` | Elementwise residual addition on the common activation scale. |
| `0A` | `SWIGLU D,A,B` | Compute `SiLU(A[i]) × B[i]` for all 172 entries, with `SiLU(a) = a / (1 + exp(-a))`. `A` is the W1 result and `B` is the W3 result. |
| `0B` | `LAYER_NEXT body,end` | If another layer remains, increment `LAYER` and jump to `body`. After layer 4, jump to `end` if another prompt ID is queued or `MAX_NEW=0`. Otherwise fall through to final normalization and classification. `D=0`. |
| `0C` | `SELECT D,A` | In greedy mode, write the lowest ID attaining the largest of the 512 signed logits in `A` to `D`. ARM sampling mode is defined below. |
| `FF` | `END_TOKEN` | Commit this position and advance to the next prompt or generated token, or signal completion. All operand fields are zero. |

`POS`, `TOKEN`, and `LAYER` are controller registers. `ROPE`, `ADD`, and `SWIGLU` allow the destination to equal a source. Read both members of a RoPE pair before overwriting either. `SOFTMAX` changes the score buffer into probabilities in place.

## Tensor IDs and model dimensions

The checkpoint has width 64, FFN width 172, five layers, eight query heads, four KV heads, and vocabulary size 512. The design uses all **512 context positions** from the checkpoint.

| IDs (hex) | Tensors in ID order | Logical shape |
|---|---|---|
| `01 02 03` | `X, NORM, Q` | 64 values each |
| `04 05` | `K, V` | 32 values each |
| `06` | `ATT` | 8 heads × 64 time slots, one 32-bit word per slot |
| `07 08` | `CTX, TMP` | 64 values each |
| `09 0A` | `GATE, UP` | 172 values each |
| `0B 0C` | `LOGITS, NEXT_ID` | 512 logits and one 9-bit token ID, respectively |
| `0D 0E` | `KCACHE, VCACHE` | Each holds `[5,64,4,8]` INT8 codes and `[5,64]` shifts |
| `20` | `EMB` | 512 × 64, shared by embedding and classifier |
| `21 26 2A` | `ATTN_GAIN, FFN_GAIN, FINAL_GAIN` | 64 gains each. The first two select the current layer. |
| `22 23 24 25` | `WQ, WK, WV, WO` | Per layer, 64 × 64, 32 × 64, 32 × 64, 64 × 64 |
| `27 28 29` | `W1, W3, W2` | Per layer, 172 × 64, 172 × 64, 64 × 172 |

Matrix descriptors contain the tile-bank byte base, checkpoint shape `[N,K]`, row-scale byte base, and row-scale fractional bit count. Vector descriptors supply the bank, byte base, and shape. Cache descriptors also supply the shift-array base. The decoder can synthesize this fixed table as ROM or constants.

## How MATMUL reaches the existing RTL

For example, **`0x03030222` means `MATMUL Q,NORM,WQ`**. The controller selects the current layer's WQ descriptor, packs NORM into the activation tile bank, and drives `matmul.sv` with `m=1, n=64, k=64`. WK and WV change `n` to 32. W1 and W3 use `(m,n,k)=(1,172,64)`, W2 uses `(1,64,172)`, and the classifier uses `(1,512,64)`.

1. **Prepare the weight BRAM image once.** The INT8 export stores `W[n,k]` in ordinary row-major order. Put `W[n,k]` at logical `B[k,n]` in the tile bank. With `ntiles = (N+7) >> 3`, the byte offset from the matrix base is `64*((k>>3)*ntiles + (n>>3)) + 8*(k%8) + n%8`. The first tile byte occupies bits `[7:0]`. Zero-fill edge tiles, including the four extra lanes where 172 rounds up to 176. Copy the scale words by original output row. `EMBED` reads column `TOKEN` of this same tiled classifier and uses scale `TOKEN`.
2. **Issue the command.** Pack activation codes as a `1 × K` row in tile row zero and zero the seven spare rows. Both `a_base` and `b_base` are 64-byte aligned. `c_base` is 4-byte aligned and selects row-major INT32 accumulator scratch. Independent A and C banks can both start at byte zero. Hold `valid` until `ready` accepts the request, then wait for `done`.
3. **Write the scaled result.** The wrapper converts each raw accumulator to the common activation format using the row scale. `MATMUL` retires after the last converted output is visible to the next instruction.

A concrete B-bank layout puts `EMB` at byte zero, then stores `WQ, WK, WV, WO, W1, W3, W2` in order for each layer. Layer 0 WQ starts at `0x8000` and each layer occupies `0xB400` bytes including padding. The B bank uses 263,168 bytes. The exported row scales, norm gains, and RoPE tables occupy another 16,624 bytes. This layout needs a repacking step when creating the FPGA image. The existing byte-per-line `int8.mem` is the input to that step.

## Arithmetic at instruction boundaries

Use signed 32-bit activations and logits with 16 fractional bits. Their real value is `raw / 65536`. This gives residuals, nonlinear operations, and classifier logits a common scale. For new conversions, `round` means nearest with ties to even, followed by saturation to the destination width. `SOFTMAX` keeps its existing LUT, reciprocal, and rounding behavior.

| Operation | Numerical contract |
|---|---|
| Activation packing | For each input vector choose the smallest integer `s ≥ 0` with `max(abs(raw)) ≤ 127 × 2^s`. Store `q = round(raw / 2^s)` in signed INT8. A zero vector uses `s=0`. Widen before taking the absolute value of the most negative INT32. |
| `EMBED` and `MATMUL` | An exported weight is `w8 × scale_word[n] / 2^F`. `F` comes from that matrix's metadata. Embedding writes `round(w8 × scale_word[TOKEN] × 2^(16-F))`. For a projection, accumulate `acc[n] = Σ q[k] × w8[n,k]` in signed INT32, then write `round(acc[n] × scale_word[n] × 2^(s-F))`. Widen before multiplying by the unsigned 16-bit scale word. |
| `RMSNORM` | In real units compute `gain[i] × x[i] / sqrt(mean(x²) + 1e-5)`, then encode the result. Exported gains are signed 16-bit with 12 fractional bits. Squaring Q16.16 gives 32 fractional bits. In those units epsilon rounds to 42,950. Keep enough guard bits for the 64-element sum before dividing by 64. |
| `ROPE` | Use the exported signed sine and cosine entries with 14 fractional bits. Apply `(x·cos − y·sin, x·sin + y·cos)` to each original pair. |
| `ADD` | Add the two signed Q16.16 words in 33 bits and saturate to signed INT32. |
| `SWIGLU` | Approximate SiLU as `max(x,0) − c(abs(x))` with `c(z) = z/(1 + exp(z))`. Interpolate a Q30 correction table at intervals of 1/128 and use zero correction for `abs(x) >= 32`. Round and saturate the final product to Q16.16. |
| `KV_STORE` | Apply activation packing separately to each 32-element K and V vector. Store one byte for each shift at `[layer,pos]`. Cache codes occupy 20,480 bytes and shifts occupy another 640 bytes. |
| `ATTN_SCORE` | Pack the 64-element Q once. For each 8-element dot, write signed 16-bit `round(dot × 11585 × 2^(sQ+sK-39))` into the low half of a score word. The constant is `round(2^15/√8)` and the result has eight fractional bits. |
| `SOFTMAX` and `ATTN_MIX` | Treat the output as **unsigned** with 15 fractional bits. `0x8000` represents probability 1. For each output component write `round(Σ_t(prob_code[t] × v8[t] × 2^sV[t]) / 32768)` on the common activation scale. Keep the signed sum wide until the final rounding. |

For query head `h`, use KV head `h >> 1`. A code's byte offset within either cache is `((LAYER*512 + t)*4 + (h >> 1))*8 + lane`. Score row `h` starts at `ATT.base + 4*512*h` bytes. The softmax wrapper issues one row at a time and waits for its final probability write. Compute `POS+1` in ten bits so position 511 produces length 512. At position zero each row contains one probability of `0x8000` and its context vector equals the reconstructed V head.

`ATTN_SCORE` streams one byte per clock from the K cache. Two MACs accumulate the dots for the query heads that share that key. The score scaler uses the query shift and cached key shift, then writes the two scores to their respective rows. `ATTN_MIX` fetches two probabilities and one V shift for each timestep. Each V byte feeds both query heads. The two weighted sums retain all 15 probability fractional bits until the final context write.

## Prompt and decode control

The ARM writes `PROMPT_LEN`, `MAX_NEW`, and the sample mode, then asserts `START` and streams the prompt IDs (including BOS). A new command starts at `PC=0, LAYER=0, POS=0, TOKEN=prompt[0]`. Accept 1–512 prompt IDs in `0..511`. Each new sequence overwrites the current cache slot before reading it, so starting over only requires resetting the position and counters.

The AXI `CONFIG` register at offset `0x04` stores the two 10-bit counts.

| Count | Low eight bits | High two bits |
| --- | --- | --- |
| `PROMPT_LEN` | `[7:0]` | `[17:16]` |
| `MAX_NEW` | `[15:8]` | `[19:18]` |

- **Prefill.** Run all five layers on each supplied ID. While another prompt ID remains, `LAYER_NEXT` jumps directly to `END_TOKEN`, which consumes the next prompt ID. This avoids a 512-way classifier pass on every interior prompt position.
- **Decode.** The last prompt ID runs the final norm, tied classifier, and `SELECT`. `END_TOKEN` emits the selected ID and uses it as `TOKEN` on the next pass. Every new pass resets `PC` and `LAYER` and advances `POS` while preserving K and V.
- **Stop.** `MAX_NEW=0` completes prefill with zero outputs. During generation, selected ID 1 terminates before emission, following the story-generation loop in `run.c`. After an emitted ID, stop when `MAX_NEW` is reached or `POS=511`. Position 511 can still return one final ID. With output backpressure, commit the emitted ID and advance the counters once on acceptance.
- **Sampling.** Greedy `SELECT` runs entirely on the FPGA. In ARM sampling mode, `SELECT` raises a request and holds the 512 logits stable. The ARM converts them using `raw / 65536`, runs the existing temperature/top-p sampler, and returns a 9-bit ID over AXI. The instruction retires on that response. Attention uses its 64-entry softmax in both modes.

A fetch/decode/issue/wait FSM and the layer and position counters suffice. A classified token executes 36 projections (seven per layer plus the classifier) and 40 softmax rows. An interior prompt token executes 35 projections and the same 40 softmax rows.

## First bring-up vector

Load `PROMPT=[1]` (BOS), `MAX_NEW=8`, and greedy mode. A software execution of the encoded ROM with the exported INT8 weights produced `403, 407, 261, 378, 432, 383, 286, 261`. The FP32 `run.c` forward pass selected the same eight IDs. With `tok512.bin` they decode to “Once upon a time, there was a”. This checks token selection across several positions. The underlying fixed-point logits can differ from their FP32 values.

## RTL integration points

The array command, tile layout, and BRAM timing come from [matmul.sv](../src/matmul.sv) and its [testbench](../tb/tb_matmul.sv). The score and probability formats come from [softmax.sv](../src/softmax.sv). The forward order and generation stop rule follow [run.c](../llama2/run.c), and tensor scales and constants come from [extract.py](../llama2/extract.py).

[controller.sv](../src/controller.sv) connects the stages and sequences prompts, layers, and generated tokens. Its execute port connects to the tensor datapath, which owns activation packing, scale conversion, memory banks, and arithmetic units.

| Module | Responsibility |
|---|---|
| [fetch.sv](../src/fetch.sv) | Issue synchronous instruction reads, pair each response with its word PC, and redirect fetch. |
| [skid_buffer.sv](../src/skid_buffer.sv) | Pass a ready/valid payload through or hold one item when the consumer stalls. Fetch uses it for the PC and instruction together. |
| [decoder.sv](../src/decoder.sv) | Hold the current instruction, split its opcode and tensor IDs, and decode MATMUL dimensions and the B-bank byte address. |
| [execute.sv](../src/execute.sv) | Issue and retire tensor commands, resolve layer branches, handle token selection, and commit output tokens. |

| Controller interface | Timing |
|---|---|
| Command and prompt | Latch `prompt_len` (1–512), `max_new` and `sample_on_arm` on `start_valid && start_ready`. Supply each 9-bit prompt ID on `prompt_valid && prompt_ready`. |
| Instruction BRAM | Connect `inst_read_enable`, `inst_addr` and `inst` to the read port of [mem.sv](../src/mem.sv) configured with `DATA_WIDTH=32`, `DEPTH=24`, `OUTPUT_REGISTER=0` and the program image. The ROM returns a word one clock after the request and holds it when reads pause. |
| Tensor execution | Accept one command on `exec_valid && exec_ready`. Operands and context stay stable while stalled. Pulse `exec_done` when the result is visible. Completion may coincide with acceptance. For MATMUL, `exec_m`, `exec_n`, `exec_k` and `exec_b_base` drive the array wrapper. For greedy SELECT, return `exec_selected_token` on completion. |
| ARM sampling and output | In ARM mode, `sample_request` stays high until `sample_valid` supplies `sample_token`. A generated ID commits on `out_valid && out_ready`. The controller holds `out_token` stable while waiting. |
| Status and reset | `done` pulses for one clock when the job finishes. A start with a prompt length outside 1–512 pulses `done` and sets `error` until the next accepted start or reset. Assert `rst` across a rising clock edge and reset the execution units with the controller to cancel in-flight work. |

If execution stalls as the next BRAM read returns, the fetch stage saves the older word and its PC in the skid register. The newer word stays in the ROM output register. Fetch pauses until decode consumes the older word. A taken branch, token boundary, or reset discards both slots before the controller can issue wrong-path work.

The [controller testbench](../tb/tb_controller.sv) runs `forward.mem` against a tensor-unit handshake model. Run it from the repository root in a Vivado command shell.

```sh
xvlog -sv src/mem.sv src/skid_buffer.sv src/fetch.sv src/decoder.sv src/execute.sv src/controller.sv tb/tb_controller.sv
xelab tb_controller -s controller_test
xsim controller_test -runall
```

The accelerator top runs through the classifier on the shared memories. The `rmsnorm_exec` wrapper loads activations and gains while summing the squares. It passes the buffers to the eight-lane `rmsnorm_layer` and writes the results back one word per clock. The layer uses one shared fixed-point inverse RMS and rounds to Q16.16 within one count of exact evaluation with quantized epsilon. The `rope_exec` wrapper loads Q or K and the sine and cosine entries for the current position. It rotates one eight-lane head per clock and writes the Q16.16 values back before retiring. The `kv_store_exec` wrapper scans K and V separately and uses the same rounding rule as MATMUL. It stores each shift with the last byte of its vector. The `softmax_exec` wrapper normalizes the scores and releases the activation bank after the eighth row. The `attn_mix_exec` wrapper writes all 64 context values before the WO projection reads them. The `elementwise_exec` wrapper streams operand pairs for both residual `ADD` instructions and `SWIGLU`. In greedy mode `SELECT` at PC 22 goes to the extension port. In ARM sampling mode `sample_request` marks the 512 logits ready to read from the activation bank.

The prefix integration test inserts a stalled `SELECT` after WO so it can check the original X, NORM, Q, K, V, cache entries, probabilities, and context for 11 token IDs at position zero. It reads `llama2/weights_export/int8.mem` by default. The RoPE execution test covers all 512 accelerator positions, signed rounding and saturation, and in-place writes. The elementwise test covers both operations with saturated inputs and in-place destinations.

From the repository root in a Vivado command shell, run

```sh
xvlog -sv -i src src/mem.sv src/mac.sv src/mmu_core.sv src/mmu.sv src/matmul.sv src/main_mem.sv src/matmul_exec.sv src/skid_buffer.sv src/fetch.sv src/decoder.sv src/execute.sv src/controller.sv src/embedding_layer.sv src/rmsnorm_layer.sv src/rmsnorm_exec.sv src/rope.sv src/rope_exec.sv src/kv_store_exec.sv src/attention.sv src/expo.sv src/softmax_reciprocal.sv src/softmax.sv src/softmax_exec.sv src/attn_mix_exec.sv src/swiglu.sv src/elementwise_exec.sv src/accelerator_top.sv tb/tb_embed_rmsnorm.sv tb/tb_rope_exec.sv tb/tb_attention.sv tb/tb_attn_mix.sv tb/tb_elementwise.sv
xelab tb_embed_rmsnorm -s embed_norm_test
xsim embed_norm_test -runall
xelab tb_rope_exec -s rope_exec_test
xsim rope_exec_test -runall
xelab tb_attention -s attention_test
xsim attention_test -runall
xelab tb_attn_mix -s attn_mix_test
xsim attn_mix_test -runall
xelab tb_elementwise -s elementwise_test
xsim elementwise_test -runall
```

The standalone `tb_rope` test uses `src/rope_lut.mem`. Generate it with `python gen_rope_lut.py` before running that test. The accelerator reads its coefficients from the constants bank.

The accelerator uses `src/swiglu_lut.mem` for the SiLU correction table. Regenerate it with `python gen_swiglu_lut.py`.
