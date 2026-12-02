# Stories260K FPGA Accelerator

This project runs the five-layer Stories260K language model on a PYNQ-Z2. The FPGA handles the Transformer forward pass with an 8 × 8 INT8 systolic array and an on-chip key-value cache. The bare-metal ARM application tokenizes the prompt, picks the highest-scoring next token from the FPGA's logits, and streams the decoded text back over UART.

## 1. Build the block design in Vivado 2025.1

Open `llama2_accelerator.xpr` if the Vivado project already exists. For a fresh checkout, create an RTL project named `llama2_accelerator`, set the project location to the repository root, and clear **Create project subdirectory**. Select the **PYNQ-Z2** board (`xc7z020clg400-1`).

In a fresh project, add `src/axi_lite_accel_bd.v`, `src/rope_heads.sv`, the three `.svh` headers in `src/`, and the `src/<module>.sv` files listed under `RTL_MODULES` in `run_frontend_tb.py`. Set the Verilog include directory to the repository's `src/` directory and add `constraints/pynq-z2.xdc` to the constraints set.

Add the following files to **Design Sources**. In **Source File Properties**, check that **File Type** is **Memory Initialization Files** and each file is enabled for synthesis.

| File | Contents |
| --- | --- |
| `isa/forward.mem` | Accelerator instruction ROM |
| `mem/weights_b_main.mem` | Main bank of tiled INT8 weights |
| `mem/weights_b_tail.mem` | Remaining tiled weights |
| `mem/consts_rom.mem` | Quantization scales, RMSNorm gains, and RoPE tables |
| `src/swiglu_lut.mem` | SwiGLU lookup table |

### Configure the accelerator block design

To use the supplied block design, add `src/accelerator/accelerator.bd` as a design source if needed, then open it and verify the connections and address. To build the diagram from scratch, select **IP Integrator → Create Block Design** and name it `accelerator`.

1. Add **ZYNQ7 Processing System** and select **Run Block Automation**. Apply the PYNQ-Z2 board preset and make `DDR` and `FIXED_IO` external.
2. Open the Zynq settings. Enable **UART 0** on **MIO 14–15** under **Peripheral I/O Pins**. Enable `M_AXI_GP0` under **PS-PL Configuration** and set the PL fabric clock `FCLK_CLK0` to **50 MHz** under **Clock Configuration**.
3. In the block design, right-click the canvas and choose **Add Module**. Select `axi_lite_accel_bd`, then select **Run Connection Automation** for its `s_axi` port. Check the resulting connections against this table. [Vivado module reference guide](https://docs.amd.com/r/2025.1-English/ug994-vivado-ip-subsystems/Adding-RTL-Modules-to-the-Block-Design)

   | Signal | Connection |
   | --- | --- |
   | AXI4-Lite | `processing_system7_0/M_AXI_GP0` → `axi_smc/S00_AXI`, then `axi_smc/M00_AXI` → `axi_lite_accel_bd_0/s_axi` |
   | Clock | `FCLK_CLK0` → `M_AXI_GP0_ACLK`, SmartConnect `aclk`, accelerator `s_axi_aclk`, and the reset block's `slowest_sync_clk` |
   | Reset | `FCLK_RESET0_N` → Processor System Reset `ext_reset_in` configured as active low. Connect `peripheral_aresetn` to SmartConnect `aresetn` and accelerator `s_axi_aresetn`. |

4. In **Address Editor**, set the `axi_lite_accel_bd_0` register segment to **`0x4000_0000`** with a **4 KiB** range. This is the address used by `ACCEL_BASE` in `baremetal/accelerator.c`.
5. Select **Validate Design** and save. To create the wrapper, right-click `accelerator.bd` in **Sources** and select **Create HDL Wrapper** with **Let Vivado manage wrapper and auto-update**. Right-click `accelerator_wrapper` and select **Set as Top**, then select **Generate Bitstream**.

The generated bitstream is at `llama2_accelerator.runs/impl_1/accelerator_wrapper.bit`.

## 2. Export the hardware platform

In Vivado, select **File → Export → Export Hardware**. Choose **Include bitstream** and save `accelerator_wrapper.xsa` in the repository root. Vitis uses this export for the FPGA image, PS initialization, and board support package.

## 3. Build the Vitis 2025.1 platform

1. Open **Vitis Unified IDE 2025.1** and select the parent directory of this repository as the workspace. This puts the platform and application next to `llama2_accelerator`.
2. Select **File → New Component → Platform**, name it `llama_accelerator`, and choose `llama2_accelerator/accelerator_wrapper.xsa`. Select **standalone** for the operating system and `ps7_cortexa9_0` for the processor. [Vitis platform setup guide](https://docs.amd.com/r/2025.1-English/ug1400-vitis-embedded/Creating-a-Platform-Component-from-XSA)
3. In the **Board Support Package** settings for `standalone_ps7_cortexa9_0`, set both `stdin` and `stdout` to `ps7_uart_0`.
4. Select `llama_accelerator` in the **Flow Navigator** and click **Build**.

## 4. Build the bare-metal application

1. Select **File → New Component → Application** and create an empty application named `frontend`. Select the `llama_accelerator` platform and the `standalone_ps7_cortexa9_0` domain. [Vitis application setup guide](https://docs.amd.com/r/2025.1-English/ug1400-vitis-embedded/Creating-an-Application-Component)
2. From the repository root, copy the C sources and headers into `frontend/src`.

   ```powershell
   Copy-Item -Path .\baremetal\*.c, .\baremetal\*.h -Destination ..\frontend\src
   ```

3. Select `frontend` in the **Flow Navigator** and click **Build**. The resulting executable is `frontend/build/frontend.elf`.

## 5. Program the board over JTAG

1. With the PYNQ-Z2 powered off, set `JP1` to **JTAG** (pins 1–2 on the boot-mode header above the `PLL / JTAG` selector). Set `J9` to **USB** (pins 2–3) when powering the board over USB. [PYNQ-Z2 reference manual](https://dpoauwgwqsy2x.cloudfront.net/Download/PYNQ_Z2_User_Manual_v1.1.pdf)
2. Connect a data-capable micro-USB cable to the **PROG / UART** port and switch the board on.
3. Open the board's COM port in PuTTY, Tera Term, or the Vitis Serial Monitor. Set it to **115200 baud, 8 data bits, no parity, 1 stop bit, and no flow control**. [PYNQ-Z2 serial setup](https://pynq.readthedocs.io/en/v3.1/getting_started/pynq_z2_setup.html)
4. In the **Flow Navigator**, open **Settings** next to **Run** for `frontend`. In `frontend_app_hw_1`, check these settings using paths relative to the Vitis workspace. [Vitis launch configuration guide](https://docs.amd.com/r/2025.1-English/ug1400-vitis-embedded/Launch-Configurations)

   | Launch setting | Value |
   | --- | --- |
   | Program Device | Enabled |
   | Bitstream File | `llama_accelerator/hw/sdt/accelerator_wrapper.bit` |
   | Board initialization | `frontend/_ide/psinit/ps7_init.tcl`, with PS7 initialization and post-configuration enabled |
   | Application ELF | `frontend/build/frontend.elf` on `ps7_cortexa9_0` |

5. Click **Run**. Vitis programs the FPGA over JTAG, initializes the Zynq PS, and starts the application on Cortex-A9 core 0. When the terminal shows `Stories260K FPGA demo`, type `Once upon` and press Enter. The output should start with `Once upon a time`.

The model has a **512-position context** that includes the prompt. For a shorter demo, set `MAX_NEW_TOKENS` in `baremetal/main.c` before copying the sources and rebuilding `frontend`.

## Rebuild after RTL changes

Regenerate the bitstream and export `accelerator_wrapper.xsa` with the new image. In the Vitis platform settings, open `vitis-comp.json` and use **Switch / Re-Read XSA** to load it. Build `llama_accelerator` and then `frontend`. Before running, check that **Bitstream File** points to the current platform image. If the PS settings changed, select the matching initialization script at `llama_accelerator/hw/sdt/ps7_init.tcl`. [Vitis hardware update guide](https://docs.amd.com/r/2025.1-English/ug1400-vitis-embedded/Updating-the-Hardware-Specification)

| Symptom | Check |
| --- | --- |
| PuTTY echoes the prompt and generates no text | Check the **Bitstream File** in `frontend_app_hw_1`. The older bitstream cached under `frontend/_ide/bitstream/` interprets the new firmware's 512-token budget as zero. Use the platform image at `llama_accelerator/hw/sdt/accelerator_wrapper.bit`. |
| Vivado reports `[Common 17-69]` for a missing `accelerator_top.dcp` | Disable **Incremental Synthesis** in **Settings → Synthesis**, reset `synth_1`, and generate the bitstream again. [Vivado synthesis settings](https://docs.amd.com/r/2025.1-English/ug901-vivado-synthesis/Setting-Up-Incremental-Synthesis-in-Project-Mode) |
