`timescale 1ns / 1ps
`include "stories260k_config.svh"

// Unified on-chip memory subsystem for the Stories260K PYNQ-Z2 accelerator.
//
// Memory banks:
//   - act_mem     : 5376 x 32-bit Q16.16 activation / score / logit scratchpad
//                   (1-cycle synchronous read, compatible with softmax.sv).
//   - a_mem       : 32 x 512-bit packed INT8 activation tile bank in distributed
//                   RAM with a 2-cycle registered read matching b_mem timing.
//   - b_mem_main  : 4096 x 512-bit tiled INT8 weight BRAM (addresses 0..4095,
//                   262,144 bytes, 64 BRAM36 tiles, 2-cycle OUTPUT_REGISTER=1).
//   - b_mem_tail  : 16 x 512-bit tiled INT8 weight tail in distributed LUT ROM/RAM
//                   (addresses 4096..4111, 1,024 bytes, 0 BRAM, 2-cycle registered
//                   read matching b_mem_main latency).
//   - c_mem       : 512 x 32-bit raw INT32 MATMUL accumulator scratchpad.
//   - const_mem   : 8312 x 16-bit scales, norm gains, and RoPE tables.
//   - k_cache     : 81920 x 8-bit INT8 key cache  ([5, 512, 4, 8]).
//   - v_cache     : 81920 x 8-bit INT8 value cache ([5, 512, 4, 8]).
//   - k_shift     : 2560 x 8-bit key packing shifts   ([5, 512], distributed RAM).
//   - v_shift     : 2560 x 8-bit value packing shifts ([5, 512], distributed RAM).
//
// Activation bank word map (act_mem, 4-byte words):
//   0x01 X      :    0 ..   63  (64)
//   0x02 NORM   :   64 ..  127  (64)
//   0x03 Q      :  128 ..  191  (64)
//   0x04 K      :  192 ..  223  (32)
//   0x05 V      :  224 ..  255  (32)
//   0x07 CTX    :  256 ..  319  (64)
//   0x08 TMP    :  320 ..  383  (64)
//   0x09 GATE   :  384 ..  555  (172)
//   0x0A UP     :  560 ..  731  (172)
//   0x0B LOGITS :  768 .. 1279  (512)
//   0x06 ATT    : 1280 .. 5375  (8 heads x 512 words; head h at 1280 + 512*h)
//
// Constants bank word map (const_mem, 16-bit words, canonical ISA order):
//   EMB row scales   :    0 ..  511  (512 uint16)
//   Layer l scales   :  512 + l*600  (WQ:64, WK:32, WV:32, WO:64, W1:172, W3:172, W2:64)
//   ATTN_GAIN [5,64] : 3512 .. 3831  (320 int16, Q4.12)
//   FFN_GAIN  [5,64] : 3832 .. 4151  (320 int16, Q4.12)
//   FINAL_GAIN [64]  : 4152 .. 4215  ( 64 int16, Q4.12)
//   ROPE_COS [512,4] : 4216 .. 6263  (2048 int16, Q4.14)
//   ROPE_SIN [512,4] : 6264 .. 8311  (2048 int16, Q4.14)
module main_mem #(
    parameter WEIGHT_INIT_FILE      = "",
    parameter WEIGHT_TAIL_INIT_FILE = "",
    parameter CONST_INIT_FILE       = "",
    parameter int ACT_DEPTH         = `LLAMA_ACT_DEPTH,
    parameter int A_DEPTH           = 32,
    parameter int B_MAIN_DEPTH      = 4096,
    parameter int B_TAIL_DEPTH      = 16,
    parameter int B_DEPTH           = B_MAIN_DEPTH + B_TAIL_DEPTH,
    parameter int C_DEPTH           = 512,
    parameter int CONST_DEPTH       = `LLAMA_CONST_DEPTH,
    parameter int KV_DEPTH          = `LLAMA_KV_DEPTH,
    parameter int SHIFT_DEPTH       = `LLAMA_KV_SHIFT_DEPTH,
    localparam int ACT_AW           = $clog2(ACT_DEPTH),
    localparam int A_AW             = $clog2(A_DEPTH),
    localparam int B_AW             = $clog2(B_DEPTH),
    localparam int B_MAIN_AW        = $clog2(B_MAIN_DEPTH),
    localparam int B_TAIL_AW        = $clog2(B_TAIL_DEPTH),
    localparam int C_AW             = $clog2(C_DEPTH),
    localparam int CONST_AW         = $clog2(CONST_DEPTH),
    localparam int KV_AW            = $clog2(KV_DEPTH),
    localparam int SHIFT_AW         = $clog2(SHIFT_DEPTH)
) (
    input  logic clk,

    // Activation / main Q16.16 scratchpad (1-cycle read latency)
    input  logic                 act_read_enable,
    input  logic [ACT_AW-1:0]    act_read_addr,
    output logic [31:0]          act_read_data,
    input  logic                 act_write_enable,
    input  logic [ACT_AW-1:0]    act_write_addr,
    input  logic [31:0]          act_write_data,

    // Activation tile bank A (512-bit tiles, 2-cycle read latency)
    input  logic                 a_read_enable,
    input  logic [A_AW-1:0]      a_read_addr,
    output logic [511:0]         a_read_data,
    input  logic                 a_write_enable,
    input  logic [A_AW-1:0]      a_write_addr,
    input  logic [511:0]         a_write_data,

    // Weight tile bank B (512-bit tiles, 2-cycle read latency across main + tail)
    input  logic                 b_read_enable,
    input  logic [B_AW-1:0]      b_read_addr,
    output logic [511:0]         b_read_data,
    input  logic                 b_write_enable,
    input  logic [B_AW-1:0]      b_write_addr,
    input  logic [511:0]         b_write_data,

    // MATMUL INT32 accumulator bank C (1-cycle read latency)
    input  logic                 c_read_enable,
    input  logic [C_AW-1:0]      c_read_addr,
    output logic [31:0]          c_read_data,
    input  logic                 c_write_enable,
    input  logic [C_AW-1:0]      c_write_addr,
    input  logic [31:0]          c_write_data,

    // Row scales, norm gains, and RoPE tables (16-bit words, 1-cycle read)
    input  logic                 const_read_enable,
    input  logic [CONST_AW-1:0]  const_read_addr,
    output logic [15:0]          const_read_data,
    input  logic                 const_write_enable,
    input  logic [CONST_AW-1:0]  const_write_addr,
    input  logic [15:0]          const_write_data,

    // Key cache (INT8 codes, 1-cycle read)
    input  logic                 k_read_enable,
    input  logic [KV_AW-1:0]     k_read_addr,
    output logic [7:0]           k_read_data,
    input  logic                 k_write_enable,
    input  logic [KV_AW-1:0]     k_write_addr,
    input  logic [7:0]           k_write_data,

    // Value cache (INT8 codes, 1-cycle read)
    input  logic                 v_read_enable,
    input  logic [KV_AW-1:0]     v_read_addr,
    output logic [7:0]           v_read_data,
    input  logic                 v_write_enable,
    input  logic [KV_AW-1:0]     v_write_addr,
    input  logic [7:0]           v_write_data,

    // Key/value per-position packing shifts (1-cycle read)
    input  logic                 k_shift_read_enable,
    input  logic [SHIFT_AW-1:0]  k_shift_read_addr,
    output logic [7:0]           k_shift_read_data,
    input  logic                 k_shift_write_enable,
    input  logic [SHIFT_AW-1:0]  k_shift_write_addr,
    input  logic [7:0]           k_shift_write_data,

    input  logic                 v_shift_read_enable,
    input  logic [SHIFT_AW-1:0]  v_shift_read_addr,
    output logic [7:0]           v_shift_read_data,
    input  logic                 v_shift_write_enable,
    input  logic [SHIFT_AW-1:0]  v_shift_write_addr,
    input  logic [7:0]           v_shift_write_data
);
    // 1. Activation scratchpad BRAM
    mem #(
        .DATA_WIDTH      (32),
        .DEPTH           (ACT_DEPTH),
        .OUTPUT_REGISTER (0)
    ) act_mem (
        .clk          (clk),
        .read_enable  (act_read_enable),
        .read_addr    (act_read_addr),
        .read_data    (act_read_data),
        .write_enable (act_write_enable),
        .write_addr   (act_write_addr),
        .write_data   (act_write_data)
    );

    // 2. Activation tile bank A in distributed RAM (saves 8 BRAM36 on Zynq-7020).
    // Two-stage read register matches b_mem's 2-cycle latency.
    (* ram_style = "distributed" *)
    logic [511:0] a_words [0:A_DEPTH-1];
    logic [511:0] a_read_stage;

    always_ff @(posedge clk) begin
        if (a_read_enable)
            a_read_stage <= a_words[a_read_addr];
        a_read_data <= a_read_stage;
        if (a_write_enable)
            a_words[a_write_addr] <= a_write_data;
    end

    // 3. Split tiled INT8 weight bank B:
    //    - 4096-entry power-of-2 BRAM (64 BRAM36 tiles) for addresses 0..4095
    //    - 16-entry distributed LUT ROM/RAM for tail addresses 4096..4111
    //    Both paths have identical 2-cycle registered read latency and hold
    //    their output while b_read_enable is low.
    wire b_rd_is_tail = (b_read_addr >= B_AW'(B_MAIN_DEPTH));
    wire b_wr_is_tail = (b_write_addr >= B_AW'(B_MAIN_DEPTH));
    wire [B_MAIN_AW-1:0] b_rd_main_addr = b_read_addr[B_MAIN_AW-1:0];
    wire [B_MAIN_AW-1:0] b_wr_main_addr = b_write_addr[B_MAIN_AW-1:0];
    wire [B_TAIL_AW-1:0] b_rd_tail_addr = b_read_addr[B_TAIL_AW-1:0];
    wire [B_TAIL_AW-1:0] b_wr_tail_addr = b_write_addr[B_TAIL_AW-1:0];

    logic [511:0] b_main_data;
    mem #(
        .DATA_WIDTH      (512),
        .DEPTH           (B_MAIN_DEPTH),
        .INIT_FILE       (WEIGHT_INIT_FILE),
        .OUTPUT_REGISTER (1)
    ) b_mem_main (
        .clk          (clk),
        .read_enable  (b_read_enable && !b_rd_is_tail),
        .read_addr    (b_rd_main_addr),
        .read_data    (b_main_data),
        .write_enable (b_write_enable && !b_wr_is_tail),
        .write_addr   (b_wr_main_addr),
        .write_data   (b_write_data)
    );

    (* ram_style = "distributed", rom_style = "distributed" *)
    logic [511:0] b_tail_words [0:B_TAIL_DEPTH-1];
    if (WEIGHT_TAIL_INIT_FILE != "") begin : gen_b_tail_init
        initial $readmemh(WEIGHT_TAIL_INIT_FILE, b_tail_words);
    end

    logic [511:0] b_tail_stage, b_tail_data;
    logic         b_sel_stage, b_sel_reg;

    always_ff @(posedge clk) begin
        if (b_read_enable) begin
            b_sel_stage <= b_rd_is_tail;
            if (b_rd_is_tail)
                b_tail_stage <= b_tail_words[b_rd_tail_addr];
        end
        b_sel_reg   <= b_sel_stage;
        b_tail_data <= b_tail_stage;

        if (b_write_enable && b_wr_is_tail)
            b_tail_words[b_wr_tail_addr] <= b_write_data;
    end

    assign b_read_data = b_sel_reg ? b_tail_data : b_main_data;

    // 4. INT32 MATMUL accumulator scratchpad BRAM
    mem #(
        .DATA_WIDTH      (32),
        .DEPTH           (C_DEPTH),
        .OUTPUT_REGISTER (0)
    ) c_mem (
        .clk          (clk),
        .read_enable  (c_read_enable),
        .read_addr    (c_read_addr),
        .read_data    (c_read_data),
        .write_enable (c_write_enable),
        .write_addr   (c_write_addr),
        .write_data   (c_write_data)
    );

    // 5. Row scales, norm gains, and RoPE constants BRAM
    mem #(
        .DATA_WIDTH      (16),
        .DEPTH           (CONST_DEPTH),
        .INIT_FILE       (CONST_INIT_FILE),
        .OUTPUT_REGISTER (0)
    ) const_mem (
        .clk          (clk),
        .read_enable  (const_read_enable),
        .read_addr    (const_read_addr),
        .read_data    (const_read_data),
        .write_enable (const_write_enable),
        .write_addr   (const_write_addr),
        .write_data   (const_write_data)
    );

    // 6. K and V INT8 cache BRAMs
    mem #(
        .DATA_WIDTH      (8),
        .DEPTH           (KV_DEPTH),
        .OUTPUT_REGISTER (0)
    ) k_cache (
        .clk          (clk),
        .read_enable  (k_read_enable),
        .read_addr    (k_read_addr),
        .read_data    (k_read_data),
        .write_enable (k_write_enable),
        .write_addr   (k_write_addr),
        .write_data   (k_write_data)
    );

    mem #(
        .DATA_WIDTH      (8),
        .DEPTH           (KV_DEPTH),
        .OUTPUT_REGISTER (0)
    ) v_cache (
        .clk          (clk),
        .read_enable  (v_read_enable),
        .read_addr    (v_read_addr),
        .read_data    (v_read_data),
        .write_enable (v_write_enable),
        .write_addr   (v_write_addr),
        .write_data   (v_write_data)
    );

    // 7. Per-position K and V packing shifts in distributed RAM
    (* ram_style = "distributed" *)
    logic [7:0] k_shift_mem [0:SHIFT_DEPTH-1];
    (* ram_style = "distributed" *)
    logic [7:0] v_shift_mem [0:SHIFT_DEPTH-1];

    always_ff @(posedge clk) begin
        if (k_shift_read_enable)
            k_shift_read_data <= k_shift_mem[k_shift_read_addr];
        if (k_shift_write_enable)
            k_shift_mem[k_shift_write_addr] <= k_shift_write_data;

        if (v_shift_read_enable)
            v_shift_read_data <= v_shift_mem[v_shift_read_addr];
        if (v_shift_write_enable)
            v_shift_mem[v_shift_write_addr] <= v_shift_write_data;
    end
endmodule
