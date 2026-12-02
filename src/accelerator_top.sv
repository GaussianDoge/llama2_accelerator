`timescale 1ns / 1ps
`include "stories260k_config.svh"

module accelerator_top #(
    parameter int PROGRAM_WORDS     = 24,
    parameter PROG_INIT_FILE        = "isa/forward.mem",
    parameter WEIGHT_INIT_FILE      = "",
    parameter WEIGHT_TAIL_INIT_FILE = "",
    parameter CONST_INIT_FILE       = "",
    parameter SWIGLU_LUT_FILE       = "src/swiglu_lut.mem",
    localparam int ACT_AW           = `LLAMA_ACT_AW,
    localparam int A_AW             = 5,
    localparam int B_AW             = 13,
    localparam int C_AW             = 9,
    localparam int CONST_AW         = `LLAMA_CONST_AW,
    localparam int PROG_AW          = (PROGRAM_WORDS > 1) ? $clog2(PROGRAM_WORDS) : 1
) (
    input  logic clk,
    input  logic rst,  // active-high synchronous reset

    // Host / AXI control & token streaming interface
    input  logic       start_valid,
    output logic       start_ready,
    input  logic [`LLAMA_COUNT_WIDTH-1:0] prompt_len, max_new,
    input  logic       sample_on_arm,
    output logic       prompt_ready,
    input  logic       prompt_valid,
    input  logic [8:0] prompt_token,
    output logic       out_valid,
    input  logic       out_ready,
    output logic [8:0] out_token,
    output logic       busy,
    output logic       done,
    output logic       error,

    // ARM-mode SELECT handshake
    output logic       sample_request,
    input  logic       sample_valid,
    input  logic [8:0] sample_token,

    // Extension command port for the remaining tensor operations
    output logic        ext_exec_valid,
    input  logic        ext_exec_ready,
    input  logic        ext_exec_done,
    output logic [7:0]  ext_exec_pc,
    output logic [7:0]  ext_exec_op,
    output logic [7:0]  ext_exec_d,
    output logic [7:0]  ext_exec_a,
    output logic [7:0]  ext_exec_b,
    output logic [2:0]  ext_exec_layer,
    output logic [`LLAMA_POS_WIDTH-1:0] ext_exec_pos,
    output logic [8:0]  ext_exec_token,
    input  logic [8:0]  ext_exec_selected_token,

    // Activation scratchpad access while the internal execution units are idle
    input  logic              ext_act_read_enable,
    input  logic [ACT_AW-1:0] ext_act_read_addr,
    output logic [31:0]       ext_act_read_data,
    input  logic              ext_act_write_enable,
    input  logic [ACT_AW-1:0] ext_act_write_addr,
    input  logic [31:0]       ext_act_write_data,

    // Optional write ports for TB / runtime initialization (tie low for ROM synthesis)
    input  logic                ext_b_write_enable,
    input  logic [B_AW-1:0]     ext_b_write_addr,
    input  logic [511:0]        ext_b_write_data,
    input  logic                ext_const_write_enable,
    input  logic [CONST_AW-1:0] ext_const_write_addr,
    input  logic [15:0]         ext_const_write_data
);
    localparam logic [7:0] OP_EMBED = 8'h01, OP_RMSNORM = 8'h02, OP_MATMUL = 8'h03;
    localparam logic [7:0] OP_ROPE = 8'h04, OP_KV_STORE = 8'h05;
    localparam logic [7:0] OP_ATTN_SCORE = 8'h06, OP_SOFTMAX = 8'h07, OP_ATTN_MIX = 8'h08;
    localparam logic [7:0] OP_ADD = 8'h09, OP_SWIGLU = 8'h0a;
    localparam logic [7:0] TENSOR_K = 8'h04;
    `include "tensor_base.svh"

    // Instruction ROM signals
    logic               inst_read_enable;
    logic [PROG_AW-1:0] inst_addr;
    logic [31:0]        inst;

    // Controller <-> execution dispatcher signals
    logic        exec_valid, exec_ready, exec_done;
    logic [7:0]  exec_pc, exec_op, exec_d, exec_a, exec_b;
    logic [2:0]  exec_layer;
    logic [`LLAMA_POS_WIDTH-1:0] exec_pos;
    logic [8:0]  exec_token;
    logic [15:0] exec_m, exec_n, exec_k;
    logic [31:0] exec_b_base;
    logic [8:0]  exec_selected_token;

    // MATMUL wrapper handshake & shared matmul.sv command signals
    logic        mm_exec_ready, mm_exec_done;
    logic        mm_valid, mm_ready, mm_done;
    logic [31:0] mm_a_base, mm_b_base, mm_c_base;
    logic [15:0] mm_m, mm_n, mm_k;

    // matmul.sv <-> main_mem.sv signals
    logic               mm_read_enable, mm_c_write_enable;
    logic [25:0]        mm_a_read_addr, mm_b_read_addr;
    logic [511:0]       a_read_data, b_read_data;
    logic [29:0]        mm_c_write_addr;
    logic signed [31:0] mm_c_write_data;

    typedef struct packed {
        logic re;
        logic [ACT_AW-1:0] ra;
        logic we;
        logic [ACT_AW-1:0] wa;
        logic [31:0] wd;
    } act_port_t;
    act_port_t act, mm_act, norm_act, rope_act, score_act, softmax_act, mix_act, elementwise_act;
    logic [31:0] act_read_data;
    logic embed_busy, embed_done, embed_b_re, embed_const_re, embed_we;
    logic [B_AW-1:0] embed_b_ra;
    logic [CONST_AW-1:0] embed_const_ra, norm_const_ra;
    logic [ACT_AW-1:0] embed_wa;
    logic [31:0] embed_wd;
    logic norm_busy, norm_done, norm_const_re;
    logic rope_busy, rope_done, rope_const_re;
    logic [CONST_AW-1:0] rope_const_ra;
    logic softmax_busy, softmax_done;
    logic kv_busy, kv_done, kv_re;
    logic [ACT_AW-1:0] kv_ra;
    logic k_we, v_we, k_shift_we, v_shift_we;
    logic [`LLAMA_KV_AW-1:0] kv_wa;
    logic [`LLAMA_KV_SHIFT_AW-1:0] kv_shift_wa;
    logic [7:0] kv_wd, kv_shift_wd;
    logic score_busy, score_done;
    logic k_re, k_shift_re;
    logic [`LLAMA_KV_AW-1:0] k_ra;
    logic [`LLAMA_KV_SHIFT_AW-1:0] k_shift_ra;
    logic [7:0] k_rd, k_shift_rd;
    logic mix_busy, mix_done;
    logic v_re, v_shift_re;
    logic [`LLAMA_KV_AW-1:0] v_ra;
    logic [`LLAMA_KV_SHIFT_AW-1:0] v_shift_ra;
    logic [7:0] v_rd, v_shift_rd;
    logic elementwise_busy, elementwise_done;

    // MATMUL tile, accumulator and scale ports
    logic                wrp_a_we;
    logic [A_AW-1:0]     wrp_a_wa;
    logic [511:0]        wrp_a_wd;
    logic                wrp_c_re;
    logic [C_AW-1:0]     wrp_c_ra;
    logic [31:0]         c_read_data;
    logic                wrp_const_re;
    logic [CONST_AW-1:0] wrp_const_ra;
    logic [15:0]         const_read_data;

    wire is_matmul = (exec_op == OP_MATMUL);
    wire [ACT_AW-1:0] src_base = tensor_base_word(exec_a);
    wire [ACT_AW-1:0] dest_base = tensor_base_word(exec_d);

    always_comb begin
        ext_exec_valid = 1'b0;
        case (exec_op)
            OP_EMBED:   {exec_ready, exec_done} = {!rst && !embed_busy, embed_done};
            OP_RMSNORM: {exec_ready, exec_done} = {!rst && !norm_busy, norm_done};
            OP_MATMUL:  {exec_ready, exec_done} = {mm_exec_ready, mm_exec_done};
            OP_ROPE:    {exec_ready, exec_done} = {!rst && !rope_busy, rope_done};
            OP_KV_STORE: {exec_ready, exec_done} = {!rst && !kv_busy, kv_done};
            OP_ATTN_SCORE: {exec_ready, exec_done} = {!rst && !score_busy, score_done};
            OP_SOFTMAX: {exec_ready, exec_done} = {!rst && !softmax_busy, softmax_done};
            OP_ATTN_MIX: {exec_ready, exec_done} = {!rst && !mix_busy, mix_done};
            OP_ADD, OP_SWIGLU: {exec_ready, exec_done} = {!rst && !elementwise_busy, elementwise_done};
            default: begin
                {exec_ready, exec_done} = {ext_exec_ready, ext_exec_done};
                ext_exec_valid = exec_valid;
            end
        endcase
    end
    assign exec_selected_token = ext_exec_selected_token;
    assign ext_exec_pc    = exec_pc;
    assign ext_exec_op    = exec_op;
    assign ext_exec_d     = exec_d;
    assign ext_exec_a     = exec_a;
    assign ext_exec_b     = exec_b;
    assign ext_exec_layer = exec_layer;
    assign ext_exec_pos   = exec_pos;
    assign ext_exec_token = exec_token;

    assign ext_act_read_data = act_read_data;
    always_comb begin
        act = {ext_act_read_enable, ext_act_read_addr,
               ext_act_write_enable, ext_act_write_addr, ext_act_write_data};
        if (!mm_exec_ready) act = mm_act;
        else if (norm_busy) act = norm_act;
        else if (rope_busy) act = rope_act;
        else if (kv_busy) act = {kv_re, kv_ra, 1'b0, {ACT_AW{1'b0}}, 32'd0};
        else if (score_busy) act = score_act;
        else if (softmax_busy) act = softmax_act;
        else if (mix_busy) act = mix_act;
        else if (elementwise_busy) act = elementwise_act;
        else if (embed_busy) act = {1'b0, {ACT_AW{1'b0}}, embed_we, embed_wa, embed_wd};
    end

    // 1. Instruction ROM (1-cycle synchronous read, holds output when disabled)
    mem #(
        .DATA_WIDTH      (32),
        .DEPTH           (PROGRAM_WORDS),
        .INIT_FILE       (PROG_INIT_FILE),
        .OUTPUT_REGISTER (0)
    ) u_imem (
        .clk          (clk),
        .read_enable  (inst_read_enable),
        .read_addr    (inst_addr),
        .read_data    (inst),
        .write_enable (1'b0),
        .write_addr   ('0),
        .write_data   ('0)
    );

    // 2. Program controller
    controller #(
        .PROGRAM_WORDS (PROGRAM_WORDS)
    ) u_controller (
        .clk                 (clk),
        .rst                 (rst),
        .start_valid         (start_valid),
        .start_ready         (start_ready),
        .prompt_len          (prompt_len),
        .max_new             (max_new),
        .sample_on_arm       (sample_on_arm),
        .prompt_ready        (prompt_ready),
        .prompt_valid        (prompt_valid),
        .prompt_token        (prompt_token),
        .out_valid           (out_valid),
        .out_ready           (out_ready),
        .out_token           (out_token),
        .busy                (busy),
        .done                (done),
        .error               (error),
        .inst_read_enable    (inst_read_enable),
        .inst_addr           (inst_addr),
        .inst                (inst),
        .exec_valid          (exec_valid),
        .exec_ready          (exec_ready),
        .exec_done           (exec_done),
        .exec_pc             (exec_pc),
        .exec_op             (exec_op),
        .exec_d              (exec_d),
        .exec_a              (exec_a),
        .exec_b              (exec_b),
        .exec_layer          (exec_layer),
        .exec_pos            (exec_pos),
        .exec_token          (exec_token),
        .exec_m              (exec_m),
        .exec_n              (exec_n),
        .exec_k              (exec_k),
        .exec_b_base         (exec_b_base),
        .exec_selected_token (exec_selected_token),
        .sample_request      (sample_request),
        .sample_valid        (sample_valid),
        .sample_token        (sample_token)
    );

    embedding_layer u_embed (
        .clk, .rst, .start(exec_valid && exec_op == OP_EMBED),
        .token(exec_token), .dest_base, .busy(embed_busy), .done(embed_done),
        .b_read_enable(embed_b_re), .b_read_addr(embed_b_ra), .b_read_data,
        .const_read_enable(embed_const_re), .const_read_addr(embed_const_ra), .const_read_data,
        .act_write_enable(embed_we), .act_write_addr(embed_wa), .act_write_data(embed_wd)
    );

    rmsnorm_exec u_norm (
        .clk, .rst, .start(exec_valid && exec_op == OP_RMSNORM),
        .src_base, .dest_base, .gain_id(exec_b), .layer(exec_layer),
        .busy(norm_busy), .done(norm_done),
        .act_read_enable(norm_act.re), .act_read_addr(norm_act.ra), .act_read_data,
        .const_read_enable(norm_const_re), .const_read_addr(norm_const_ra), .const_read_data,
        .act_write_enable(norm_act.we), .act_write_addr(norm_act.wa), .act_write_data(norm_act.wd)
    );

    rope_exec u_rope (
        .clk, .rst, .start(exec_valid && exec_op == OP_ROPE),
        .src_base, .dest_base, .pos(exec_pos), .is_key(exec_a == TENSOR_K),
        .busy(rope_busy), .done(rope_done),
        .act_read_enable(rope_act.re), .act_read_addr(rope_act.ra), .act_read_data,
        .const_read_enable(rope_const_re), .const_read_addr(rope_const_ra), .const_read_data,
        .act_write_enable(rope_act.we), .act_write_addr(rope_act.wa), .act_write_data(rope_act.wd)
    );

    kv_store_exec u_kv_store (
        .clk, .rst, .start(exec_valid && exec_op == OP_KV_STORE),
        .key_base(src_base), .value_base(tensor_base_word(exec_b)),
        .layer(exec_layer), .pos(exec_pos), .busy(kv_busy), .done(kv_done),
        .act_read_enable(kv_re), .act_read_addr(kv_ra), .act_read_data,
        .k_write_enable(k_we), .v_write_enable(v_we),
        .cache_write_addr(kv_wa), .cache_write_data(kv_wd),
        .k_shift_write_enable(k_shift_we), .v_shift_write_enable(v_shift_we),
        .shift_write_addr(kv_shift_wa), .shift_write_data(kv_shift_wd)
    );

    attention u_attention (
        .clk, .rst, .start(exec_valid && exec_op == OP_ATTN_SCORE),
        .query_base(src_base), .score_base(dest_base), .layer(exec_layer), .pos(exec_pos),
        .busy(score_busy), .done(score_done),
        .act_read_enable(score_act.re), .act_read_addr(score_act.ra), .act_read_data,
        .act_write_enable(score_act.we), .act_write_addr(score_act.wa), .act_write_data(score_act.wd),
        .k_read_enable(k_re), .k_read_addr(k_ra), .k_read_data(k_rd),
        .k_shift_read_enable(k_shift_re), .k_shift_read_addr(k_shift_ra), .k_shift_read_data(k_shift_rd)
    );

    softmax_exec u_softmax (
        .clk, .rst, .start(exec_valid && exec_op == OP_SOFTMAX),
        .dest_base, .pos(exec_pos), .busy(softmax_busy), .done(softmax_done),
        .act_read_enable(softmax_act.re), .act_read_addr(softmax_act.ra), .act_read_data,
        .act_write_enable(softmax_act.we), .act_write_addr(softmax_act.wa), .act_write_data(softmax_act.wd)
    );

    attn_mix_exec u_attn_mix (
        .clk, .rst, .start(exec_valid && exec_op == OP_ATTN_MIX),
        .prob_base(src_base), .ctx_base(dest_base), .layer(exec_layer), .pos(exec_pos),
        .busy(mix_busy), .done(mix_done),
        .act_read_enable(mix_act.re), .act_read_addr(mix_act.ra), .act_read_data,
        .act_write_enable(mix_act.we), .act_write_addr(mix_act.wa), .act_write_data(mix_act.wd),
        .v_read_enable(v_re), .v_read_addr(v_ra), .v_read_data(v_rd),
        .v_shift_read_enable(v_shift_re), .v_shift_read_addr(v_shift_ra), .v_shift_read_data(v_shift_rd)
    );

    elementwise_exec #(.SWIGLU_LUT_FILE(SWIGLU_LUT_FILE)) u_elementwise (
        .clk, .rst, .start(exec_valid && (exec_op == OP_ADD || exec_op == OP_SWIGLU)),
        .use_swiglu(exec_op == OP_SWIGLU),
        .a_base(src_base), .b_base(tensor_base_word(exec_b)), .dest_base,
        .busy(elementwise_busy), .done(elementwise_done),
        .act_read_enable(elementwise_act.re), .act_read_addr(elementwise_act.ra), .act_read_data,
        .act_write_enable(elementwise_act.we), .act_write_addr(elementwise_act.wa),
        .act_write_data(elementwise_act.wd)
    );

    // 3. MATMUL execution wrapper (OP == 0x03)
    matmul_exec #(
        .ACT_AW   (ACT_AW),
        .A_AW     (A_AW),
        .C_AW     (C_AW),
        .CONST_AW (CONST_AW)
    ) u_matmul_exec (
        .clk               (clk),
        .rst               (rst),
        .exec_valid        (exec_valid && is_matmul),
        .exec_ready        (mm_exec_ready),
        .exec_done         (mm_exec_done),
        .exec_d            (exec_d),
        .exec_a            (exec_a),
        .exec_b            (exec_b),
        .exec_layer        (exec_layer),
        .exec_m            (exec_m),
        .exec_n            (exec_n),
        .exec_k            (exec_k),
        .exec_b_base       (exec_b_base),
        .mm_valid          (mm_valid),
        .mm_ready          (mm_ready),
        .mm_done           (mm_done),
        .mm_a_base         (mm_a_base),
        .mm_b_base         (mm_b_base),
        .mm_c_base         (mm_c_base),
        .mm_m              (mm_m),
        .mm_n              (mm_n),
        .mm_k              (mm_k),
        .act_read_enable   (mm_act.re),
        .act_read_addr     (mm_act.ra),
        .act_read_data     (act_read_data),
        .act_write_enable  (mm_act.we),
        .act_write_addr    (mm_act.wa),
        .act_write_data    (mm_act.wd),
        .a_write_enable    (wrp_a_we),
        .a_write_addr      (wrp_a_wa),
        .a_write_data      (wrp_a_wd),
        .c_read_enable     (wrp_c_re),
        .c_read_addr       (wrp_c_ra),
        .c_read_data       (c_read_data),
        .const_read_enable (wrp_const_re),
        .const_read_addr   (wrp_const_ra),
        .const_read_data   (const_read_data)
    );

    // 4. Shared 8x8 INT8 systolic matrix multiply core
    matmul u_matmul (
        .clk            (clk),
        .rst            (rst),
        .valid          (mm_valid),
        .ready          (mm_ready),
        .a_base         (mm_a_base),
        .b_base         (mm_b_base),
        .c_base         (mm_c_base),
        .m              (mm_m),
        .n              (mm_n),
        .k              (mm_k),
        .done           (mm_done),
        .read_enable    (mm_read_enable),
        .a_read_addr    (mm_a_read_addr),
        .b_read_addr    (mm_b_read_addr),
        .a_read_data    (a_read_data),
        .b_read_data    (b_read_data),
        .c_write_enable (mm_c_write_enable),
        .c_write_addr   (mm_c_write_addr),
        .c_write_data   (mm_c_write_data)
    );

    // 5. Unified on-chip memory subsystem
    main_mem #(
        .WEIGHT_INIT_FILE      (WEIGHT_INIT_FILE),
        .WEIGHT_TAIL_INIT_FILE (WEIGHT_TAIL_INIT_FILE),
        .CONST_INIT_FILE       (CONST_INIT_FILE)
    ) u_main_mem (
        .clk                  (clk),
        .act_read_enable      (act.re),
        .act_read_addr        (act.ra),
        .act_read_data        (act_read_data),
        .act_write_enable     (act.we),
        .act_write_addr       (act.wa),
        .act_write_data       (act.wd),
        .a_read_enable        (mm_read_enable),
        .a_read_addr          (mm_a_read_addr[A_AW-1:0]),
        .a_read_data          (a_read_data),
        .a_write_enable       (wrp_a_we),
        .a_write_addr         (wrp_a_wa),
        .a_write_data         (wrp_a_wd),
        .b_read_enable        (embed_b_re || mm_read_enable),
        .b_read_addr          (embed_b_re ? embed_b_ra : mm_b_read_addr[B_AW-1:0]),
        .b_read_data          (b_read_data),
        .b_write_enable       (ext_b_write_enable),
        .b_write_addr         (ext_b_write_addr),
        .b_write_data         (ext_b_write_data),
        .c_read_enable        (wrp_c_re),
        .c_read_addr          (wrp_c_ra),
        .c_read_data          (c_read_data),
        .c_write_enable       (mm_c_write_enable),
        .c_write_addr         (mm_c_write_addr[C_AW-1:0]),
        .c_write_data         (mm_c_write_data),
        .const_read_enable    (rope_const_re || embed_const_re || norm_const_re || wrp_const_re),
        .const_read_addr      (rope_const_re ? rope_const_ra : embed_const_re ? embed_const_ra :
                               norm_const_re ? norm_const_ra : wrp_const_ra),
        .const_read_data      (const_read_data),
        .const_write_enable   (ext_const_write_enable),
        .const_write_addr     (ext_const_write_addr),
        .const_write_data     (ext_const_write_data),
        .k_read_enable        (k_re),
        .k_read_addr          (k_ra),
        .k_read_data          (k_rd),
        .k_write_enable       (k_we),
        .k_write_addr         (kv_wa),
        .k_write_data         (kv_wd),
        .v_read_enable        (v_re),
        .v_read_addr          (v_ra),
        .v_read_data          (v_rd),
        .v_write_enable       (v_we),
        .v_write_addr         (kv_wa),
        .v_write_data         (kv_wd),
        .k_shift_read_enable  (k_shift_re),
        .k_shift_read_addr    (k_shift_ra),
        .k_shift_read_data    (k_shift_rd),
        .k_shift_write_enable (k_shift_we),
        .k_shift_write_addr   (kv_shift_wa),
        .k_shift_write_data   (kv_shift_wd),
        .v_shift_read_enable  (v_shift_re),
        .v_shift_read_addr    (v_shift_ra),
        .v_shift_read_data    (v_shift_rd),
        .v_shift_write_enable (v_shift_we),
        .v_shift_write_addr   (kv_shift_wa),
        .v_shift_write_data   (kv_shift_wd)
    );
endmodule
