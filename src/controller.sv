`timescale 1ns / 1ps
`include "stories260k_config.svh"

module controller #(
    parameter int PROGRAM_WORDS = 24,  // 1..256, including END_TOKEN
    localparam int ADDR_WIDTH = PROGRAM_WORDS > 1 ? $clog2(PROGRAM_WORDS) : 1
) (
    input  logic clk, rst,  // active-high synchronous reset

    input  logic start_valid,
    output logic start_ready,
    input  logic [`LLAMA_COUNT_WIDTH-1:0] prompt_len, max_new,
    input  logic sample_on_arm,
    output logic prompt_ready,
    input  logic prompt_valid,
    input  logic [8:0] prompt_token,
    output logic out_valid,
    input  logic out_ready,
    output logic [8:0] out_token,
    output logic busy, done, error,

    // Synchronous instruction BRAM: read at the rising edge, hold when disabled.
    output logic inst_read_enable,
    output logic [ADDR_WIDTH-1:0] inst_addr,
    input  logic [31:0] inst,

    // One tensor command in flight. Return done after the final write commits.
    output logic exec_valid,
    input  logic exec_ready, exec_done,
    output logic [7:0] exec_pc, exec_op, exec_d, exec_a, exec_b,
    output logic [2:0] exec_layer,
    output logic [`LLAMA_POS_WIDTH-1:0] exec_pos,
    output logic [8:0] exec_token,
    output logic [15:0] exec_m, exec_n, exec_k,  // MATMUL dimensions
    output logic [31:0] exec_b_base,            // MATMUL B-bank byte offset
    input  logic [8:0] exec_selected_token,     // greedy SELECT result on done

    // ARM-mode SELECT waits here while the classifier logits remain available.
    output logic sample_request,
    input  logic sample_valid,
    input  logic [8:0] sample_token
);
    localparam logic [18:0] FIRST_LAYER_BASE = 19'h08000, LAYER_BYTES = 19'h0b400;
    typedef enum logic [1:0] {IDLE, GET_PROMPT, RUN} state_t;
    state_t state;
    logic [`LLAMA_COUNT_WIDTH-1:0] prompt_left, new_left;
    logic arm_sampling;
    logic [18:0] layer_base;

    logic fetch_valid, fetch_ready, decoded_valid, retire;
    logic [ADDR_WIDTH-1:0] fetch_pc;
    logic [31:0] fetch_inst;
    logic advance_layer, commit_token, redirect;
    logic [7:0] redirect_pc;
    wire more_prompt = prompt_left != 0;

    fetch #(.PROGRAM_WORDS(PROGRAM_WORDS)) fetch_stage (
        .clk, .rst, .enable(state == RUN), .redirect, .redirect_pc,
        .inst_read_enable, .inst_addr, .inst,
        .out_valid(fetch_valid), .out_ready(fetch_ready),
        .out_pc(fetch_pc), .out_inst(fetch_inst)
    );

    decoder decode_stage (
        .clk, .rst, .flush(redirect),
        .in_valid(fetch_valid), .in_ready(fetch_ready),
        .in_pc(8'(fetch_pc)), .in_inst(fetch_inst),
        .out_valid(decoded_valid), .out_ready(retire),
        .exec_pc, .exec_op, .exec_d, .exec_a, .exec_b,
        .layer_base, .exec_m, .exec_n, .exec_k, .exec_b_base
    );

    execute execute_stage (
        .clk, .rst, .instr_valid(decoded_valid), .op(exec_op), .a(exec_a), .b(exec_b), .retire,
        .more_layers(exec_layer != 3'd4), .more_prompt, .want_output(new_left != 0), .arm_sampling,
        .advance_layer, .commit_token, .redirect, .redirect_pc,
        .exec_valid, .exec_ready, .exec_done, .exec_selected_token,
        .sample_request, .sample_valid, .sample_token, .out_valid, .out_ready, .out_token
    );

    // A new job latches its configuration once. Each token reuses the same program.
    wire bad_length = prompt_len == '0 || prompt_len > `LLAMA_COUNT_WIDTH'(`LLAMA_CONTEXT_LENGTH);
    wire last_position = exec_pos == `LLAMA_POS_WIDTH'(`LLAMA_CONTEXT_LENGTH - 1);
    wire last_token = !more_prompt && (!out_valid || new_left == 1 || last_position);
    assign busy = state != IDLE;
    assign start_ready = !rst && state == IDLE;
    assign prompt_ready = state == GET_PROMPT;

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            done <= 1'b0;
            error <= 1'b0;
        end else begin
            done <= 1'b0;
            case (state)
                IDLE: if (start_valid) begin
                    error <= bad_length;
                    done <= bad_length;
                    state <= bad_length ? IDLE : GET_PROMPT;
                    prompt_left <= prompt_len;
                    new_left <= max_new;
                    arm_sampling <= sample_on_arm;
                    exec_pos <= '0;
                    exec_layer <= '0;
                    layer_base <= FIRST_LAYER_BASE;
                end
                GET_PROMPT: if (prompt_valid) begin
                    exec_token <= prompt_token;
                    prompt_left <= prompt_left - 1'b1;
                    state <= RUN;
                end
                RUN: begin
                    if (advance_layer) begin
                        exec_layer <= exec_layer + 1'b1;
                        layer_base <= layer_base + LAYER_BYTES;
                    end
                    if (commit_token) begin
                        exec_layer <= '0;
                        layer_base <= FIRST_LAYER_BASE;
                        if (out_valid) begin
                            exec_token <= out_token;
                            new_left <= new_left - 1'b1;
                        end
                        if (last_token) begin
                            done <= 1'b1;
                            state <= IDLE;
                        end else begin
                            exec_pos <= exec_pos + 1'b1;
                            state <= more_prompt ? GET_PROMPT : RUN;
                        end
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
