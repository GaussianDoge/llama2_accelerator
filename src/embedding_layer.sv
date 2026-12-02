`timescale 1ns / 1ps
`include "stories260k_config.svh"

module embedding_layer (
    input  logic clk, rst, start,
    input  logic [8:0] token,
    input  logic [`LLAMA_ACT_AW-1:0] dest_base,
    output logic busy, done,

    output logic b_read_enable,
    output logic [12:0] b_read_addr,
    input  logic [511:0] b_read_data,
    output logic const_read_enable,
    output logic [`LLAMA_CONST_AW-1:0] const_read_addr,
    input  logic [15:0] const_read_data,
    output logic act_write_enable,
    output logic [`LLAMA_ACT_AW-1:0] act_write_addr,
    output logic [31:0] act_write_data
);
    typedef enum logic [1:0] {IDLE, READ_TILE, WAIT_TILE, STREAM} state_t;
    state_t state;
    logic [8:0] token_id;
    logic [`LLAMA_ACT_AW-1:0] base;
    logic [5:0] feature;
    logic [5:0] write_index;
    logic write_valid;
    logic signed [24:0] product;

    assign busy = state != IDLE || write_valid;
    assign b_read_enable = !rst && state == READ_TILE;
    assign b_read_addr = {4'b0, feature[5:3], token_id[8:3]};
    assign const_read_enable = b_read_enable && feature == 0;
    assign const_read_addr = {4'b0, token_id};

    // Both BRAM outputs hold between reads. Scale has 22 fractional bits,
    wire signed [7:0] code = b_read_data[8*{feature[2:0], token_id[2:0]} +: 8];
    wire round_up = product[5] && ((|product[4:0]) || product[6]);
    assign act_write_data = 32'($signed(product[24:6])) + 32'(round_up);
    assign act_write_addr = base + `LLAMA_ACT_AW'(write_index);
    assign act_write_enable = !rst && write_valid;

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            write_valid <= 1'b0;
            done <= 1'b0;
        end else begin
            write_valid <= state == STREAM;
            done <= write_valid && (&write_index);
            case (state)
                IDLE: if (start && !write_valid) begin
                    token_id <= token;
                    base <= dest_base;
                    feature <= '0;
                    state <= READ_TILE;
                end
                READ_TILE: state <= WAIT_TILE;
                WAIT_TILE: state <= STREAM;
                STREAM: begin
                    product <= code * $signed({1'b0, const_read_data});
                    write_index <= feature;
                    feature <= feature + 1'b1;
                    if (&feature[2:0])
                        state <= (&feature) ? IDLE : READ_TILE;
                end
            endcase
        end
    end
endmodule
