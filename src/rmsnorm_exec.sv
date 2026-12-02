`timescale 1ns / 1ps
`include "stories260k_config.svh"

// Load the vector and gains from BRAM, run RMSNorm, and store the result.
module rmsnorm_exec (
    input  logic clk, rst, start,
    input  logic [`LLAMA_ACT_AW-1:0] src_base, dest_base,
    input  logic [7:0] gain_id,
    input  logic [2:0] layer,
    output logic busy, done,

    output logic act_read_enable,
    output logic [`LLAMA_ACT_AW-1:0] act_read_addr,
    input  logic signed [31:0] act_read_data,
    output logic const_read_enable,
    output logic [`LLAMA_CONST_AW-1:0] const_read_addr,
    input  logic signed [15:0] const_read_data,
    output logic act_write_enable,
    output logic [`LLAMA_ACT_AW-1:0] act_write_addr,
    output logic [31:0] act_write_data
);
    typedef enum logic [2:0] {IDLE, LOAD, START_NORM, WAIT_NORM, STORE} state_t;
    state_t state;

    logic [`LLAMA_ACT_AW-1:0] source, dest;
    logic [`LLAMA_CONST_AW-1:0] gain_base, gain_start;
    wire [`LLAMA_CONST_AW-1:0] layer_offset = `LLAMA_CONST_AW'({layer, 6'd0});
    always_comb begin
        case (gain_id)
            8'h21:   gain_start = `LLAMA_CONST_AW'(3512) + layer_offset;
            8'h26:   gain_start = `LLAMA_CONST_AW'(3832) + layer_offset;
            default: gain_start = `LLAMA_CONST_AW'(4152);
        endcase
    end

    logic [63:0][31:0] xb, out;
    logic [63:0][15:0] weights;
    logic [68:0] ss;
    logic [6:0] read_index;
    logic [5:0] load_index, write_index;
    logic read_valid, operand_valid, square_valid;
    logic last_operand, last_square;
    logic signed [31:0] operand;
    logic [63:0] square;
    logic norm_done;

    assign busy = state != IDLE;
    assign act_read_enable = !rst && state == LOAD && !read_index[6];
    assign act_read_addr = source + `LLAMA_ACT_AW'(read_index[5:0]);
    assign const_read_enable = act_read_enable;
    assign const_read_addr = gain_base + `LLAMA_CONST_AW'(read_index[5:0]);
    assign act_write_enable = !rst && state == STORE;
    assign act_write_addr = dest + `LLAMA_ACT_AW'(write_index);
    assign act_write_data = out[write_index];

    rmsnorm_layer u_layer (
        .clk, .rst, .start(state == START_NORM), .ss, .xb, .weights,
        .out, .done(norm_done)
    );

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            done <= 1'b0;
            read_valid <= 1'b0;
            operand_valid <= 1'b0;
            square_valid <= 1'b0;
        end else begin
            done <= act_write_enable && (&write_index);
            read_valid <= act_read_enable;
            operand_valid <= read_valid;
            square_valid <= operand_valid;

            if (act_read_enable) begin
                load_index <= read_index[5:0];
                read_index <= read_index + 1'b1;
            end
            if (read_valid) begin
                xb[load_index] <= act_read_data;
                weights[load_index] <= const_read_data;
                operand <= act_read_data;
                last_operand <= &load_index;
            end
            if (operand_valid) begin
                square <= operand * operand;
                last_square <= last_operand;
            end

            case (state)
                IDLE: if (start) begin
                    source <= src_base;
                    dest <= dest_base;
                    gain_base <= gain_start;
                    read_index <= '0;
                    write_index <= '0;
                    ss <= 69'd2748800;  // 64 * round(1e-5 * 2^32)
                    state <= LOAD;
                end
                LOAD: if (square_valid) begin
                    ss <= ss + 69'(square);
                    if (last_square) state <= START_NORM;
                end
                START_NORM: state <= WAIT_NORM;
                WAIT_NORM: if (norm_done) state <= STORE;
                STORE: begin
                    write_index <= write_index + 1'b1;
                    if (&write_index) state <= IDLE;
                end
            endcase
        end
    end
endmodule
