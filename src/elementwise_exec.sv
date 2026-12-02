`timescale 1ns / 1ps
`include "stories260k_config.svh"

// Stream A[i], B[i] from the activation bank for ADD or SWIGLU.
module elementwise_exec #(
    parameter SWIGLU_LUT_FILE = "src/swiglu_lut.mem"
) (
    input  logic clk, rst, start,
    input  logic use_swiglu,
    input  logic [`LLAMA_ACT_AW-1:0] a_base, b_base, dest_base,
    output logic busy, done,

    output logic act_read_enable,
    output logic [`LLAMA_ACT_AW-1:0] act_read_addr,
    input  logic [31:0] act_read_data,
    output logic act_write_enable,
    output logic [`LLAMA_ACT_AW-1:0] act_write_addr,
    output logic [31:0] act_write_data
);
    logic swiglu_mode;
    logic [`LLAMA_ACT_AW-1:0] a_word_base, b_word_base, dest_word_base;
    logic [8:0] read_index, read_limit;
    logic [7:0] write_index, last_index;
    logic read_valid, read_b, operands_valid;
    logic [31:0] operand_a, operand_b;

    wire add_valid = operands_valid && !swiglu_mode;
    logic sum_valid, add_out_valid, swiglu_out_valid;
    logic signed [32:0] sum;
    logic [31:0] add_result, swiglu_result;

    function automatic logic [31:0] saturate_sum(input logic signed [32:0] value);
        if (value > 33'sd2147483647) return 32'h7fff_ffff;
        if (value < -33'sd2147483648) return 32'h8000_0000;
        return value[31:0];
    endfunction

    assign act_read_enable = !rst && busy && read_index != read_limit;
    assign act_read_addr = (read_index[0] ? b_word_base : a_word_base) +
                           `LLAMA_ACT_AW'(read_index[8:1]);
    assign act_write_enable = !rst && (add_out_valid || swiglu_out_valid);
    assign act_write_addr = dest_word_base + `LLAMA_ACT_AW'(write_index);
    assign act_write_data = swiglu_mode ? swiglu_result : add_result;

    swiglu #(.LUT_FILE(SWIGLU_LUT_FILE)) u_swiglu (
        .clk, .rst, .in_valid(operands_valid && swiglu_mode),
        .gate(operand_a), .up(operand_b), .out_valid(swiglu_out_valid), .result(swiglu_result)
    );

    always_ff @(posedge clk) begin
        if (read_valid) begin
            if (read_b) operand_b <= act_read_data;
            else operand_a <= act_read_data;
        end
        if (add_valid)
            sum <= $signed({operand_a[31], operand_a}) + $signed({operand_b[31], operand_b});
        if (sum_valid) add_result <= saturate_sum(sum);
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            {busy, done, read_valid, operands_valid, sum_valid, add_out_valid} <= '0;
        end else begin
            read_valid <= act_read_enable;
            operands_valid <= read_valid && read_b;
            sum_valid <= add_valid;
            add_out_valid <= sum_valid;
            done <= act_write_enable && write_index == last_index;

            if (act_read_enable) begin
                read_b <= read_index[0];
                read_index <= read_index + 1'b1;
            end
            if (start && !busy) begin
                swiglu_mode <= use_swiglu;
                a_word_base <= a_base;
                b_word_base <= b_base;
                dest_word_base <= dest_base;
                read_index <= '0;
                write_index <= '0;
                read_limit <= use_swiglu ? 9'd344 : 9'd128;
                last_index <= use_swiglu ? 8'd171 : 8'd63;
                busy <= 1'b1;
            end else if (act_write_enable) begin
                write_index <= write_index + 1'b1;
                if (write_index == last_index) busy <= 1'b0;
            end
        end
    end
endmodule
