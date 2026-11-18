`timescale 1ns / 1ps

module mac  #(
    parameter int PRECISION = 8,
    parameter int ACC_WIDTH = 32
) (
    input logic clk,
    input logic rst,
    input logic signed [PRECISION-1:0] in_side,
    input logic signed [PRECISION-1:0] in_top,
    output logic signed [ACC_WIDTH-1:0] sum,
    output logic [PRECISION-1:0] out_side,
    output logic [PRECISION-1:0] out_top,
    input logic clear_sum
);

    // On each clk cycle
    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            sum <= '0;
            out_side <= '0;
            out_top  <= '0;
        end else begin
            // pass A and B on to the next mac
            out_side <= in_side;
            out_top <= in_top;

            if (clear_sum)
                sum <= '0;
            else
                sum <= sum + in_side * in_top;
        end
    end

endmodule
