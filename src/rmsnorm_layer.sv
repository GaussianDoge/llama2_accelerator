`timescale 1ps/1ps

module rmsnorm_layer #(
    parameter int PRECISION = 8
) (
    input logic clk,
    input logic rst,
    input logic [63:0][PRECISION-1:0] activation,
    input logic [63:0][PRECISION-1:0] weights,
    output logic [63:0][PRECISION-1:0] out
);
    always_comb begin

    end

endmodule