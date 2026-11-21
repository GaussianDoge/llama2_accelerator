`timescale 1ns / 1ps

module dot_vector #(
    parameter int PRECISION = 8
) (
    input logic clk,
    input logic rst,
    input valid,
    input logic signed [63:0][PRECISION-1:0] a,
    input logic signed [63:0][PRECISION-1:0] b,
    output logic signed [4*PRECISION-1:0] sum,
    output logic done
);

    logic [PRECISION-1:0] in_side;
    logic [PRECISION-1:0] in_top;
    logic [$clog2(VECTOR_LEN)-1:0] index;

    assign in_side = a[index];
    assign in_top = b[index];

    logic last_pair;
    assign last_pair = (index == LAST_INDEX);

    mac #(.PRECISION(PRECISION), .ACC_WIDTH(4*PRECISION)) mac_unit (
        .clk      (clk),
        .rst      (rst),
        .clear_sum(1'b0),
        .in_side  (in_side),
        .in_top   (In_top),
        .sum      (sum),
        .out_side (),
        .out_top  (),
        .enable   (1'b1),
        .first    (1'b0)
    );

    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            index <= '0;
            temp <= '0;
            sum <= '0;
        end else begin
            if (vlaid) begin
                index <= last_pair ? '0 : index + 1'b1;
            end
        end
    end
endmodule
