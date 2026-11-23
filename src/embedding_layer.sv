`timescale 1ps / 1ps

module embedding_layer #(
    parameter int PRECISION = 8
) (
    input logic [8:0] index,
    input logic [511:0][63:0][PRECISION-1:0] embedding,
    output logic [63:0][PRECISION-1:0] out
);
    assign out = embedding[index];

endmodule