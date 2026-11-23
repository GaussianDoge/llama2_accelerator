`timescale 1ns / 1ps
// It accepts two 8x8 Int8 martices and perform dot product

module mmu #(
    parameter int PRECISION = 8,
    parameter int ACC_WIDTH = 32,
    parameter int K = 8,
    localparam int LANES = 8
) (
    input  logic clk,
    input  logic rst,

    // Start on valid && ready. Hold both matrices for the K feed clocks
    // starting at that edge. The wrapper reads one column and row per clock.
    input  logic valid,
    input  logic [LANES-1:0][K-1:0][PRECISION-1:0] X,
    input  logic [K-1:0][LANES-1:0][PRECISION-1:0] Y,

    output logic ready,
    output logic done,
    output logic [LANES-1:0][LANES-1:0][ACC_WIDTH-1:0] result
);
    localparam int INDEX_WIDTH = (K > 1) ? $clog2(K) : 1;
    localparam logic [INDEX_WIDTH-1:0] LAST_K = INDEX_WIDTH'(K - 1);
    logic [INDEX_WIDTH-1:0] k;
    logic core_valid;
    logic core_ready;
    wire [LANES-1:0][PRECISION-1:0] x_col;

    assign ready = core_ready && (k == '0);
    assign core_valid = valid || (k != '0);

    always_ff @(posedge clk or posedge rst) begin
        if (rst)
            k <= '0;
        else if (core_valid && core_ready)
            k <= (k == LAST_K) ? '0 : k + 1'b1;
    end

    for (genvar lane = 0; lane < LANES; lane++) begin : gen_column
        assign x_col[lane] = X[lane][k];
    end

    mmu_core #(.PRECISION(PRECISION), .ACC_WIDTH(ACC_WIDTH), .K(K)) core (
        .clk    (clk),
        .rst    (rst),
        .valid  (core_valid),
        .ready  (core_ready),
        .X      (x_col),
        .Y      (Y[k]),
        .done   (done),
        .result (result)
    );
endmodule
