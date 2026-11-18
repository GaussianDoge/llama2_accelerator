`timescale 1ns / 1ps

// Each valid && ready beat supplies one inner-dimension index k. Signed
// byte lane i occupies bits [8*i +: 8]. Feed tokens[i] = A[i][k] and
// weights[i] = B[k][i] (W[i][k] for output-major model weights).
// Assert last on the final beat of a tile.
// On done, result[r][c] is the signed ACC_WIDTH-bit dot product for A*B.
// Sample it on the rising edge with done high. The next tile starts at zero.
module mmu #(
    parameter int ACC_WIDTH = 32,
    localparam int LANES = 8
) (
    input  logic clk,
    input  logic rst,
    input  logic valid,
    output logic ready,
    input  logic last,
    input  logic [LANES-1:0][7:0] tokens,
    input  logic [LANES-1:0][7:0] weights,
    output logic done,
    output logic [LANES-1:0][LANES-1:0][ACC_WIDTH-1:0] result
);
    // The last product reaches the bottom-right MAC after 14 hops.
    // Keep one further count for the cycle in which the tile is read.
    localparam int TAIL_CYCLES = 2 * (LANES - 1) + 1;
    logic [$clog2(TAIL_CYCLES+1)-1:0] tail_count;
    logic accept;

    assign ready = !rst && tail_count == 0;
    assign accept = valid && ready;
    assign done = tail_count == 1;

    always_ff @(posedge clk or posedge rst) begin
        if (rst)
            tail_count <= '0;
        else if (accept && last)
            tail_count <= TAIL_CYCLES;
        else if (tail_count != 0)
            tail_count <= tail_count - 1'b1;
    end

    wire [7:0] token_path  [0:LANES-1][0:LANES];
    wire [7:0] weight_path [0:LANES][0:LANES-1];

    // Delay row r by r clocks and column c by c clocks, so matching
    // operands meet at MAC [r][c] exactly r+c clocks after acceptance.
    // Injecting zeros on idle clocks lets in-flight products keep moving.
    for (genvar lane = 0; lane < LANES; lane++) begin : gen_skew
        logic [7:0] token_delay  [0:lane];
        logic [7:0] weight_delay [0:lane];
        assign token_delay[0]  = accept ? tokens[lane]  : 8'b0;
        assign weight_delay[0] = accept ? weights[lane] : 8'b0;

        for (genvar d = 1; d <= lane; d++) begin : gen_delay
            always_ff @(posedge clk or posedge rst) begin
                if (rst) begin
                    token_delay[d]  <= '0;
                    weight_delay[d] <= '0;
                end else begin
                    token_delay[d]  <= token_delay[d-1];
                    weight_delay[d] <= weight_delay[d-1];
                end
            end
        end
        assign token_path[lane][0]  = token_delay[lane];
        assign weight_path[0][lane] = weight_delay[lane];
    end

    for (genvar r = 0; r < LANES; r++) begin : gen_row
        for (genvar c = 0; c < LANES; c++) begin : gen_col
            mac #(.PRECISION(8), .ACC_WIDTH(ACC_WIDTH)) pe (
                .clk      (clk),
                .rst      (rst),
                .in_side  (token_path[r][c]),
                .in_top   (weight_path[r][c]),
                .sum      (result[r][c]),
                .out_side (token_path[r][c+1]),
                .out_top  (weight_path[r+1][c]),
                .clear_sum(done)
            );
        end
    end
endmodule
