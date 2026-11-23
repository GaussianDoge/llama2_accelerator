`timescale 1ns / 1ps

module mmu_core #(
    parameter int PRECISION = 8,
    parameter int ACC_WIDTH = 32,
    parameter int K = 8,
    localparam int LANES = 8
) (
    input  logic clk,
    input  logic rst,
    input  logic valid,
    output logic ready,
    input  logic [LANES-1:0][PRECISION-1:0] X,
    input  logic [LANES-1:0][PRECISION-1:0] Y,
    output logic done,
    output logic [LANES-1:0][LANES-1:0][ACC_WIDTH-1:0] result
);
    // Count K accepted beats, then allow 14 clocks for the last beat to drain.
    localparam int unsigned DONE_COUNT = K + 2 * (LANES - 1);
    localparam int COUNT_WIDTH = $clog2(DONE_COUNT + 1);
    logic [COUNT_WIDTH-1:0] count;
    logic accept;
    logic first_beat;

    assign ready = !rst && (count < COUNT_WIDTH'(K));
    assign accept = valid && ready;
    assign first_beat = accept && (count == '0);
    assign done = !rst && (count == COUNT_WIDTH'(DONE_COUNT));

    always_ff @(posedge clk or posedge rst) begin
        if (rst)
            count <= '0;
        else if (valid || !ready)
            count <= done ? '0 : count + 1'b1;
    end

    wire [PRECISION-1:0] x_path [0:LANES-1][0:LANES];
    wire [PRECISION-1:0] y_path [0:LANES][0:LANES-1];

    // Skew X by row and Y by column so a pair arrives at MAC [r][c]
    // together after r+c clocks. Empty input cycles inject zero lanes.
    for (genvar lane = 0; lane < LANES; lane++) begin : gen_skew
        logic [PRECISION-1:0] x_delay [0:lane];
        logic [PRECISION-1:0] y_delay [0:lane];
        assign x_delay[0] = accept ? X[lane] : '0;
        assign y_delay[0] = accept ? Y[lane] : '0;

        for (genvar d = 1; d <= lane; d++) begin : gen_delay
            always_ff @(posedge clk or posedge rst) begin
                if (rst) begin
                    x_delay[d] <= '0;
                    y_delay[d] <= '0;
                end else begin
                    x_delay[d] <= x_delay[d-1];
                    y_delay[d] <= y_delay[d-1];
                end
            end
        end
        assign x_path[lane][0] = x_delay[lane];
        assign y_path[0][lane] = y_delay[lane];
    end

    // Restart each sum on the first input edge, with the old tile drained.
    for (genvar r = 0; r < LANES; r++) begin : gen_row
        for (genvar c = 0; c < LANES; c++) begin : gen_col
            mac #(.PRECISION(PRECISION), .ACC_WIDTH(ACC_WIDTH)) pe (
                .clk      (clk),
                .rst      (rst),
                .in_side  (x_path[r][c]),
                .in_top   (y_path[r][c]),
                .sum      (result[r][c]),
                .out_side (x_path[r][c+1]),
                .out_top  (y_path[r+1][c]),
                .clear_sum(1'b0),
                .enable   (1'b1),
                .first    (first_beat)
            );
        end
    end
endmodule
