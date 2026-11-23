`timescale 1ns / 1ps

module dot_vector #(
    parameter int PRECISION = 8,
    parameter int ACC_WIDTH = 32
) (
    input logic clk,
    input logic rst,

    // Start on valid && ready. Hold both vectors through all eight MAC clocks.
    input logic valid,
    input logic [63:0][PRECISION-1:0] a,
    input logic [63:0][PRECISION-1:0] b,

    // Sample sum on the rising edge with done high.
    output logic signed [ACC_WIDTH-1:0] sum,
    output logic ready,
    output logic done
);
    localparam int LANES = 8;
    localparam int LANE_SUM_WIDTH = 2 * PRECISION + 3;

    logic [2:0] group_index;
    wire first_group = (group_index == '0);
    wire mac_enable = !first_group || (valid && ready);

    assign ready = !rst && first_group;

    wire signed [LANE_SUM_WIDTH-1:0] lane_sum [0:LANES-1];
    wire signed [LANE_SUM_WIDTH:0] pair_sum [0:3];
    wire signed [LANE_SUM_WIDTH+1:0] half_sum [0:1];
    wire signed [LANE_SUM_WIDTH+2:0] dot_sum;

    // The counter wraps back to idle after group 7.
    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            group_index <= '0;
            done <= 1'b0;
        end else begin
            done <= (group_index == 3'd7);
            if (mac_enable)
                group_index <= group_index + 1'b1;
        end
    end

    for (genvar lane = 0; lane < LANES; lane++) begin : gen_mac
        // This lane processes element 8 * group_index + lane from each vector.
        wire [5:0] element_index = {group_index, 3'(lane)};

        mac #(.PRECISION(PRECISION), .ACC_WIDTH(LANE_SUM_WIDTH)) lane_mac (
            .clk       (clk),
            .rst       (rst),
            .in_side   (a[element_index]),
            .in_top    (b[element_index]),
            .sum       (lane_sum[lane]),
            .out_side  (),
            .out_top   (),
            .clear_sum (1'b0),
            .enable    (mac_enable),
            .first     (first_group)
        );
    end

    for (genvar pair = 0; pair < 4; pair++) begin : gen_pair
        assign pair_sum[pair] = lane_sum[2*pair] + lane_sum[2*pair+1];
    end
    assign half_sum[0] = pair_sum[0] + pair_sum[1];
    assign half_sum[1] = pair_sum[2] + pair_sum[3];
    assign dot_sum = half_sum[0] + half_sum[1];
    assign sum = dot_sum;
endmodule
