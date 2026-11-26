`timescale 1ns / 1ps

// stories260K uses 8 lanes per head and positions 0..511. N_KV_HEADS
// must be in [1, N_HEADS]. Lane 0 occupies the least significant bits.
// Start captures the vectors and reads one ROM row. Each following clock
// rotates one 8-lane head. Done pulses after the last key head is written.
module rope #(
    parameter int PRECISION = 8,
    parameter int N_HEADS = 8,
    parameter int N_KV_HEADS = 4,
    parameter LUT_FILE = "src/rope_lut.mem"
) (
    input logic clk, rst, start,
    input logic [8:0] pos,
    input logic [8*N_HEADS-1:0][PRECISION-1:0] q_in,
    input logic [8*N_KV_HEADS-1:0][PRECISION-1:0] k_in,
    output logic [8*N_HEADS-1:0][PRECISION-1:0] q_out,
    output logic [8*N_KV_HEADS-1:0][PRECISION-1:0] k_out,
    output logic busy, done
);
    localparam int PAIRS_PER_HEAD = 4;
    localparam int TOTAL_HEADS = N_HEADS + N_KV_HEADS;
    localparam int COEFF_ROW_BITS = 32 * PAIRS_PER_HEAD;
    localparam int SUM_BITS = PRECISION + 17;
    localparam logic signed [PRECISION-1:0] MAX_LANE = {1'b0, {(PRECISION-1){1'b1}}};
    localparam logic signed [PRECISION-1:0] MIN_LANE = {1'b1, {(PRECISION-1){1'b0}}};

    logic [COEFF_ROW_BITS-1:0] coeff_rom [0:511];
    logic [COEFF_ROW_BITS-1:0] coeff_row;
    initial $readmemh(LUT_FILE, coeff_rom);

    // All heads share the four coefficients from one synchronous ROM read.
    wire accept = !rst && start && !busy;
    always_ff @(posedge clk) begin
        if (accept) coeff_row <= coeff_rom[pos];
    end

    // Heads 0..N_HEADS-1 hold Q, followed by the K heads.
    logic [$clog2(TOTAL_HEADS)-1:0] head_idx;
    logic [TOTAL_HEADS-1:0][8*PRECISION-1:0] heads;
    assign {k_out, q_out} = heads;
    wire [7:0][PRECISION-1:0] lanes = heads[head_idx];

    // Remove the 14 coefficient fraction bits, rounding to nearest (ties
    // toward +infinity), then saturate to the original signed lane format.
    function automatic logic signed [PRECISION-1:0] to_lane(input logic signed [SUM_BITS-1:0] value);
        logic signed [SUM_BITS-1:0] rounded;
        rounded = (value + 16'sd8192) >>> 14;
        if (rounded > MAX_LANE) return MAX_LANE;
        if (rounded < MIN_LANE) return MIN_LANE;
        return rounded[PRECISION-1:0];
    endfunction

    function automatic logic [2*PRECISION-1:0] rotate_pair(
        input logic signed [PRECISION-1:0] x, y,
        input logic [31:0] coeff
    );
        logic signed [15:0] cosine, sine;
        logic signed [SUM_BITS-1:0] real_part, imag_part;
        {cosine, sine} = coeff;
        real_part = x * cosine - y * sine;
        imag_part = x * sine + y * cosine;
        return {to_lane(imag_part), to_lane(real_part)};
    endfunction

    // Four independent rotators write all eight lanes of the selected head.
    wire [8*PRECISION-1:0] rotated = {
        rotate_pair(lanes[6], lanes[7], coeff_row[127:96]),
        rotate_pair(lanes[4], lanes[5], coeff_row[95:64]),
        rotate_pair(lanes[2], lanes[3], coeff_row[63:32]),
        rotate_pair(lanes[0], lanes[1], coeff_row[31:0])
    };

    wire last_head = head_idx == TOTAL_HEADS-1;
    wire advance = busy && !last_head;

    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            busy <= 0;
            done <= 0;
            head_idx <= '0;
            heads <= '0;
        end else begin
            busy <= accept || advance;
            done <= busy && last_head;
            head_idx <= advance ? head_idx + 1'b1 : '0;

            if (accept)
                heads <= {k_in, q_in};
            else if (busy)
                heads[head_idx] <= rotated;
        end
    end
endmodule
