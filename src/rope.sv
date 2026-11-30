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
    localparam int TOTAL_HEADS = N_HEADS + N_KV_HEADS;
    localparam int HEAD_AW = $clog2(TOTAL_HEADS);

    logic [127:0] coeff_rom [0:511];
    logic [127:0] coeff_row;
    initial $readmemh(LUT_FILE, coeff_rom);

    // All heads share the four coefficients from one synchronous ROM read.
    always_ff @(posedge clk) begin
        if (!rst && start && !busy) coeff_row <= coeff_rom[pos];
    end

    rope_heads #(.PRECISION(PRECISION), .N_HEADS(TOTAL_HEADS)) u_heads (
        .clk, .rst, .start, .last_head_index(HEAD_AW'(TOTAL_HEADS-1)),
        .coeff_row, .vector_in({k_in, q_in}), .vector_out({k_out, q_out}),
        .busy, .done
    );
endmodule

// Rotate one head per clock. Hold coeff_row and last_head_index through done.
module rope_heads #(
    parameter int PRECISION = 8,
    parameter int N_HEADS = 8,
    parameter bit ROUND_EVEN = 0,
    parameter bit PIPELINED = 0
) (
    input  logic clk, rst, start,
    input  logic [$clog2(N_HEADS)-1:0] last_head_index,
    input  logic [127:0] coeff_row,
    input  logic [N_HEADS-1:0][8*PRECISION-1:0] vector_in,
    output logic [N_HEADS-1:0][8*PRECISION-1:0] vector_out,
    output logic busy, done
);
    localparam int HEAD_AW = $clog2(N_HEADS);
    localparam int PRODUCT_BITS = PRECISION + 16;
    localparam int SUM_BITS = PRODUCT_BITS + 1;
    localparam logic signed [PRECISION-1:0] MAX_LANE = {1'b0, {(PRECISION-1){1'b1}}};
    localparam logic signed [PRECISION-1:0] MIN_LANE = {1'b1, {(PRECISION-1){1'b0}}};

    logic [HEAD_AW:0] next_head;
    wire [HEAD_AW-1:0] head_idx = next_head[HEAD_AW-1:0];
    wire accept = !rst && start && !busy;
    wire issue = busy && next_head <= {1'b0, last_head_index};
    wire [7:0][PRECISION-1:0] lanes = vector_out[head_idx];
    wire [7:0][PRECISION-1:0] multiply_lanes, rotated;
    wire [HEAD_AW-1:0] result_head;
    wire result_valid;
    wire last_result = result_valid && result_head == last_head_index;

    if (PIPELINED) begin : g_pipeline
        logic [7:0][PRECISION-1:0] selected_lanes;
        logic [HEAD_AW-1:0] selected_head, product_head;
        logic [1:0] valid_pipe;
        always_ff @(posedge clk) begin
            selected_lanes <= lanes;
            selected_head <= head_idx;
            product_head <= selected_head;
        end
        always_ff @(posedge clk or posedge rst) begin
            if (rst) valid_pipe <= '0;
            else valid_pipe <= {valid_pipe[0], issue};
        end
        assign multiply_lanes = selected_lanes;
        assign result_head = product_head;
        assign result_valid = valid_pipe[1];
    end else begin : g_direct
        assign multiply_lanes = lanes;
        assign result_head = head_idx;
        assign result_valid = issue;
    end

    // Standalone RoPE rounds ties toward +infinity. The ISA uses ties to even.
    function automatic logic signed [PRECISION-1:0] to_lane(input logic signed [SUM_BITS-1:0] value);
        logic signed [SUM_BITS-1:0] rounded;
        rounded = (value + 16'sd8192) >>> 14;
        if (ROUND_EVEN && value[13:0] == 14'h2000) rounded[0] = 1'b0;
        if (rounded > MAX_LANE) return MAX_LANE;
        if (rounded < MIN_LANE) return MIN_LANE;
        return rounded[PRECISION-1:0];
    endfunction

    // Four independent rotators write all eight lanes of the selected head.
    for (genvar pair = 0; pair < 4; pair++) begin : g_pair
        wire signed [PRECISION-1:0] x = multiply_lanes[2*pair];
        wire signed [PRECISION-1:0] y = multiply_lanes[2*pair+1];
        wire signed [15:0] cosine = coeff_row[32*pair+16 +: 16];
        wire signed [15:0] sine = coeff_row[32*pair +: 16];
        wire signed [PRODUCT_BITS-1:0] xc = x * cosine, ys = y * sine;
        wire signed [PRODUCT_BITS-1:0] xs = x * sine, yc = y * cosine;
        logic signed [PRODUCT_BITS-1:0] x_cos, y_sin, x_sin, y_cos;

        if (PIPELINED) begin : g_products
            always_ff @(posedge clk)
                {x_cos, y_sin, x_sin, y_cos} <= {xc, ys, xs, yc};
        end else begin : g_products_direct
            assign {x_cos, y_sin, x_sin, y_cos} = {xc, ys, xs, yc};
        end

        wire signed [SUM_BITS-1:0] real_part = x_cos - y_sin;
        wire signed [SUM_BITS-1:0] imag_part = x_sin + y_cos;
        assign rotated[2*pair] = to_lane(real_part);
        assign rotated[2*pair+1] = to_lane(imag_part);
    end

    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            busy <= 0;
            done <= 0;
            next_head <= '0;
            vector_out <= '0;
        end else begin
            busy <= accept || (busy && !last_result);
            done <= last_result;

            if (accept) begin
                next_head <= '0;
                vector_out <= vector_in;
            end else begin
                if (issue) next_head <= next_head + 1'b1;
                if (result_valid) vector_out[result_head] <= rotated;
            end
        end
    end
endmodule
