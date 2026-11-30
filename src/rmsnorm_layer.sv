`timescale 1ns / 1ps

// Hold the input vectors and sum of squares plus epsilon through done.
module rmsnorm_layer (
    input  logic clk, rst, start,
    input  logic [68:0] ss,
    input  logic [63:0][15:0] weights,
    input  logic [63:0][31:0] xb,
    output logic [63:0][31:0] out,
    output logic done
);
    localparam int SCALE_FRAC = 47;
    localparam int SCALE_BITS = 44;
    localparam int WORK_BITS = 92;
    localparam int PRODUCT_BITS = 48 + SCALE_BITS + 1;
    typedef enum logic [1:0] {IDLE, SCALE, COMPUTE} state_t;
    state_t state;

    // A Q16.16 result is 128 * xb[i] * weights[i] / sqrt(ss) in raw units.
    // Compute floor(sqrt(2^108 / ss)) once. The factor has 47 fraction bits.
    logic [SCALE_BITS-1:0] factor;
    logic [5:0] bits_left;
    logic [WORK_BITS-1:0] remainder, trial;
    logic [70:0] three_ss;
    wire [WORK_BITS-1:0] next_pair = remainder << 2;
    wire [WORK_BITS:0] difference = {1'b0, next_pair} - {1'b0, trial};
    wire take_bit = !difference[WORK_BITS];
    // trial is (4*r+1)*ss for the partial root r.
    wire [WORK_BITS-1:0] trial_zero = (trial << 1) - WORK_BITS'(ss);
    wire [WORK_BITS-1:0] trial_one  = (trial << 1) + WORK_BITS'(three_ss);

    logic [3:0] count;
    logic [2:0] product_group, scaled_group;
    logic product_valid, scaled_valid;
    logic signed [47:0] product [8];
    logic signed [PRODUCT_BITS-1:0] scaled [8];
    wire issue_group = state == COMPUTE && !count[3];

    function automatic logic [31:0] round_result(input logic signed [PRODUCT_BITS-1:0] value);
        logic signed [31:0] whole;
        logic round_up;
        whole = 32'(value >>> SCALE_FRAC);
        round_up = value[SCALE_FRAC-1] && ((|value[SCALE_FRAC-2:0]) || whole[0]);
        return whole + 32'(round_up);
    endfunction

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            done <= 1'b0;
            product_valid <= 1'b0;
            scaled_valid <= 1'b0;
        end else begin
            done <= scaled_valid && (&scaled_group);
            product_valid <= issue_group;
            scaled_valid <= product_valid;

            if (issue_group) begin
                for (int i = 0; i < 8; i++)
                    product[i] <= $signed(xb[8*count+i]) * $signed(weights[8*count+i]);
                product_group <= count[2:0];
                count <= count + 1'b1;
            end
            if (product_valid) begin
                for (int i = 0; i < 8; i++)
                    scaled[i] <= product[i] * $signed({1'b0, factor});
                scaled_group <= product_group;
            end
            if (scaled_valid)
                for (int i = 0; i < 8; i++)
                    out[8*scaled_group+i] <= round_result(scaled[i]);

            case (state)
                IDLE: if (start) begin
                    // Start at 2^20 and append 44 zero pairs.
                    remainder <= WORK_BITS'(32'd1 << 20);
                    trial <= WORK_BITS'(ss);
                    three_ss <= (71'(ss) << 1) + 71'(ss);
                    factor <= '0;
                    bits_left <= 6'(SCALE_BITS);
                    count <= '0;
                    state <= SCALE;
                end
                SCALE: begin
                    remainder <= take_bit ? difference[WORK_BITS-1:0] : next_pair;
                    trial <= take_bit ? trial_one : trial_zero;
                    factor <= {factor[SCALE_BITS-2:0], take_bit};
                    bits_left <= bits_left - 1'b1;
                    if (bits_left == 1) state <= COMPUTE;
                end
                COMPUTE: if (scaled_valid && (&scaled_group)) state <= IDLE;
            endcase
        end
    end
endmodule
