`timescale 1ns / 1ps

module softmax #(
    parameter int MAX_LEN = 64,
    localparam int LENGTH_WIDTH = $clog2(MAX_LEN + 1)
) (
    input  logic clk,
    input  logic rst,

    // Start on an aligned byte offset for a row that fits in the BRAM.
    input  logic start,
    input  logic [31:0] row_base,
    input  logic [LENGTH_WIDTH-1:0] row_len,
    output logic busy,
    output logic done,                   // Pulses after the last probability write

    // Main BRAM word addresses. Reads have one clock of latency.
    // Each score starts in read_data[15:0] as a signed value with 8 fraction bits.
    output logic read_enable,
    output logic [29:0] read_addr,
    input  logic [31:0] read_data,
    output logic write_enable,
    output logic [29:0] write_addr,
    output logic [31:0] write_data
);
    localparam int EXP_WIDTH = 21;
    localparam int SUM_WIDTH = EXP_WIDTH + $clog2(MAX_LEN);

    typedef enum logic [2:0] {IDLE, FIND_MAX, EXP_SUM, RECIPROCAL, NORMALIZE} state_t;
    state_t state;

    logic [29:0] base_word;
    // Separate indices let reads continue while earlier items finish the pipeline.
    logic [LENGTH_WIDTH-1:0] last_index, read_index, result_index;
    logic signed [15:0] row_max;
    logic [SUM_WIDTH-1:0] exp_sum;

    logic [EXP_WIDTH-1:0] exp_value, reciprocal;
    logic read_valid, exp_valid, reciprocal_done, probability_valid;
    logic [41:0] probability_product;
    logic [15:0] probability;

    assign busy = state != IDLE;
    wire signed [15:0] score = $signed(read_data[15:0]);
    wire max_valid = (state == FIND_MAX) && read_valid;
    wire store_exp = (state == EXP_SUM) && exp_valid;
    wire store_prob = (state == NORMALIZE) && probability_valid;
    wire last_result = result_index == last_index;
    wire last_exp = store_exp && last_result;
    wire last_prob = store_prob && last_result;
    wire scale_exp = (state == NORMALIZE) && read_valid;

    // Every pass starts at the same base. EXP_SUM and NORMALIZE overwrite the row.
    assign read_enable = !rst && (read_index <= last_index) &&
                         ((state == FIND_MAX) || (state == EXP_SUM) || (state == NORMALIZE));
    assign read_addr = base_word + 30'(read_index);
    assign write_enable = !rst && (store_exp || store_prob);
    assign write_addr = base_word + 30'(result_index);
    assign write_data = store_exp ? 32'(exp_value) : 32'(probability);

    // Widen the signed scores before subtracting to cover the full input range.
    wire [16:0] distance = {row_max[15], row_max} - {score[15], score};

    expo exponential (
        .clk         (clk),
        .rst         (rst),
        .in_valid    ((state == EXP_SUM) && read_valid),
        .in_distance (distance),
        .out_valid   (exp_valid),
        .out_exp     (exp_value)
    );

    softmax_reciprocal #(.SUM_WIDTH(SUM_WIDTH)) normalize (
        .clk         (clk),
        .rst         (rst),
        .start       (last_exp),
        .denominator (exp_sum),
        .done        (reciprocal_done),
        .value       (reciprocal)
    );

    always_ff @(posedge clk)
        if (scale_exp)
            probability_product <= read_data[EXP_WIDTH-1:0] * reciprocal;

    // Both factors have 20 fractional bits. Round when reducing to 15.
    assign probability = probability_product[40:25] + 16'(probability_product[24]);

    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            state <= IDLE;
            base_word <= '0;
            last_index <= '0;
            read_index <= '0;
            result_index <= '0;
            row_max <= 16'sh8000;
            exp_sum <= '0;
            read_valid <= 1'b0;
            probability_valid <= 1'b0;
            done <= 1'b0;
        end else begin
            done <= last_prob;
            read_valid <= read_enable;
            probability_valid <= scale_exp;

            if (read_enable)
                read_index <= read_index + 1'b1;
            if (max_valid || write_enable)
                result_index <= last_result ? '0 : result_index + 1'b1;

            case (state)
                IDLE: if (start && row_base[1:0] == 2'b00 &&
                          row_len != '0 && row_len <= LENGTH_WIDTH'(MAX_LEN)) begin
                    base_word <= row_base[31:2];
                    last_index <= row_len - 1'b1;
                    read_index <= '0;
                    result_index <= '0;
                    row_max <= 16'sh8000;
                    exp_sum <= '0;
                    state <= FIND_MAX;
                end

                FIND_MAX: if (max_valid) begin
                    if (score > row_max)
                        row_max <= score;
                    if (last_result) begin
                        read_index <= '0;
                        state <= EXP_SUM;
                    end
                end

                EXP_SUM: if (store_exp) begin
                    exp_sum <= exp_sum + SUM_WIDTH'(exp_value);
                    if (last_result)
                        state <= RECIPROCAL;
                end

                RECIPROCAL: if (reciprocal_done) begin
                    read_index <= '0;
                    state <= NORMALIZE;
                end

                NORMALIZE: if (last_prob)
                    state <= IDLE;

                default: state <= IDLE;
            endcase
        end
    end
endmodule
