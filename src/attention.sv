`timescale 1ns / 1ps
`include "stories260k_config.svh"

// ATTN_SCORE for eight query heads and four KV heads, eight lanes per head.
module attention (
    input  logic clk, rst, start,
    input  logic [`LLAMA_ACT_AW-1:0] query_base, score_base,
    input  logic [2:0] layer,
    input  logic [`LLAMA_POS_WIDTH-1:0] pos,
    output logic busy, done,

    output logic act_read_enable,
    output logic [`LLAMA_ACT_AW-1:0] act_read_addr,
    input  logic [31:0] act_read_data,
    output logic act_write_enable,
    output logic [`LLAMA_ACT_AW-1:0] act_write_addr,
    output logic [31:0] act_write_data,

    output logic k_read_enable,
    output logic [`LLAMA_KV_AW-1:0] k_read_addr,
    input  logic [7:0] k_read_data,
    output logic k_shift_read_enable,
    output logic [`LLAMA_KV_SHIFT_AW-1:0] k_shift_read_addr,
    input  logic [7:0] k_shift_read_data
);
    `include "activation_quantize.svh"

    typedef enum logic [2:0] {IDLE, SCAN_Q, CHOOSE_SHIFT, PACK_Q, DOT_K, SCALE} state_t;
    state_t state;

    logic [`LLAMA_ACT_AW-1:0] q_base, att_base;
    logic [2:0] cache_layer;
    logic [`LLAMA_POS_WIDTH-1:0] last_pos, time_index;
    logic [1:0] kv_head;
    wire last_time = time_index == last_pos;
    wire last_pair = last_time && (&kv_head);

    logic [6:0] q_index;
    logic [5:0] q_read_lane, q_word_lane;
    logic q_read_valid, q_word_valid;
    logic [31:0] q_word;
    logic [32:0] peak;
    logic [4:0] q_shift;
    logic [7:0] q_codes [0:63];
    wire [32:0] magnitude = activation_magnitude(q_word);

    logic [3:0] k_index;
    logic [2:0] k_read_lane, mac_lane;
    logic k_read_valid, mac_valid;
    logic [7:0] key_byte;
    logic [7:0] query_byte [2];
    wire signed [18:0] dot [2];

    logic [1:0] scale_index;
    wire issue_scale = state == SCALE && !scale_index[1];
    wire signed [18:0] selected_dot = dot[scale_index[0]];
    logic signed [6:0] bits_to_drop;
    logic signed [33:0] product;
    logic signed [44:0] whole;
    logic round_up;
    logic [15:0] score;
    logic product_valid, shifted_valid, score_valid;
    logic product_side, shifted_side, score_side;

    // The signed score has eight fraction bits. The two activations have
    // sixteen each and 11585 approximates 2^15 / sqrt(8).
    wire [5:0] right_shift = bits_to_drop[5:0];
    wire [5:0] left_shift = 6'(-bits_to_drop);
    wire signed [44:0] wide_product = 45'(product);
    wire signed [44:0] next_whole = bits_to_drop[6]
                                   ? (wide_product <<< left_shift)
                                   : (wide_product >>> right_shift);
    wire [44:0] discarded = wide_product << (6'd45 - right_shift);
    wire next_round_up = !bits_to_drop[6] && discarded[44] &&
                         ((|discarded[43:0]) || next_whole[0]);

    function automatic logic [15:0] round_score(input logic signed [44:0] value,
                                                input logic increment);
        if (value >= 45'sd32767) return 16'h7fff;
        if (value < -45'sd32768) return 16'h8000;
        return value[15:0] + 16'(increment);
    endfunction

    assign busy = state != IDLE;
    assign act_read_enable = !rst && (state == SCAN_Q || state == PACK_Q) && !q_index[6];
    assign act_read_addr = q_base + `LLAMA_ACT_AW'(q_index[5:0]);
    assign k_read_enable = !rst && state == DOT_K && !k_index[3];
    assign k_read_addr = {cache_layer, time_index, kv_head, k_index[2:0]};
    assign k_shift_read_enable = k_read_enable && k_index[2:0] == '0;
    assign k_shift_read_addr = {cache_layer, time_index};
    assign act_write_enable = !rst && score_valid;
    assign act_write_addr = att_base + `LLAMA_ACT_AW'({kv_head, score_side, time_index});
    assign act_write_data = {16'd0, score};

    for (genvar side = 0; side < 2; side++) begin : g_query_head
        always_ff @(posedge clk)
            query_byte[side] <= q_codes[{kv_head, 1'(side), k_read_lane}];

        mac #(.PRECISION(8), .ACC_WIDTH(19)) u_dot (
            .clk, .rst, .enable(mac_valid), .first(mac_lane == '0), .clear_sum(1'b0),
            .in_side(query_byte[side]), .in_top(key_byte), .sum(dot[side]),
            .out_side(), .out_top()
        );
    end

    always_ff @(posedge clk) begin
        q_word <= act_read_data;
        q_word_lane <= q_read_lane;
        if (state == PACK_Q && q_word_valid)
            q_codes[q_word_lane] <= quantize_act(q_word, q_shift);
        key_byte <= k_read_data;
        mac_lane <= k_read_lane;

        product_side <= scale_index[0];
        shifted_side <= product_side;
        score_side <= shifted_side;
        if (issue_scale) product <= selected_dot * 15'sd11585;
        if (product_valid) begin
            whole <= next_whole;
            round_up <= next_round_up;
        end
        if (shifted_valid) score <= round_score(whole, round_up);
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            {q_read_valid, q_word_valid, k_read_valid, mac_valid,
             product_valid, shifted_valid, score_valid, done} <= '0;
        end else begin
            q_read_valid <= act_read_enable;
            q_word_valid <= q_read_valid;
            k_read_valid <= k_read_enable;
            mac_valid <= k_read_valid;
            product_valid <= issue_scale;
            shifted_valid <= product_valid;
            score_valid <= shifted_valid;
            done <= act_write_enable && score_side && last_pair;
            if (act_read_enable) begin
                q_read_lane <= q_index[5:0];
                q_index <= q_index + 1'b1;
            end
            if (k_read_enable) begin
                k_read_lane <= k_index[2:0];
                k_index <= k_index + 1'b1;
            end
            if (issue_scale) scale_index <= scale_index + 1'b1;

            case (state)
                IDLE: if (start) begin
                    q_base <= query_base;
                    att_base <= score_base;
                    cache_layer <= layer;
                    last_pos <= pos;
                    time_index <= '0;
                    kv_head <= '0;
                    q_index <= '0;
                    peak <= '0;
                    state <= SCAN_Q;
                end
                SCAN_Q: if (q_word_valid) begin
                    if (magnitude > peak) peak <= magnitude;
                    if (&q_word_lane) state <= CHOOSE_SHIFT;
                end
                CHOOSE_SHIFT: begin
                    q_shift <= calc_act_shift(peak);
                    q_index <= '0;
                    state <= PACK_Q;
                end
                PACK_Q: if (q_word_valid && (&q_word_lane)) begin
                    k_index <= '0;
                    state <= DOT_K;
                end
                DOT_K: if (mac_valid && (&mac_lane)) begin
                    bits_to_drop <= 7'sd39 - $signed({2'b00, q_shift})
                                            - $signed({2'b00, k_shift_read_data[4:0]});
                    scale_index <= '0;
                    state <= SCALE;
                end
                SCALE: if (score_valid && score_side) begin
                    k_index <= '0;
                    time_index <= last_time ? '0 : time_index + 1'b1;
                    kv_head <= kv_head + 2'(last_time);
                    state <= last_pair ? IDLE : DOT_K;
                end
            endcase
        end
    end
endmodule
