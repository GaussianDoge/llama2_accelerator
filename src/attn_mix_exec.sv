`timescale 1ns / 1ps
`include "stories260k_config.svh"

// ATTN_MIX. Accumulate both query heads that share each cached V head.
module attn_mix_exec (
    input  logic clk, rst, start,
    input  logic [`LLAMA_ACT_AW-1:0] prob_base, ctx_base,
    input  logic [2:0] layer,
    input  logic [`LLAMA_POS_WIDTH-1:0] pos,
    output logic busy, done,

    output logic act_read_enable,
    output logic [`LLAMA_ACT_AW-1:0] act_read_addr,
    input  logic [31:0] act_read_data,
    output logic act_write_enable,
    output logic [`LLAMA_ACT_AW-1:0] act_write_addr,
    output logic [31:0] act_write_data,

    output logic v_read_enable,
    output logic [`LLAMA_KV_AW-1:0] v_read_addr,
    input  logic [7:0] v_read_data,
    output logic v_shift_read_enable,
    output logic [`LLAMA_KV_SHIFT_AW-1:0] v_shift_read_addr,
    input  logic [7:0] v_shift_read_data
);
    // 25 product bits, up to 25 shift bits, and room to sum a full row.
    localparam int ACC_WIDTH = 25 + 25 + `LLAMA_POS_WIDTH;
    typedef enum logic [1:0] {IDLE, READ_PROBS, READ_VALUES, STORE} state_t;
    state_t state;

    logic [`LLAMA_ACT_AW-1:0] att_word_base, ctx_word_base;
    logic [2:0] cache_layer;
    logic [`LLAMA_POS_WIDTH-1:0] time_index, last_pos;
    logic [1:0] kv_head;
    wire last_time = time_index == last_pos;
    wire first_time = time_index == '0;

    logic [1:0] prob_index;
    logic prob_valid, prob_side;
    logic [15:0] probability [2];
    logic [4:0] value_shift;

    logic [3:0] v_index;
    logic [2:0] v_read_lane, operand_lane, product_lane, term_lane;
    logic v_valid, operand_valid, product_valid, term_valid;
    logic signed [7:0] value_byte;
    logic signed [ACC_WIDTH-1:0] sums [2][8];

    logic [4:0] store_index;
    wire issue_store = state == STORE && !store_index[4];
    logic signed [ACC_WIDTH-1:0] selected_sum;
    logic [3:0] selected_lane, write_lane;
    logic store_valid, write_valid;

    // Convert the wide sum back to Q16.16 by dropping the probability's
    // fifteen fractional bits with ties-to-even rounding.
    function automatic logic [31:0] round_context(input logic signed [ACC_WIDTH-1:0] value);
        logic signed [ACC_WIDTH-1:0] whole;
        logic round_up;
        whole = value >>> 15;
        round_up = value[14] && ((|value[13:0]) || whole[0]);
        if (whole >= ACC_WIDTH'(32'sh7fff_ffff)) return 32'h7fff_ffff;
        if (whole < ACC_WIDTH'(32'sh8000_0000)) return 32'h8000_0000;
        return whole[31:0] + 32'(round_up);
    endfunction

    assign busy = state != IDLE;
    assign act_read_enable = !rst && state == READ_PROBS && !prob_index[1];
    assign act_read_addr = att_word_base + `LLAMA_ACT_AW'({kv_head, prob_index[0], time_index});
    assign v_shift_read_enable = act_read_enable && !prob_index[0];
    assign v_shift_read_addr = {cache_layer, time_index};

    assign v_read_enable = !rst && state == READ_VALUES && !v_index[3];
    assign v_read_addr = {cache_layer, time_index, kv_head, v_index[2:0]};
    assign act_write_enable = !rst && write_valid;
    assign act_write_addr = ctx_word_base + `LLAMA_ACT_AW'({kv_head, write_lane});

    for (genvar side = 0; side < 2; side++) begin : g_query_head
        logic signed [24:0] product;
        logic signed [ACC_WIDTH-1:0] previous_sum, base_sum, term;

        always_ff @(posedge clk) begin
            if (operand_valid) begin
                product <= $signed({1'b0, probability[side]}) * value_byte;
                previous_sum <= first_time ? '0 : sums[side][operand_lane];
            end
            if (product_valid) begin
                term <= ACC_WIDTH'(product) <<< value_shift;
                base_sum <= previous_sum;
            end
            if (term_valid)
                sums[side][term_lane] <= base_sum + term;
        end
    end

    always_ff @(posedge clk) begin
        if (prob_valid) begin
            probability[prob_side] <= act_read_data[15:0];
            if (!prob_side) value_shift <= v_shift_read_data[4:0];
        end
        value_byte <= $signed(v_read_data);
        operand_lane <= v_read_lane;
        product_lane <= operand_lane;
        term_lane <= product_lane;

        if (issue_store) begin
            selected_sum <= sums[store_index[3]][store_index[2:0]];
            selected_lane <= store_index[3:0];
        end
        if (store_valid) begin
            act_write_data <= round_context(selected_sum);
            write_lane <= selected_lane;
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            {prob_valid, v_valid, operand_valid, product_valid, term_valid,
             store_valid, write_valid, done} <= '0;
        end else begin
            prob_valid <= act_read_enable;
            v_valid <= v_read_enable;
            operand_valid <= v_valid;
            product_valid <= operand_valid;
            term_valid <= product_valid;
            store_valid <= issue_store;
            write_valid <= store_valid;
            done <= act_write_enable && (&write_lane) && (&kv_head);
            if (act_read_enable) begin
                prob_side <= prob_index[0];
                prob_index <= prob_index + 1'b1;
            end
            if (v_read_enable) begin
                v_read_lane <= v_index[2:0];
                v_index <= v_index + 1'b1;
            end
            if (issue_store) store_index <= store_index + 1'b1;

            case (state)
                IDLE: if (start) begin
                    att_word_base <= prob_base;
                    ctx_word_base <= ctx_base;
                    cache_layer <= layer;
                    last_pos <= pos;
                    time_index <= '0;
                    kv_head <= '0;
                    prob_index <= '0;
                    state <= READ_PROBS;
                end
                READ_PROBS: if (prob_valid && prob_side) begin
                    v_index <= '0;
                    state <= READ_VALUES;
                end
                READ_VALUES: if (term_valid && (&term_lane)) begin
                    time_index <= time_index + 1'b1;
                    prob_index <= '0;
                    store_index <= '0;
                    state <= last_time ? STORE : READ_PROBS;
                end
                STORE: if (write_valid && (&write_lane)) begin
                    time_index <= '0;
                    kv_head <= kv_head + 1'b1;
                    state <= (&kv_head) ? IDLE : READ_PROBS;
                end
            endcase
        end
    end
endmodule
