`timescale 1ns / 1ps
`include "stories260k_config.svh"

// Scan then pack each 32-word vector. K and V use separate shifts.
module kv_store_exec (
    input  logic clk, rst, start,
    input  logic [`LLAMA_ACT_AW-1:0] key_base, value_base,
    input  logic [2:0] layer,
    input  logic [`LLAMA_POS_WIDTH-1:0] pos,
    output logic busy, done,

    output logic act_read_enable,
    output logic [`LLAMA_ACT_AW-1:0] act_read_addr,
    input  logic [31:0] act_read_data,

    output logic k_write_enable, v_write_enable,
    output logic [`LLAMA_KV_AW-1:0] cache_write_addr,
    output logic [7:0] cache_write_data,
    output logic k_shift_write_enable, v_shift_write_enable,
    output logic [`LLAMA_KV_SHIFT_AW-1:0] shift_write_addr,
    output logic [7:0] shift_write_data
);
    `include "activation_quantize.svh"

    typedef enum logic [1:0] {IDLE, SCAN, CHOOSE_SHIFT, PACK} state_t;
    state_t state;

    logic [`LLAMA_ACT_AW-1:0] k_base, v_base;
    logic [`LLAMA_KV_SHIFT_AW-1:0] slot;
    logic storing_value;
    logic [5:0] read_index;
    logic [4:0] read_lane, word_lane, packed_lane, shift;
    logic read_valid, word_valid, packed_valid;
    logic [31:0] word_data;
    logic [32:0] peak;
    wire [32:0] magnitude = activation_magnitude(word_data);
    wire last_packed_lane = &packed_lane;
    wire store_code = !rst && packed_valid;

    assign busy = state != IDLE;
    assign act_read_enable = !rst && (state == SCAN || state == PACK) && !read_index[5];
    assign act_read_addr = (storing_value ? v_base : k_base) + `LLAMA_ACT_AW'(read_index[4:0]);

    // Each slot holds four consecutive eight-lane KV heads.
    assign cache_write_addr = {slot, packed_lane};
    assign k_write_enable = store_code && !storing_value;
    assign v_write_enable = store_code && storing_value;
    assign shift_write_addr = slot;
    assign shift_write_data = {3'b0, shift};
    assign k_shift_write_enable = k_write_enable && last_packed_lane;
    assign v_shift_write_enable = v_write_enable && last_packed_lane;

    // Register both sides of the quantizer so each BRAM has its own path.
    always_ff @(posedge clk) begin
        word_data <= act_read_data;
        word_lane <= read_lane;
        packed_lane <= word_lane;
        cache_write_data <= quantize_act(word_data, shift);
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            read_valid <= 1'b0;
            word_valid <= 1'b0;
            packed_valid <= 1'b0;
            done <= 1'b0;
        end else begin
            read_valid <= act_read_enable;
            word_valid <= read_valid;
            packed_valid <= state == PACK && word_valid;
            done <= v_shift_write_enable;
            if (act_read_enable) begin
                read_lane <= read_index[4:0];
                read_index <= read_index + 1'b1;
            end
            case (state)
                IDLE: if (start) begin
                    k_base <= key_base;
                    v_base <= value_base;
                    slot <= {layer, pos};
                    storing_value <= 1'b0;
                    read_index <= '0;
                    peak <= '0;
                    state <= SCAN;
                end
                SCAN: if (word_valid) begin
                    if (magnitude > peak) peak <= magnitude;
                    if (&word_lane) state <= CHOOSE_SHIFT;
                end
                CHOOSE_SHIFT: begin
                    shift <= calc_act_shift(peak);
                    read_index <= '0;
                    state <= PACK;
                end
                PACK: if (store_code && last_packed_lane) begin
                    state <= storing_value ? IDLE : SCAN;
                    storing_value <= 1'b1;
                    read_index <= '0;
                    peak <= '0;
                end
            endcase
        end
    end
endmodule
