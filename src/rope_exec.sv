`timescale 1ns / 1ps

// Load Q or K and its coefficients from main memory, rotate, then write back.
module rope_exec (
    input  logic clk, rst, start,
    input  logic [10:0] src_base, dest_base,
    input  logic [5:0] pos,
    input  logic is_key,
    output logic busy, done,

    output logic act_read_enable,
    output logic [10:0] act_read_addr,
    input  logic signed [31:0] act_read_data,
    output logic const_read_enable,
    output logic [12:0] const_read_addr,
    input  logic signed [15:0] const_read_data,
    output logic act_write_enable,
    output logic [10:0] act_write_addr,
    output logic [31:0] act_write_data
);
    localparam logic [12:0] COS_BASE = 13'd4216, SIN_BASE = 13'd4472;
    typedef enum logic [2:0] {IDLE, LOAD, START_CORE, WAIT_CORE, STORE} state_t;
    state_t state;

    logic [10:0] source, dest;
    logic [5:0] position, load_index;
    logic [6:0] length, index;
    logic read_valid, core_done;
    logic [63:0][31:0] input_vector, output_vector;
    logic [7:0][15:0] coeff_words;
    wire [5:0] last_lane = 6'(length - 7'd1);
    wire [3:0][31:0] coeff_row;

    for (genvar pair = 0; pair < 4; pair++) begin : g_coeff
        assign coeff_row[pair] = {coeff_words[pair], coeff_words[4+pair]};
    end

    assign busy = state != IDLE;
    assign act_read_enable = !rst && state == LOAD && index != length;
    assign act_read_addr = source + 11'(index);
    // Read four cosines and four sines alongside the first eight lanes.
    assign const_read_enable = act_read_enable && index < 7'd8;
    assign const_read_addr = (index[2] ? SIN_BASE : COS_BASE) + 13'({position, index[1:0]});
    assign act_write_enable = !rst && state == STORE;
    assign act_write_addr = dest + 11'(index);
    assign act_write_data = output_vector[index[5:0]];

    rope_heads #(.PRECISION(32), .N_HEADS(8), .ROUND_EVEN(1), .PIPELINED(1)) u_heads (
        .clk, .rst, .start(state == START_CORE), .last_head_index(last_lane[5:3]),
        .coeff_row, .vector_in(input_vector), .vector_out(output_vector),
        .busy(), .done(core_done)
    );

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            read_valid <= 1'b0;
            done <= 1'b0;
        end else begin
            read_valid <= act_read_enable;
            done <= act_write_enable && index[5:0] == last_lane;

            case (state)
                IDLE: if (start) begin
                    source <= src_base;
                    dest <= dest_base;
                    position <= pos;
                    length <= is_key ? 7'd32 : 7'd64;
                    index <= '0;
                    state <= LOAD;
                end
                LOAD: begin
                    if (act_read_enable) begin
                        load_index <= index[5:0];
                        index <= index + 1'b1;
                    end
                    if (read_valid) begin
                        input_vector[load_index] <= act_read_data;
                        if (load_index < 6'd8) coeff_words[load_index[2:0]] <= const_read_data;
                        if (load_index == last_lane) begin
                            index <= '0;
                            state <= START_CORE;
                        end
                    end
                end
                START_CORE: state <= WAIT_CORE;
                WAIT_CORE: if (core_done) state <= STORE;
                STORE: begin
                    index <= index + 1'b1;
                    if (index[5:0] == last_lane) state <= IDLE;
                end
            endcase
        end
    end
endmodule
