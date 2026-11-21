`timescale 1ns / 1ps

module linear #(
    parameter int PRECISION = 8,
    parameter int ACC_WIDTH = 32,
    parameter int IN_DIM = 64,
    parameter int OUT_DIM = 512,
    localparam int ROW_WIDTH = (OUT_DIM > 1) ? $clog2(OUT_DIM) : 1,
    localparam int COL_WIDTH = (IN_DIM > 1) ? $clog2(IN_DIM) : 1
) (
    input  logic clk,
    input  logic rst,
    input  logic start,
    // Addresses stay stable through a synchronous read and the MAC cycle.
    output logic [ROW_WIDTH-1:0] row,
    output logic [COL_WIDTH-1:0] col,
    input  logic signed [PRECISION-1:0] x,
    input  logic signed [PRECISION-1:0] weight,
    // Sample y and row when y_valid is high. done marks the last row.
    output logic signed [ACC_WIDTH-1:0] y,
    output logic y_valid,
    output logic busy,
    output logic done
);
    localparam logic [ROW_WIDTH-1:0] LAST_ROW = ROW_WIDTH'(OUT_DIM - 1);
    localparam logic [COL_WIDTH-1:0] LAST_COL = COL_WIDTH'(IN_DIM - 1);
    typedef enum logic [1:0] {IDLE, READ, ACCUMULATE, EMIT} state_t;
    state_t state;

    assign busy = state != IDLE;
    assign y_valid = state == EMIT;
    assign done = y_valid && row == LAST_ROW;

    mac #(.PRECISION(PRECISION), .ACC_WIDTH(ACC_WIDTH)) dot_product (
        .clk(clk),
        .rst(rst),
        .in_side(weight),
        .in_top(x),
        .sum(y),
        .out_side(),
        .out_top(),
        .enable(state == ACCUMULATE),
        .first(col == '0)
    );

    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            state <= IDLE;
            row <= '0;
            col <= '0;
        end else begin
            case (state)
                IDLE: if (start) begin
                    row <= '0;
                    col <= '0;
                    state <= READ;
                end
                READ: state <= ACCUMULATE;
                ACCUMULATE: begin
                    if (col == LAST_COL) begin
                        state <= EMIT;
                    end else begin
                        col <= col + 1'b1;
                        state <= READ;
                    end
                end
                EMIT: begin
                    if (row == LAST_ROW) begin
                        state <= IDLE;
                    end else begin
                        row <= row + 1'b1;
                        col <= '0;
                        state <= READ;
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
