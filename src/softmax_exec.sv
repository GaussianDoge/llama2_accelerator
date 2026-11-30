`timescale 1ns / 1ps

// Run one in-place softmax for each of the eight 64-word attention rows.
module softmax_exec (
    input  logic clk, rst, start,
    input  logic [10:0] dest_base,
    input  logic [5:0] pos,
    output logic busy, done,

    output logic act_read_enable,
    output logic [10:0] act_read_addr,
    input  logic [31:0] act_read_data,
    output logic act_write_enable,
    output logic [10:0] act_write_addr,
    output logic [31:0] act_write_data
);
    logic [2:0] head;
    logic [10:0] row_word;
    logic [6:0] row_len;
    logic row_start, row_done;
    logic [29:0] read_word, write_word;
    wire last_head = &head;

    assign act_read_addr = read_word[10:0];
    assign act_write_addr = write_word[10:0];

    softmax #(.MAX_LEN(64)) u_row (
        .clk, .rst, .start(row_start),
        .row_base(32'(row_word) << 2), .row_len,
        .busy(), .done(row_done),
        .read_enable(act_read_enable), .read_addr(read_word), .read_data(act_read_data),
        .write_enable(act_write_enable), .write_addr(write_word), .write_data(act_write_data)
    );

    always_ff @(posedge clk) begin
        if (rst) begin
            busy <= 1'b0;
            done <= 1'b0;
            row_start <= 1'b0;
        end else begin
            done <= row_done && last_head;
            row_start <= 1'b0;
            if (start && !busy) begin
                head <= '0;
                row_word <= dest_base;
                row_len <= {1'b0, pos} + 7'd1;
                row_start <= 1'b1;
                busy <= 1'b1;
            end else if (row_done) begin
                head <= head + 1'b1;
                row_word <= row_word + 11'd64;
                row_start <= !last_head;
                busy <= !last_head;
            end
        end
    end
endmodule
