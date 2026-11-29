`timescale 1ns / 1ps

// Fall through when the consumer is ready. Save one accepted item on a stall.
module skid_buffer #(parameter int WIDTH = 32) (
    input  logic clk, rst, flush,
    input  logic in_valid,
    output logic in_ready,
    input  logic [WIDTH-1:0] in_data,
    output logic out_valid,
    input  logic out_ready,
    output logic [WIDTH-1:0] out_data
);
    logic full;
    logic [WIDTH-1:0] saved;

    assign in_ready = !full;
    assign out_valid = full || in_valid;
    assign out_data = full ? saved : in_data;

    always_ff @(posedge clk) begin
        if (rst || flush || out_ready) begin
            full <= 1'b0;
        end else if (in_valid && in_ready) begin
            full <= 1'b1;
            saved <= in_data;
        end
    end
endmodule
