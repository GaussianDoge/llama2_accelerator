`timescale 1ns / 1ps

module fetch #(
    parameter int PROGRAM_WORDS = 24,
    localparam int ADDR_WIDTH = PROGRAM_WORDS > 1 ? $clog2(PROGRAM_WORDS) : 1
) (
    input  logic clk, rst, enable,
    input  logic redirect,
    input  logic [7:0] redirect_pc,

    output logic inst_read_enable,
    output logic [ADDR_WIDTH-1:0] inst_addr,
    input  logic [31:0] inst,

    output logic out_valid,
    input  logic out_ready,
    output logic [ADDR_WIDTH-1:0] out_pc,
    output logic [31:0] out_inst
);
    localparam int COUNT_WIDTH = $clog2(PROGRAM_WORDS + 1);
    logic [COUNT_WIDTH-1:0] next_pc;  // includes one past the final word
    logic [ADDR_WIDTH-1:0] rom_pc;
    logic rom_valid, rom_ready;

    // The synchronous ROM holds its output when reads are disabled.
    assign inst_addr = next_pc[ADDR_WIDTH-1:0];
    assign inst_read_enable = enable && rom_ready && next_pc != COUNT_WIDTH'(PROGRAM_WORDS);

    always_ff @(posedge clk) begin
        if (rst || redirect) begin
            next_pc <= rst ? '0 : COUNT_WIDTH'(redirect_pc);
            rom_valid <= 1'b0;
        end else if (rom_ready) begin
            rom_valid <= inst_read_enable;
            if (inst_read_enable) begin
                rom_pc <= inst_addr;
                next_pc <= next_pc + 1'b1;
            end
        end
    end

    skid_buffer #(.WIDTH(ADDR_WIDTH + 32)) buffer (
        .clk, .rst, .flush(redirect),
        .in_valid(rom_valid), .in_ready(rom_ready), .in_data({rom_pc, inst}),
        .out_valid, .out_ready, .out_data({out_pc, out_inst})
    );
endmodule
