`timescale 1ns / 1ps

// Synchronous read and independent write. Addresses index DATA_WIDTH-bit words.
// OUTPUT_REGISTER adds one cycle of read latency using the BRAM output register.
// The read output holds its value between reads.
module mem #(
    parameter int DATA_WIDTH = 32,
    parameter int DEPTH = 64,
    parameter INIT_FILE = "",
    parameter bit OUTPUT_REGISTER = 0,
    localparam int ADDR_WIDTH = (DEPTH > 1) ? $clog2(DEPTH) : 1
) (
    input  logic clk,
    input  logic read_enable,
    input  logic [ADDR_WIDTH-1:0] read_addr,
    output logic [DATA_WIDTH-1:0] read_data,
    input  logic write_enable,
    input  logic [ADDR_WIDTH-1:0] write_addr,
    input  logic [DATA_WIDTH-1:0] write_data
);
    (* ram_style = "block", rom_style = "block" *)
    logic [DATA_WIDTH-1:0] words [0:DEPTH-1];

    if (INIT_FILE != "") begin : gen_init
        initial $readmemh(INIT_FILE, words);
    end

    logic [DATA_WIDTH-1:0] read_word;

    always_ff @(posedge clk) begin
        if (read_enable)
            read_word <= words[read_addr];
        if (write_enable)
            words[write_addr] <= write_data;
    end

    if (OUTPUT_REGISTER) begin : gen_output_register
        always_ff @(posedge clk)
            read_data <= read_word;
    end else begin : gen_unregistered_output
        assign read_data = read_word;
    end
endmodule
