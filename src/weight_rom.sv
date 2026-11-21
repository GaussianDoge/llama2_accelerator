module weight_rom #(
    parameter int PRECISION = 8,
    parameter int ROWS = 64,
    parameter int COLS = 64,
    parameter MEM_FILE = "wq_layer0.mem"
) (
    input logic clk,
    input logic [((ROWS > 1) ? $clog2(ROWS) : 1)-1:0] row,
    input logic [((COLS > 1) ? $clog2(COLS) : 1)-1:0] col,
    output logic signed [PRECISION-1:0] dout
);
    // File order: columns within each row, then rows.
    // PRECISION must match the file word width; FP32 requires 32 bits.
    (* rom_style = "block" *)
    logic signed [PRECISION-1:0] mem [0:ROWS-1][0:COLS-1];

    initial $readmemh(MEM_FILE, mem);

    always_ff @(posedge clk)
        dout <= mem[row][col];
endmodule
