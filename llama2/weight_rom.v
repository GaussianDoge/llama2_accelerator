module weight_rom (
    input  wire        clk,
    input  wire [11:0] addr,
    output reg  [31:0] dout
);
    (* rom_style = "block" *)
    reg [31:0] mem [0:4095];

    initial begin
        $readmemh("wq_layer0.mem", mem);
    end

    always @(posedge clk)
        dout <= mem[addr];
endmodule