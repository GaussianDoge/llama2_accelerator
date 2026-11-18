`timescale 1ns / 1ps

module tb_weight_rom;
    reg clk = 0;
    reg [11:0] addr = 0;
    wire [31:0] dout;

    weight_rom dut (
        .clk(clk),
        .addr(addr),
        .dout(dout)
    );

    always #5 clk = ~clk;

    integer i;
    initial begin
        for (i = 0; i < 8; i = i + 1) begin
            @(negedge clk);
            addr = i;
            @(posedge clk);
            #1;
            $display("addr=%0d weight=%08h", addr, dout);
        end
        $finish;
    end
endmodule