`timescale 1ns / 1ps
module tb_weight_rom;
    // Existing file stores FP32 bits, not quantized INT8.
    localparam int PRECISION = 32;
    logic clk = 0;
    logic [5:0] row = 0, col = 0;
    logic signed [PRECISION-1:0] dout;
    logic [PRECISION-1:0] expected [0:4095];

    weight_rom #(.PRECISION(PRECISION)) dut (
        .clk(clk), .row(row), .col(col), .dout(dout)
    );
    always #5 clk = ~clk;

    initial begin
        $readmemh("wq_layer0.mem", expected);
        for (int i = 0; i < 4096; i++) begin
            @(negedge clk);
            row = i / 64;
            col = i % 64;
            @(posedge clk);
            #1;
            if ($isunknown(expected[i]) || dout !== expected[i])
                $fatal(1, "Mismatch at row=%0d col=%0d", row, col);
        end
        $display("PASS: all 4096 matrix entries match the row-major file");
        $finish;
    end
endmodule
