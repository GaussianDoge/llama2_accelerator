`timescale 1ns / 1ps

module tb_linear;
    localparam int PRECISION = 8;
    localparam int ACC_WIDTH = 32;
    localparam int IN_DIM = 4;
    localparam int OUT_DIM = 3;

    logic clk = 1'b0;
    logic rst = 1'b1;
    logic start = 1'b0;
    logic [$clog2(OUT_DIM)-1:0] row;
    logic [$clog2(IN_DIM)-1:0] col;
    logic signed [PRECISION-1:0] x, weight;
    logic signed [PRECISION-1:0] x_mem [0:IN_DIM-1];
    logic signed [PRECISION-1:0] w_mem [0:OUT_DIM-1][0:IN_DIM-1];
    logic signed [ACC_WIDTH-1:0] y;
    logic y_valid;
    logic busy;
    logic done;

    linear #(
        .PRECISION(PRECISION),
        .ACC_WIDTH(ACC_WIDTH),
        .IN_DIM(IN_DIM),
        .OUT_DIM(OUT_DIM)
    ) dut (.*);

    always #5 clk = ~clk;

    always_ff @(posedge clk) begin
        x <= x_mem[col];
        weight <= w_mem[row][col];
    end

    task automatic run_linear(input int y0, y1, y2);
        @(negedge clk);
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;

        check_row(0, y0);
        check_row(1, y1);
        check_row(2, y2);
        @(negedge clk);
        if (busy || y_valid || done)
            $fatal(1, "Linear did not return to idle");
    endtask

    task automatic check_row(input int expected_row, expected_y);
        do @(posedge clk); while (!y_valid);
        if (row !== expected_row || y !== expected_y || done !== (expected_row == OUT_DIM - 1))
            $fatal(1, "Expected row %0d = %0d, got row %0d = %0d (done=%b)",
                   expected_row, expected_y, row, y, done);
    endtask

    initial begin
        x_mem[0] = 1; x_mem[1] = -2; x_mem[2] = 3; x_mem[3] = 4;
        w_mem[0][0] =  1; w_mem[0][1] =  2;
        w_mem[0][2] =  3; w_mem[0][3] =  4;
        w_mem[1][0] =  1; w_mem[1][1] =  0;
        w_mem[1][2] = -1; w_mem[1][3] = -2;
        w_mem[2][0] =  4; w_mem[2][1] = -3;
        w_mem[2][2] =  2; w_mem[2][3] = -1;

        repeat (2) @(negedge clk);
        rst = 1'b0;
        run_linear(22, -10, 12);
        for (int i = 0; i < IN_DIM; i++)
            x_mem[i] = -x_mem[i];
        run_linear(-22, 10, -12);
        $display("PASS: signed dot products and restart");
        $finish;
    end

    initial begin
        #1000;
        $fatal(1, "Linear simulation timed out");
    end
endmodule
