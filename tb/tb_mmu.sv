`timescale 1ns / 1ps
module tb_mmu;
    localparam int LANES = 8;
    localparam int PRECISION = 8;
    localparam int ACC_WIDTH = 32;
    localparam int K = 8;
    localparam int DRAIN_CYCLES = 2 * (LANES - 1);

    logic clk = 1'b0;
    logic rst = 1'b1;
    logic valid = 1'b0;
    logic ready, done;
    logic [LANES-1:0][K-1:0][PRECISION-1:0] X = '0;
    logic [K-1:0][LANES-1:0][PRECISION-1:0] Y = '0;
    logic [LANES-1:0][LANES-1:0][ACC_WIDTH-1:0] result;
    logic signed [ACC_WIDTH-1:0] expected [0:LANES-1][0:LANES-1];

    mmu #(.PRECISION(PRECISION), .ACC_WIDTH(ACC_WIDTH), .K(K)) dut (.*);
    always #5 clk = ~clk;

    task automatic load_operands(input bit identity_y);
        for (int r = 0; r < LANES; r++)
            for (int k = 0; k < K; k++)
                X[r][k] = PRECISION'((11*r + 7*k) % 31 - 15);

        for (int k = 0; k < K; k++)
            for (int c = 0; c < LANES; c++)
                Y[k][c] = identity_y ? PRECISION'(k == c) :
                                       PRECISION'((5*k + 13*c) % 23 - 11);

        if (!identity_y) begin
            X[0][0] = 8'sh80;
            Y[0][0] = 8'sh80;
            X[LANES-1][K-1] = 8'sd127;
            Y[K-1][LANES-1] = 8'sh80;
        end
    endtask

    task automatic compute_reference();
        int signed x_value, y_value;
        for (int r = 0; r < LANES; r++) begin
            for (int c = 0; c < LANES; c++) begin
                expected[r][c] = '0;
                for (int k = 0; k < K; k++) begin
                    x_value = $signed(X[r][k]);
                    y_value = $signed(Y[k][c]);
                    expected[r][c] += x_value * y_value;
                end
            end
        end
    endtask

    // Enter on a falling edge so the request is stable before it is sampled.
    task automatic run_tile(input bit identity_y);
        load_operands(identity_y);
        compute_reference();
        valid = 1'b1;

        @(posedge clk);
        if (ready !== 1'b1 || done !== 1'b0)
            $fatal(1, "MMU was not ready to accept the tile");

        for (int offset = 1; offset < K + DRAIN_CYCLES; offset++) begin
            @(negedge clk);
            valid = 1'b0;
            if (offset == K) begin
                // All K slices have been read. Exercise input reuse during drain.
                X = '1;
                Y = '1;
            end
            @(posedge clk);
            if (ready !== 1'b0 || done !== 1'b0)
                $fatal(1, "Unexpected ready or done %0d clocks after start", offset);
        end

        @(posedge clk);
        if (done !== 1'b1 || ready !== 1'b0)
            $fatal(1, "Missing completion pulse");

        for (int r = 0; r < LANES; r++)
            for (int c = 0; c < LANES; c++)
                if (result[r][c] !== expected[r][c])
                    $fatal(1, "result[%0d][%0d] = %0d, expected %0d",
                           r, c, $signed(result[r][c]), expected[r][c]);

        @(negedge clk);
        if (ready !== 1'b1 || done !== 1'b0)
            $fatal(1, "MMU did not return to ready after completion");
    endtask

    initial begin
        repeat (2) @(negedge clk);
        if (ready !== 1'b0 || done !== 1'b0 || result !== '0)
            $fatal(1, "Reset did not clear the MMU");
        rst = 1'b0;

        run_tile(1'b1);
        $display("PASS: X times identity");
        run_tile(1'b0);
        $display("PASS: dense signed matrix multiply and consecutive tiles");
        $finish;
    end

    initial begin
        #5000;
        $fatal(1, "MMU test timed out");
    end
endmodule
