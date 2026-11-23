`timescale 1ns / 1ps

module tb_dot_vector;
    localparam int VECTOR_SIZE = 64;
    localparam int COMPUTE_CYCLES = 8;

    logic clk = 1'b0;
    logic rst = 1'b1;
    logic valid = 1'b0;
    logic [VECTOR_SIZE-1:0][7:0] a = '0, b = '0;
    logic signed [31:0] sum;
    logic ready, done;

    dot_vector dut (
        .clk(clk), .rst(rst), .valid(valid), .a(a), .b(b),
        .sum(sum), .ready(ready), .done(done)
    );
    always #5 clk = ~clk;

    // Enter on a falling edge with both vectors ready.
    task automatic check_dot(input int test_id);
        int signed expected, a_value, b_value;
        expected = 0;
        for (int i = 0; i < VECTOR_SIZE; i++) begin
            a_value = $signed(a[i]);
            b_value = $signed(b[i]);
            expected += a_value * b_value;
        end

        valid = 1'b1;
        @(posedge clk);
        if (ready !== 1'b1)
            $fatal(1, "Test %0d: request was not accepted", test_id);
        @(negedge clk);
        valid = 1'b0;

        for (int cycle = 2; cycle <= COMPUTE_CYCLES; cycle++) begin
            @(posedge clk);
            if (ready !== 1'b0 || done !== 1'b0)
                $fatal(1, "Test %0d: ready=%b done=%b before clock %0d", test_id, ready, done, cycle);
            @(negedge clk);
        end

        if (ready !== 1'b1 || done !== 1'b1)
            $fatal(1, "Test %0d: expected ready and done after eight clocks", test_id);
        if (sum !== expected)
            $fatal(1, "Test %0d: got %0d, expected %0d", test_id, sum, expected);
    endtask

    initial begin
        repeat (2) @(negedge clk);
        if (ready !== 1'b0 || done !== 1'b0 || sum !== '0)
            $fatal(1, "Reset did not clear the dot product");
        rst = 1'b0;

        // Give each element a turn as the only contributing product.
        for (int i = 0; i < VECTOR_SIZE; i++) begin
            a = '0;
            b = '0;
            a[i] = -8'sd13;
            b[i] = 8'sd17;
            check_dot(i);
        end

        for (int i = 0; i < VECTOR_SIZE; i++) begin
            a[i] = 8'((29*i + 65) % 256 - 128);
            b[i] = 8'((19*i + 34) % 256 - 128);
        end
        check_dot(64);

        a = {VECTOR_SIZE{8'h80}};
        b = {VECTOR_SIZE{8'h80}};
        check_dot(65);
        b = {VECTOR_SIZE{8'h7f}};
        check_dot(66);

        @(posedge clk);
        #1;
        if (ready !== 1'b1 || done !== 1'b0 || sum !== -32'sd1040384)
            $fatal(1, "Idle did not assert ready and hold the last result");

        $display("PASS: signed 64-element dot product, ready handshake, and eight-clock completion");
        $finish;
    end

    initial begin
        #10000;
        $fatal(1, "Dot-vector simulation timed out");
    end
endmodule
