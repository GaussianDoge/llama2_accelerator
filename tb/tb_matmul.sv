`timescale 1ns / 1ps

module tb_matmul;
    logic clk = 0, rst = 1, valid = 0;
    logic ready, done;
    logic [31:0] a_base = 0, b_base = 0, c_base = 0;
    logic [15:0] m = 0, n = 0, k = 0;
    logic read_enable, c_write_enable;
    logic [25:0] a_read_addr, b_read_addr;
    logic [511:0] a_read_data, b_read_data;
    logic [29:0] c_write_addr;
    logic signed [31:0] c_write_data;

    logic a_load = 0, b_load = 0, c_read = 0;
    logic [7:0] a_load_addr, b_load_addr;
    logic [511:0] a_load_data, b_load_data;
    logic [8:0] c_read_addr;
    logic signed [31:0] c_read_data;
    int reads = 0, writes = 0;

    matmul dut (.*);

    mem #(.DATA_WIDTH(512), .DEPTH(256), .OUTPUT_REGISTER(1)) a_mem (
        .clk(clk), .read_enable(read_enable), .read_addr(a_read_addr[7:0]), .read_data(a_read_data),
        .write_enable(a_load), .write_addr(a_load_addr), .write_data(a_load_data)
    );
    mem #(.DATA_WIDTH(512), .DEPTH(256), .OUTPUT_REGISTER(1)) b_mem (
        .clk(clk), .read_enable(read_enable), .read_addr(b_read_addr[7:0]), .read_data(b_read_data),
        .write_enable(b_load), .write_addr(b_load_addr), .write_data(b_load_data)
    );
    mem #(.DATA_WIDTH(32), .DEPTH(512)) c_mem (
        .clk(clk), .read_enable(c_read), .read_addr(c_read_addr), .read_data(c_read_data),
        .write_enable(c_write_enable), .write_addr(c_write_addr[8:0]), .write_data(c_write_data)
    );

    always #5 clk = ~clk;
    always @(posedge clk) begin
        if (read_enable) reads <= reads + 1;
        if (c_write_enable) writes <= writes + 1;
    end

    function automatic int operand(input bit is_a, input int row, col);
        if (is_a)
            return ((37*row + 11*col + 3*row*col + 67) % 256) - 128;
        return ((23*row + 17*col + 5*row*col + 91) % 256) - 128;
    endfunction

    function automatic logic [511:0] pack_tile(
        input bit is_a, input int row_start, col_start, rows, cols
    );
        logic [511:0] word;
        word = '0;
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++)
                if (row_start + r < rows && col_start + c < cols)
                    word[8*(8*r+c) +: 8] = 8'(operand(is_a, row_start + r, col_start + c));
        return word;
    endfunction

    task automatic run_case(input int rows, cols, terms, a_start, b_start, c_start);
        int addr, start_reads, start_writes, expected;

        addr = a_start;
        for (int r = 0; r < rows; r += 8) begin
            for (int i = 0; i < terms; i += 8) begin
                a_load = 1;
                a_load_addr = 8'(addr);
                a_load_data = pack_tile(1'b1, r, i, rows, terms);
                addr++;
                @(negedge clk);
            end
        end
        a_load = 0;

        addr = b_start;
        for (int i = 0; i < terms; i += 8) begin
            for (int c = 0; c < cols; c += 8) begin
                b_load = 1;
                b_load_addr = 8'(addr);
                b_load_data = pack_tile(1'b0, i, c, terms, cols);
                addr++;
                @(negedge clk);
            end
        end
        b_load = 0;

        start_reads = reads;
        start_writes = writes;
        a_base = 32'(a_start * 64);
        b_base = 32'(b_start * 64);
        c_base = 32'(c_start * 4);
        m = 16'(rows);
        n = 16'(cols);
        k = 16'(terms);
        valid = 1;
        @(posedge clk);
        if (ready !== 1'b1)
            $fatal(1, "MATMUL was not ready for the command");
        @(negedge clk);
        valid = 0;
        m = '0;
        n = '0;
        k = '0;

        do @(negedge clk); while (done !== 1'b1);
        if (ready !== 1'b1 || writes - start_writes != rows * cols ||
            reads - start_reads != ((rows+7)/8) * ((cols+7)/8) * ((terms+7)/8))
            $fatal(1, "Wrong number of tile reads or result writes for M=%0d N=%0d K=%0d", rows, cols, terms);

        for (int r = 0; r < rows; r++) begin
            for (int c = 0; c < cols; c++) begin
                expected = 0;
                for (int i = 0; i < terms; i++)
                    expected += operand(1'b1, r, i) * operand(1'b0, i, c);
                c_read = 1;
                c_read_addr = 9'(c_start + r*cols + c);
                @(negedge clk);
                if (c_read_data !== expected)
                    $fatal(1, "M=%0d N=%0d K=%0d C[%0d][%0d]=%0d expected %0d",
                           rows, cols, terms, r, c, c_read_data, expected);
            end
        end
        c_read = 0;
        $display("PASS MATMUL M=%0d N=%0d K=%0d", rows, cols, terms);
    endtask

    initial begin
        repeat (2) @(negedge clk);
        rst = 0;
        run_case(8, 8, 8, 1, 2, 330);
        run_case(1, 64, 64, 3, 5, 11);
        run_case(1, 32, 64, 43, 71, 410);
        run_case(9, 13, 17, 17, 13, 93);
        run_case(1, 64, 172, 7, 19, 245);
        $display("PASS: BRAM tile reads, MMU accumulation, and contiguous result writes");
        $finish;
    end

    initial begin
        #200000;
        $fatal(1, "MATMUL simulation timed out");
    end
endmodule
