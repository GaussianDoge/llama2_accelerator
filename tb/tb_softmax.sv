`timescale 1ns / 1ps

module tb_softmax #(
    parameter int MAX_LEN = 512
);
    localparam int LENGTH_WIDTH = $clog2(MAX_LEN + 1);
    localparam int BRAM_DEPTH = MAX_LEN + 32;
    localparam int ADDR_WIDTH = $clog2(BRAM_DEPTH);
    localparam logic [31:0] BEFORE_ROW = 32'h1234abcd;
    localparam logic [31:0] AFTER_ROW = 32'h9876abcd;

    logic clk = 1'b0;
    logic rst = 1'b1;
    logic start = 1'b0;
    logic [31:0] row_base = '0;
    logic [LENGTH_WIDTH-1:0] row_len = '0;
    logic busy, done, read_enable, write_enable;
    logic [29:0] read_addr, write_addr;
    logic [31:0] read_data, write_data;

    logic tb_read_enable = 1'b0, tb_write_enable = 1'b0;
    logic [ADDR_WIDTH-1:0] tb_addr = '0;
    logic [31:0] tb_write_data = '0;

    int signed scores [0:MAX_LEN-1];

    softmax #(.MAX_LEN(MAX_LEN)) dut (
        .clk(clk), .rst(rst), .start(start), .row_base(row_base), .row_len(row_len),
        .busy(busy), .done(done),
        .read_enable(read_enable), .read_addr(read_addr), .read_data(read_data),
        .write_enable(write_enable), .write_addr(write_addr), .write_data(write_data)
    );

    mem #(.DATA_WIDTH(32), .DEPTH(BRAM_DEPTH)) main_bram (
        .clk(clk),
        .read_enable (busy ? read_enable : tb_read_enable),
        .read_addr   (busy ? ADDR_WIDTH'(read_addr) : tb_addr),
        .read_data   (read_data),
        .write_enable(busy ? write_enable : tb_write_enable),
        .write_addr  (busy ? ADDR_WIDTH'(write_addr) : tb_addr),
        .write_data  (busy ? write_data : tb_write_data)
    );

    always #5 clk = ~clk;

    function automatic int unsigned reference_exp(input int distance);
        int interval, fraction, base, next_base;
        if (distance >= 4096)
            return 0;

        interval = distance / 32;
        fraction = distance % 32;
        base = $rtoi(1048576.0 * $exp(-interval / 8.0) + 0.5);
        next_base = $rtoi(1048576.0 * $exp(-(interval + 1) / 8.0) + 0.5);
        return base - ((base - next_base) * fraction + 16) / 32;
    endfunction

    // Drive requests on falling edges.
    task automatic write_word(input int addr, input logic [31:0] data);
        tb_addr = ADDR_WIDTH'(addr);
        tb_write_data = data;
        tb_write_enable = 1'b1;
        @(negedge clk);
        tb_write_enable = 1'b0;
    endtask

    task automatic check_word(input int addr, input logic [31:0] expected);
        tb_addr = ADDR_WIDTH'(addr);
        tb_read_enable = 1'b1;
        @(negedge clk);
        tb_read_enable = 1'b0;
        if (read_data !== expected)
            $fatal(1, "BRAM[%0d]: got %h, expected %h", addr, read_data, expected);
    endtask

    task automatic start_row(input int length, input logic [31:0] byte_base);
        row_len = LENGTH_WIDTH'(length);
        row_base = byte_base;
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;
        row_len = '0;
        row_base = '0;
    endtask

    task automatic check_row(input int length, input int base);
        int max_score, reads, writes, index;
        longint unsigned terms [0:MAX_LEN-1];
        longint unsigned total, inverse;
        logic [15:0] expected [0:MAX_LEN-1];

        max_score = scores[0];
        for (int i = 1; i < length; i++)
            if (scores[i] > max_score)
                max_score = scores[i];

        total = 0;
        for (int i = 0; i < length; i++) begin
            terms[i] = 64'(reference_exp(max_score - scores[i]));
            total += terms[i];
        end
        inverse = ((64'd1 << 40) + (total >> 1)) / total;
        for (int i = 0; i < length; i++)
            expected[i] = 16'((terms[i] * inverse + (64'd1 << 24)) >> 25);

        write_word(base - 1, BEFORE_ROW);
        for (int i = 0; i < length; i++)
            write_word(base + i, 32'(scores[i]));
        write_word(base + length, AFTER_ROW);

        start_row(length, 32'(4 * base));
        reads = 0;
        writes = 0;
        while (done !== 1'b1) begin
            @(posedge clk);
            if (busy !== 1'b1)
                $fatal(1, "Softmax left the row before done");
            if (read_enable) begin
                if (reads >= 3 * length || read_addr !== 30'(base + reads % length))
                    $fatal(1, "Unexpected read %0d at BRAM word %0d", reads, read_addr);
                reads++;
            end
            if (write_enable) begin
                index = writes % length;
                if (writes >= 2 * length || write_addr !== 30'(base + index))
                    $fatal(1, "Unexpected write %0d at BRAM word %0d", writes, write_addr);

                if (writes < length) begin
                    if (reads <= length + index || write_data !== 32'(terms[index]))
                        $fatal(1, "Incorrect exponential write for score %0d", index);
                end else begin
                    if (reads <= 2 * length + index || write_data !== 32'(expected[index]))
                        $fatal(1, "Incorrect probability write for score %0d", index);
                end
                writes++;
            end
            @(negedge clk);
        end

        if (busy !== 1'b0 || reads != 3 * length || writes != 2 * length)
            $fatal(1, "Expected three read passes and two write passes before done");

        check_word(base - 1, BEFORE_ROW);
        for (int i = 0; i < length; i++)
            check_word(base + i, 32'(expected[i]));
        check_word(base + length, AFTER_ROW);

        if (done !== 1'b0 || read_enable !== 1'b0 || write_enable !== 1'b0)
            $fatal(1, "Softmax did not release the main BRAM after done");
    endtask

    initial begin
        repeat (2) @(negedge clk);
        rst = 1'b0;
        start_row(0, 32'd28);
        if (MAX_LEN < (2**LENGTH_WIDTH - 1))
            start_row(MAX_LEN + 1, 32'd28);
        start_row(1, 32'd29);
        if (busy !== 1'b0 || done !== 1'b0 || read_enable !== 1'b0 || write_enable !== 1'b0)
            $fatal(1, "Accepted an invalid row length or base address");

        // Reset after the first exponential write, then supply a fresh score.
        write_word(7, 32'd256);
        start_row(1, 32'd28);
        while (write_enable !== 1'b1)
            @(negedge clk);
        @(negedge clk);
        rst = 1'b1;
        @(negedge clk);
        if (busy !== 1'b0 || done !== 1'b0 || read_enable !== 1'b0 || write_enable !== 1'b0)
            $fatal(1, "Reset did not release the main BRAM");
        rst = 1'b0;

        scores[0] = -32768;
        check_row(1, 7);

        for (int i = 0; i < MAX_LEN; i++)
            scores[i] = -503;
        if (MAX_LEN >= 64)
            check_row(64, 13);
        check_row(MAX_LEN, 21);

        if (MAX_LEN >= 6) begin
            scores[0] = -32768;
            scores[1] = 32767 - 4096;
            scores[2] = 32767 - 4095;
            scores[3] = 32767 - 31;
            scores[4] = 32767 - 32;
            scores[5] = 32767;
            check_row(6, 3);
        end

        for (int i = 0; i < MAX_LEN; i++)
            scores[i] = -(8*i + i % 7);
        check_row(MAX_LEN, 15);

        for (int row = 0; row < 16; row++) begin
            int length;
            length = 1 + (33 * row) % MAX_LEN;
            for (int i = 0; i < length; i++)
                scores[i] = ((519 * row + 59 * i + 37 * i * i) % 4441) - 2390;
            check_row(length, row + 1);
        end

        @(negedge clk);
        if (done !== 1'b0)
            $fatal(1, "Done lasted more than one cycle");
        $display("PASS: in-place softmax on main BRAM, MAX_LEN=%0d, fixed-point results and reset", MAX_LEN);
        $finish;
    end

    initial begin
        #1000000;
        $fatal(1, "Softmax simulation timed out");
    end
endmodule
