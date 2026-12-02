`timescale 1ns / 1ps
`include "stories260k_config.svh"

module tb_elementwise #(
    parameter SWIGLU_LUT_FILE = "src/swiglu_lut.mem"
);
    logic clk = 0, rst = 1, start = 0, use_swiglu, busy, done;
    logic [`LLAMA_ACT_AW-1:0] a_base, b_base, dest_base, act_read_addr, act_write_addr;
    logic act_read_enable, act_write_enable;
    logic [31:0] act_read_data, act_write_data;
    logic [31:0] words[2048], expected[172];
    int source_a, source_b, dest, length, reads, writes;
    int words_checked = 0;

    always #5 clk = ~clk;
    elementwise_exec #(.SWIGLU_LUT_FILE(SWIGLU_LUT_FILE)) dut (.*);

    function automatic logic [31:0] clamp32(input logic signed [95:0] value);
        if (value > 96'sd2147483647) return 32'h7fff_ffff;
        if (value < -96'sd2147483648) return 32'h8000_0000;
        return 32'(value);
    endfunction

    function automatic int table_entry(input int index);
        real x;
        x = index/128.0;
        return $rtoi(x/(1.0+$exp(x))*1073741824.0+0.5);
    endfunction

    function automatic logic [31:0] reference_swiglu(input int a, b);
        longint magnitude, correction;
        int index, fraction;
        logic signed [95:0] gate_fixed, value, quotient, remainder, denominator;
        magnitude = a;
        if (magnitude < 0) magnitude = -magnitude;
        index = int'(magnitude/512);
        fraction = int'(magnitude%512);
        correction = 0;
        if (index < 4096)
            correction = 64'(table_entry(index))*(512-fraction)
                         + 64'(table_entry(index+1))*fraction;
        gate_fixed = a > 0 ? 96'(a) <<< 23 : 0;
        value = (gate_fixed - 96'(correction))*96'(b);
        denominator = 96'sd1 << 39;
        quotient = value >>> 39;
        remainder = value - quotient*denominator;
        if (2*remainder > denominator || (2*remainder == denominator && quotient[0])) quotient++;
        return clamp32(quotient);
    endfunction

    always @(posedge clk) if (!rst) begin
        if (act_read_enable) begin
            if (!busy || reads >= 2*length ||
                act_read_addr !== `LLAMA_ACT_AW'((reads[0] ? source_b : source_a) + reads/2))
                $fatal(1, "Bad elementwise read at %0d", act_read_addr);
            act_read_data <= words[act_read_addr];
            reads++;
        end
        if (act_write_enable) begin
            if (!busy || writes >= length || reads < 2*(writes+1) ||
                act_write_addr !== `LLAMA_ACT_AW'(dest+writes) || act_write_data !== expected[writes])
                $fatal(1, "Length %0d lane %0d got %h expected %h",
                       length, writes, act_write_data, expected[writes]);
            words[act_write_addr] <= act_write_data;
            writes++;
            words_checked++;
        end
    end

    task automatic launch(input bit swiglu_mode, input int destination);
        int a, b;
        length = swiglu_mode ? 172 : 64;
        source_a = 384;
        source_b = 624;
        case (destination)
            0: dest = source_a;
            1: dest = source_b;
            default: dest = 944;
        endcase
        words[dest-1] = 32'h7123_4567;
        words[dest+length] = 32'h89ab_cdef;
        for (int i = 0; i < length; i++) begin
            a = ((1637*i + 719*destination) % 524288) - 262144;
            b = ((6011*i + 53*destination) % 524288) - 262144;
            case (i)
                0: begin a = 32'sh7fff_ffff; b = 32'sh7fff_ffff; end
                1: begin a = 32'sh8000_0000; b = 32'sh8000_0000; end
                2: begin a = 32'sh7fff_ffff; b = 32'sh8000_0000; end
                3: begin a = 0; b = 32'sh8000_0000; end
                4: begin a = 1; b = 65536; end
                5: begin a = -1; b = 65536; end
                6: begin a = 32*65536-1; b = 65537; end
                7: begin a = -32*65536-1; b = -65537; end
                8: begin a = 32*65536; b = -65537; end
                9: begin a = -32*65536+1; b = -65537; end
            endcase
            words[source_a+i] = 32'(a);
            words[source_b+i] = 32'(b);
            expected[i] = swiglu_mode ? reference_swiglu(a,b) : clamp32(96'(a)+96'(b));
        end
        {reads, writes} = '0;
        {a_base, b_base, dest_base} = {`LLAMA_ACT_AW'(source_a), `LLAMA_ACT_AW'(source_b), `LLAMA_ACT_AW'(dest)};
        use_swiglu = swiglu_mode;
        start = 1;
        @(negedge clk);
        if (!busy || done) $fatal(1, "Did not accept start");
        start = 0;
        {a_base, b_base, dest_base, use_swiglu} = 'x;
    endtask

    task automatic check_completion;
        wait (done);
        @(negedge clk);
        if (busy || reads != 2*length || writes != length)
            $fatal(1, "Retired before all elementwise writes");
        if (words[dest-1] !== 32'h7123_4567 || words[dest+length] !== 32'h89ab_cdef)
            $fatal(1, "Overwrote memory outside the destination");
        for (int i = 0; i < length; i++)
            if (words[dest+i] !== expected[i]) $fatal(1, "Wrong result stored at lane %0d", i);
        @(negedge clk);
        if (done) $fatal(1, "Done must pulse");
    endtask

    initial begin
        repeat (2) @(negedge clk);
        rst = 0;
        launch(1'b1, 0);
        wait (reads == 6);
        @(negedge clk);
        rst = 1;
        @(negedge clk);
        if (busy || done || act_write_enable || act_read_enable) $fatal(1, "Reset did not cancel the command");
        rst = 0;
        for (int destination = 0; destination < 3; destination++) begin
            launch(1'b0, destination);
            check_completion();
            launch(1'b1, destination);
            check_completion();
        end
        if (words_checked != 708) $fatal(1, "Wrong retired word count");
        $display("PASS: 708 ADD and SWIGLU writes, including reset, saturation and source aliases");
        $finish;
    end

    initial begin
        #100000;
        $fatal(1, "Elementwise test timed out");
    end
endmodule
