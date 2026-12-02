`timescale 1ns / 1ps
`include "stories260k_config.svh"

module tb_rope_exec;
    localparam int COS_BASE = `LLAMA_ROPE_COS_BASE, SIN_BASE = `LLAMA_ROPE_SIN_BASE;
    logic clk = 0, rst = 1, start = 0, busy, done;
    logic [`LLAMA_ACT_AW-1:0] src_base, dest_base, act_read_addr, act_write_addr;
    logic [`LLAMA_POS_WIDTH-1:0] pos;
    logic is_key, act_read_enable, const_read_enable, act_write_enable;
    logic [`LLAMA_CONST_AW-1:0] const_read_addr;
    logic signed [31:0] act_read_data;
    logic signed [15:0] const_read_data;
    logic [31:0] act_write_data, act_mem[`LLAMA_ACT_DEPTH], expected[64];
    logic signed [15:0] const_mem[`LLAMA_CONST_DEPTH];
    int reads, const_reads, writes, length, source, dest, position;

    always #5 clk = ~clk;
    rope_exec dut (.*);

    always @(posedge clk) begin
        if (act_read_enable) begin
            if (reads >= length || act_read_addr !== `LLAMA_ACT_AW'(source + reads))
                $fatal(1, "Unexpected activation read at %0d", act_read_addr);
            act_read_data <= act_mem[act_read_addr];
            reads++;
        end
        if (const_read_enable) begin
            if (const_reads >= 8 || const_read_addr !==
                `LLAMA_CONST_AW'((const_reads < 4 ? COS_BASE : SIN_BASE) + 4*position + const_reads%4))
                $fatal(1, "Unexpected coefficient read at %0d", const_read_addr);
            const_read_data <= const_mem[const_read_addr];
            const_reads++;
        end
        if (act_write_enable) begin
            if (reads != length || const_reads != 8 || writes >= length)
                $fatal(1, "Unexpected write after %0d activation reads", reads);
            if (act_write_addr !== `LLAMA_ACT_AW'(dest + writes) || act_write_data !== expected[writes])
                $fatal(1, "pos %0d, length %0d, lane %0d: got %h expected %h",
                       position, length, writes, act_write_data, expected[writes]);
            act_mem[act_write_addr] <= act_write_data;
            writes++;
        end
        if (done && (busy || writes != length))
            $fatal(1, "RoPE completed before the last write");
    end

    function automatic logic [31:0] round_saturate(input longint value);
        longint rounded, fraction;
        rounded = value >>> 14;
        fraction = value - (rounded <<< 14);
        if (fraction > 8192 || (fraction == 8192 && rounded[0])) rounded++;
        if (rounded > 64'sd2147483647) return 32'h7fff_ffff;
        if (rounded < -64'sd2147483648) return 32'h8000_0000;
        return 32'(rounded);
    endfunction

    task automatic check_vector(input int token_pos, input bit key, in_place);
        int cos_addr, sin_addr;
        longint x, y, c, s;
        position = token_pos;
        length = key ? 32 : 64;
        source = key ? 192 : 128;
        dest = in_place ? source : 320;
        cos_addr = COS_BASE + 4*position;
        sin_addr = SIN_BASE + 4*position;
        // Pair zero exercises ties. Pair one exercises signed saturation.
        const_mem[cos_addr  ] = 8192;
        const_mem[sin_addr  ] = 0;
        const_mem[cos_addr+1] = 11585;
        const_mem[sin_addr+1] = 11585;
        const_mem[cos_addr+2] = 16'(-6375 + position);
        const_mem[sin_addr+2] = 15093;
        const_mem[cos_addr+3] = 15137;
        const_mem[sin_addr+3] = 16'(6433 - position);
        for (int h = 0; h < length/8; h++) begin
            act_mem[source+8*h  ] = 2*h + 1;
            act_mem[source+8*h+1] = -2*h - 1;
            act_mem[source+8*h+2] = h[0] ? 32'h8000_0000 : 32'h7fff_ffff;
            act_mem[source+8*h+3] = act_mem[source+8*h+2];
            for (int i = 4; i < 8; i++)
                act_mem[source+8*h+i] = (position*79 + 43*h - 31*i)*81371;
        end
        for (int i = 0; i < length; i += 2) begin
            x = $signed(act_mem[source+i]);
            y = $signed(act_mem[source+i+1]);
            c = const_mem[cos_addr+(i%8)/2];
            s = const_mem[sin_addr+(i%8)/2];
            expected[i]   = round_saturate(x*c - y*s);
            expected[i+1] = round_saturate(x*s + y*c);
        end
        {reads, const_reads, writes} = '0;
        pos = `LLAMA_POS_WIDTH'(position);
        src_base = `LLAMA_ACT_AW'(source);
        dest_base = `LLAMA_ACT_AW'(dest);
        is_key = key;
        start = 1;
        @(negedge clk);
        if (!busy || done) $fatal(1, "RoPE did not accept start");
        start = 0;
        {pos, src_base, dest_base, is_key} = 'x;
        wait (done);
        @(negedge clk);
        if (writes != length || busy) $fatal(1, "Bad completion");
        @(negedge clk);
        if (done) $fatal(1, "RoPE done must pulse");
    endtask

    initial begin
        repeat (2) @(negedge clk);
        rst = 0;
        for (int p = 0; p < `LLAMA_CONTEXT_LENGTH; p++) begin
            check_vector(p, 1'b0, p[0]);
            check_vector(p, 1'b1, !p[0]);
        end
        $display("PASS: Q/K RoPE across %0d positions, with rounding, saturation, and in-place writes",
                 `LLAMA_CONTEXT_LENGTH);
        $finish;
    end

    initial begin
        #3000000;
        $fatal(1, "RoPE execution timed out");
    end
endmodule
