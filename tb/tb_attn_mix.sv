`timescale 1ns / 1ps
`include "stories260k_config.svh"

module tb_attn_mix;
    localparam int EDGE_POSITIONS [6] = '{64, 127, 128, 255, 256, `LLAMA_CONTEXT_LENGTH-1};
    logic clk = 0, rst = 1, start = 0, busy, done;
    logic [`LLAMA_ACT_AW-1:0] prob_base, ctx_base, act_read_addr, act_write_addr;
    logic [2:0] layer;
    logic [`LLAMA_POS_WIDTH-1:0] pos;
    logic act_read_enable, act_write_enable, v_read_enable, v_shift_read_enable;
    logic [31:0] act_read_data, act_write_data;
    logic [`LLAMA_KV_AW-1:0] v_read_addr;
    logic [`LLAMA_KV_SHIFT_AW-1:0] v_shift_read_addr;
    logic [7:0] v_read_data, v_shift_read_data;

    logic [31:0] expected[64];
    int layer_id, length, src, dest;
    int prob_reads, value_reads, shift_reads, writes;
    int words_checked = 0;

    always #5 clk = ~clk;
    attn_mix_exec dut (.*);

    function automatic int prob_code(input int l, h, t, n);
        if (n == 1) return 32768;
        if (n == 2) return h[0] ? 16384 : (t == 0 ? 8192 : 24576);
        if (l == 4) return 65535;  // Stress unsigned products and saturation.
        return ((16511 + 213*h + 431*t*t + 1327*l) % 32769) / n;
    endfunction

    function automatic int value_code(input int l, t, h, lane);
        if (l == 4) return lane[0] ? -128 : 127;
        return ((43*l + 13*t + 71*h + 31*lane*lane + 3*t*lane) % 255) - 127;
    endfunction

    function automatic int cache_shift(input int l, t);
        if (l == 4) return 25;
        if (l == 0 && t < 2) return 0;
        return (3*l + 11*t) % 26;
    endfunction

    function automatic logic [31:0] reference_round(input longint value);
        longint whole, remainder;
        whole = value >>> 15;
        remainder = value - whole*32768;
        if (remainder > 16384 || (remainder == 16384 && whole[0])) whole++;
        if (whole > 64'sd2147483647) return 32'h7fff_ffff;
        if (whole < -64'sd2147483648) return 32'h8000_0000;
        return 32'(whole);
    endfunction

    always @(posedge clk) if (!rst) begin
        if (act_read_enable) begin
            int h, t;
            h = 2*(prob_reads/(2*length)) + prob_reads%2;
            t = (prob_reads/2)%length;
            if (!busy || h >= 8 || act_read_addr !== `LLAMA_ACT_AW'(src + `LLAMA_CONTEXT_LENGTH*h + t))
                $fatal(1, "Wrong ATT read at %0d for layer %0d length %0d", act_read_addr, layer_id, length);
            act_read_data <= {16'habcd, 16'(prob_code(layer_id, h, t, length))};
            prob_reads++;
        end
        if (v_shift_read_enable) begin
            int t;
            t = shift_reads%length;
            if (!act_read_enable || shift_reads >= 4*length ||
                v_shift_read_addr !== `LLAMA_KV_SHIFT_AW'(`LLAMA_CONTEXT_LENGTH*layer_id+t))
                $fatal(1, "Wrong V shift read at %0d", v_shift_read_addr);
            v_shift_read_data <= 8'(cache_shift(layer_id, t));
            shift_reads++;
        end
        if (v_read_enable) begin
            int h, t, lane;
            h = value_reads/(8*length);
            t = (value_reads/8)%length;
            lane = value_reads%8;
            if (!busy || h >= 4 ||
                v_read_addr !== `LLAMA_KV_AW'(32*(`LLAMA_CONTEXT_LENGTH*layer_id + t) + 8*h + lane))
                $fatal(1, "Wrong V read at %0d for layer %0d length %0d", v_read_addr, layer_id, length);
            v_read_data <= 8'(value_code(layer_id, t, h, lane));
            value_reads++;
        end
        if (act_write_enable) begin
            if (!busy || writes >= 64 || act_write_addr !== `LLAMA_ACT_AW'(dest+writes) ||
                act_write_data !== expected[writes])
                $fatal(1, "Layer %0d length %0d word %0d got %h expected %h",
                       layer_id, length, writes, act_write_data, expected[writes]);
            writes++;
            words_checked++;
        end
    end

    task automatic start_case(input int l, p);
        longint total, product;
        layer_id = l;
        length = p+1;
        src = `LLAMA_ATT_BASE;
        dest = 256+l;
        for (int h = 0; h < 8; h++)
            for (int lane = 0; lane < 8; lane++) begin
                total = 0;
                for (int t = 0; t < length; t++) begin
                    product = 64'(value_code(l, t, h/2, lane)) * prob_code(l, h, t, length);
                    total += product <<< cache_shift(l, t);
                end
                expected[8*h+lane] = reference_round(total);
            end

        {prob_reads, value_reads, shift_reads, writes} = '0;
        {layer, pos} = {3'(l), `LLAMA_POS_WIDTH'(p)};
        prob_base = `LLAMA_ACT_AW'(src);
        ctx_base = `LLAMA_ACT_AW'(dest);
        start = 1;
        @(negedge clk);
        start = 0;
        {layer, pos, prob_base, ctx_base} = 'x;
        if (!busy || done) $fatal(1, "ATTN_MIX did not accept start");
    endtask

    initial begin
        repeat (2) @(negedge clk);
        rst = 0;
        start_case(4, 63);
        wait (value_reads == 4);
        @(negedge clk);
        rst = 1;
        @(negedge clk);
        if (busy || done || act_write_enable || v_read_enable)
            $fatal(1, "Reset did not cancel ATTN_MIX");
        rst = 0;

        for (int l = 0; l < 5; l++)
            for (int n = 0; n < 64 + $size(EDGE_POSITIONS); n++) begin
                start_case(l, n < 64 ? n : EDGE_POSITIONS[n-64]);
                wait (done);
                @(negedge clk);
                if (busy || writes != 64 || prob_reads != 8*length ||
                    value_reads != 32*length || shift_reads != 4*length)
                    $fatal(1, "ATTN_MIX retired before all reads and CTX writes");
                @(negedge clk);
                if (done) $fatal(1, "Done must pulse");
            end
        $display("PASS: %0d Q16.16 context words at short and boundary lengths in all five layers", words_checked);
        $finish;
    end

    initial begin
        #30000000;
        $fatal(1, "ATTN_MIX timed out");
    end
endmodule
