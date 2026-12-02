`timescale 1ns / 1ps
`include "stories260k_config.svh"

module tb_attention;
    localparam int EDGE_POSITIONS [6] = '{64, 127, 128, 255, 256, `LLAMA_CONTEXT_LENGTH-1};
    logic clk = 0, rst = 1, start = 0, busy, done;
    logic [`LLAMA_ACT_AW-1:0] query_base, score_base, act_read_addr, act_write_addr;
    logic [2:0] layer;
    logic [`LLAMA_POS_WIDTH-1:0] pos;
    logic act_read_enable, act_write_enable, k_read_enable, k_shift_read_enable;
    logic [31:0] act_read_data, act_write_data;
    logic [`LLAMA_KV_AW-1:0] k_read_addr;
    logic [`LLAMA_KV_SHIFT_AW-1:0] k_shift_read_addr;
    logic [7:0] k_read_data, k_shift_read_data;

    int signed query[64];
    logic [31:0] expected[8][`LLAMA_CONTEXT_LENGTH];
    int layer_id, length, src, dest;
    int q_reads, k_reads, shift_reads, writes;
    int words_checked = 0;

    always #5 clk = ~clk;
    attention dut (.*);

    function automatic int signed key_code(input int l, t, h, lane);
        return ((43*l + 13*t + 71*h + 31*lane*lane + 3*t*lane) % 255) - 127;
    endfunction

    function automatic int key_shift(input int l, t);
        return (3*l + 11*t) % 26;
    endfunction

    function automatic longint round_shift(input longint value, input int bits);
        longint scale, whole, tail;
        scale = 64'sd1 << bits;
        whole = value >>> bits;
        tail = value - whole*scale;
        if (2*tail > scale || (2*tail == scale && whole[0])) whole++;
        return whole;
    endfunction

    always @(posedge clk) if (!rst) begin
        if (act_read_enable) begin
            if (!busy || q_reads >= 128 || act_read_addr !== `LLAMA_ACT_AW'(src + q_reads%64))
                $fatal(1, "Bad Q read at %0d", act_read_addr);
            act_read_data <= query[q_reads%64];
            q_reads++;
        end
        if (k_read_enable) begin
            int head, time_id, lane;
            head = k_reads / (8*length);
            time_id = (k_reads/8) % length;
            lane = k_reads%8;
            if (!busy || q_reads != 128 || head >= 4 ||
                k_read_addr !== `LLAMA_KV_AW'(32*(`LLAMA_CONTEXT_LENGTH*layer_id + time_id) + 8*head + lane))
                $fatal(1, "Bad key read at %0d for layer %0d length %0d", k_read_addr, layer_id, length);
            k_read_data <= 8'(key_code(layer_id, time_id, head, lane));
            k_reads++;
        end
        if (k_shift_read_enable) begin
            int time_id;
            time_id = shift_reads%length;
            if (!k_read_enable || shift_reads >= 4*length ||
                k_shift_read_addr !== `LLAMA_KV_SHIFT_AW'(`LLAMA_CONTEXT_LENGTH*layer_id + time_id))
                $fatal(1, "Bad key shift read at %0d", k_shift_read_addr);
            k_shift_read_data <= 8'(key_shift(layer_id, time_id));
            shift_reads++;
        end
        if (act_write_enable) begin
            int head, time_id;
            head = 2*(writes / (2*length)) + writes%2;
            time_id = (writes/2) % length;
            if (!busy || head >= 8 || act_write_addr !== `LLAMA_ACT_AW'(dest + `LLAMA_CONTEXT_LENGTH*head + time_id) ||
                act_write_data !== expected[head][time_id])
                $fatal(1, "layer %0d length %0d head %0d pos %0d score %h expected %h",
                       layer_id, length, head, time_id, act_write_data, expected[head][time_id]);
            writes++;
            words_checked++;
        end
    end

    task automatic start_case(input int l, p);
        int s, q_code[64], dot, bits;
        longint peak, raw, magnitude, result;
        layer_id = l;
        length = p+1;
        src = 128 + l;
        dest = `LLAMA_ATT_BASE;
        s = (p + 5*l) % 25;
        for (int i = 0; i < 64; i++) begin
            raw = (((31*i*i + 17*p*i + 5*l) % 241) - 120) * (64'sd1 << s);
            if (s > 0 && i%3 == 0) raw += 64'sd1 << (s-1);
            query[i] = 32'(raw);
        end
        // Put the peak last and exercise a zero vector and INT32_MIN.
        query[63] = 32'(64'sd127 << s);
        if (p == 0)
            for (int i = 0; i < 64; i++) query[i] = 0;
        if (p == 63) query[63] = 32'sh8000_0000;

        peak = 0;
        for (int i = 0; i < 64; i++) begin
            raw = query[i];
            magnitude = raw < 0 ? -raw : raw;
            if (magnitude > peak) peak = magnitude;
        end
        s = 0;
        while (peak > (64'sd127 << s)) s++;
        for (int i = 0; i < 64; i++) q_code[i] = int'(round_shift(64'(query[i]), s));

        for (int h = 0; h < 8; h++)
            for (int t = 0; t < length; t++) begin
                dot = 0;
                for (int lane = 0; lane < 8; lane++)
                    dot += q_code[8*h+lane] * key_code(l, t, h/2, lane);
                result = 64'(dot) * 64'sd11585;
                bits = 39 - s - key_shift(l, t);
                result = bits < 0 ? result <<< (-bits) : round_shift(result, bits);
                if (result > 32767) result = 32767;
                if (result < -32768) result = -32768;
                expected[h][t] = {16'd0, 16'(result)};
            end

        {q_reads, k_reads, shift_reads, writes} = '0;
        {layer, pos} = {3'(l), `LLAMA_POS_WIDTH'(p)};
        query_base = `LLAMA_ACT_AW'(src);
        score_base = `LLAMA_ACT_AW'(dest);
        start = 1;
        @(negedge clk);
        start = 0;
        {layer, pos, query_base, score_base} = 'x;
        if (!busy || done) $fatal(1, "ATTN_SCORE did not accept start");
    endtask

    initial begin
        repeat (2) @(negedge clk);
        rst = 0;
        start_case(4, 63);
        wait (k_reads == 4);
        @(negedge clk);
        rst = 1;
        @(negedge clk);
        if (busy || done || act_write_enable || k_read_enable)
            $fatal(1, "Reset did not cancel ATTN_SCORE");
        rst = 0;

        for (int l = 0; l < 5; l++)
            for (int n = 0; n < 64 + $size(EDGE_POSITIONS); n++) begin
                start_case(l, n < 64 ? n : EDGE_POSITIONS[n-64]);
                wait (done);
                @(negedge clk);
                if (busy || writes != 8*length || k_reads != 32*length || shift_reads != 4*length)
                    $fatal(1, "ATTN_SCORE retired before all reads and score writes");
                @(negedge clk);
                if (done) $fatal(1, "Done must pulse");
            end
        $display("PASS: %0d Q8.8 scores at short and boundary lengths in all five layers, with shared key reads", words_checked);
        $finish;
    end

    initial begin
        #30000000;
        $fatal(1, "ATTN_SCORE timed out");
    end
endmodule
