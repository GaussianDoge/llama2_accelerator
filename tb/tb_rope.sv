`timescale 1ns / 1ps

module tb_rope;
    bit clk;
    always #5 clk = ~clk;
    logic rst, start, busy, done;
    logic [8:0] pos;
    logic [63:0][7:0] q_in, q_out, expected_q;
    logic [31:0][7:0] k_in, k_out, expected_k;

    rope dut (.*);

    function automatic int coeff(input real v);
        return $rtoi(v * 16384.0 + ((v >= 0.0) ? 0.5 : -0.5));
    endfunction

    function automatic logic [7:0] lane(input int v);
        int rounded;
        rounded = (v + 8192) >>> 14;
        if (rounded > 127) return 8'h7f;
        if (rounded < -128) return 8'h80;
        return rounded[7:0];
    endfunction

    function automatic logic [15:0] rotate_pair(
        input logic signed [7:0] x, y, input int i, p
    );
        real angle;
        int c, s;
        angle = p / (10000.0 ** ((i % 8) / 8.0));
        c = coeff($cos(angle));
        s = coeff($sin(angle));
        return {lane(x*s + y*c), lane(x*c - y*s)};
    endfunction

    initial begin
        rst = 1;
        start = 0;
        @(negedge clk);
        rst = 0;
        for (int p = 0; p < 512; p++) begin
            pos = p;
            for (int i = 0; i < 64; i++) q_in[i] = 37*i + 17*p;
            for (int i = 0; i < 32; i++) k_in[i] = 71*i - 23*p;
            for (int i = 0; i < 64; i += 2) begin
                {expected_q[i+1], expected_q[i]} = rotate_pair(q_in[i], q_in[i+1], i, p);
                if (i < 32)
                    {expected_k[i+1], expected_k[i]} = rotate_pair(k_in[i], k_in[i+1], i, p);
            end
            start = 1;
            @(negedge clk);
            start = 0;
            pos = 'x;
            q_in = 'x;
            k_in = 'x;
            for (int head = 0; head < 12; head++) begin
                if (busy !== 1 || done !== 0) $fatal(1, "early completion at head %d", head);
                @(negedge clk);
                for (int lane_idx = 0; lane_idx < 8; lane_idx++) begin
                    if (head < 8) begin
                        if (q_out[8*head+lane_idx] !== expected_q[8*head+lane_idx])
                            $fatal(1, "Q head %d mismatch at position %d", head, p);
                    end else if (k_out[8*(head-8)+lane_idx] !== expected_k[8*(head-8)+lane_idx])
                        $fatal(1, "K head %d mismatch at position %d", head-8, p);
                end
            end
            if (busy !== 0 || done !== 1 || q_out !== expected_q || k_out !== expected_k)
                $fatal(1, "RoPE mismatch at pos %d", p);
        end
        @(negedge clk);
        if (done !== 0) $fatal(1, "done must pulse");
        $display("PASS: RoPE matches reference for all 512 positions");
        $finish;
    end
endmodule
