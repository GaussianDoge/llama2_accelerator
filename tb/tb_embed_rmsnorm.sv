`timescale 1ns / 1ps
`include "stories260k_config.svh"

// Run from the project root with the Stories260K INT8 export.
// Check layer-0 projections, KV cache writes, and attention at position zero.
module tb_embed_rmsnorm #(
    parameter MODEL_FILE = "llama2/weights_export/int8.mem",
    parameter PROGRAM_FILE = "isa/forward.mem",
    parameter SWIGLU_LUT_FILE = "src/swiglu_lut.mem"
);
    localparam int EMB = 0, WQ = 33792, WK = 38016, WV = 40128, WO = 42240, ATTN_GAIN = 266352;
    localparam int ROPE_COS = 267760, ROPE_SIN = ROPE_COS + 8*`LLAMA_CONTEXT_LENGTH;
    localparam int MODEL_BYTES = ROPE_SIN + 8*`LLAMA_CONTEXT_LENGTH;
    logic [7:0] model_bytes [0:MODEL_BYTES-1];
    int x[64], norm[64], packed_norm[64];
    int shift;

    logic clk = 0, rst = 1, start_valid = 0, prompt_valid = 0;
    logic start_ready, prompt_ready, ext_valid;
    logic [8:0] token;
    logic [7:0] ext_pc, ext_op;
    logic read_en = 0, weight_we = 0, const_we = 0;
    logic [`LLAMA_ACT_AW-1:0] read_addr;
    logic [31:0] read_data;
    logic [12:0] weight_addr;
    logic [`LLAMA_CONST_AW-1:0] const_addr;
    logic [511:0] weight_data;
    logic [15:0] const_data;
    always #5 clk = ~clk;

    accelerator_top #(.PROG_INIT_FILE(PROGRAM_FILE), .SWIGLU_LUT_FILE(SWIGLU_LUT_FILE)) dut (
        .clk, .rst, .start_valid, .start_ready, .prompt_len(`LLAMA_COUNT_WIDTH'(1)),
        .max_new(`LLAMA_COUNT_WIDTH'(1)),
        .sample_on_arm(1'b0), .prompt_ready, .prompt_valid, .prompt_token(token),
        .out_valid(), .out_ready(1'b1), .out_token(), .busy(), .done(), .error(),
        .sample_request(), .sample_valid(1'b0), .sample_token(9'd0),
        .ext_exec_valid(ext_valid), .ext_exec_ready(1'b0), .ext_exec_done(1'b0),
        .ext_exec_pc(ext_pc), .ext_exec_op(ext_op), .ext_exec_d(), .ext_exec_a(), .ext_exec_b(),
        .ext_exec_layer(), .ext_exec_pos(), .ext_exec_token(), .ext_exec_selected_token(9'd0),
        .ext_act_read_enable(read_en), .ext_act_read_addr(read_addr), .ext_act_read_data(read_data),
        .ext_act_write_enable(1'b0), .ext_act_write_addr('0), .ext_act_write_data('0),
        .ext_b_write_enable(weight_we), .ext_b_write_addr(weight_addr), .ext_b_write_data(weight_data),
        .ext_const_write_enable(const_we), .ext_const_write_addr(const_addr), .ext_const_write_data(const_data)
    );

    function automatic logic [15:0] word_at(input int addr);
        return {model_bytes[addr+1], model_bytes[addr]};
    endfunction

    function automatic int nearest_even(input real value);
        real lower;
        int whole;
        lower = $floor(value);
        whole = $rtoi(lower);
        return whole + int'((value-lower > 0.5) || (value-lower == 0.5 && whole[0]));
    endfunction

    // The reference below reads ordinary checkpoint rows. Only the FPGA
    // preload transposes and packs them into the hardware's 8x8 tiles.
    task automatic load_matrix(input int raw_base, rows, tile_base, scale_base);
        for (int k = 0; k < 64; k += 8)
            for (int n = 0; n < rows; n += 8) begin
                weight_we = 1;
                weight_addr = tile_base + (k/8)*(rows/8) + n/8;
                for (int r = 0; r < 8; r++)
                    for (int c = 0; c < 8; c++)
                        weight_data[8*(8*r+c) +: 8] = model_bytes[raw_base + 64*(n+c) + k+r];
                @(negedge clk);
            end
        weight_we = 0;
        for (int n = 0; n < rows; n++) begin
            const_we = 1;
            const_addr = scale_base + n;
            const_data = word_at(raw_base + 64*rows + 2*n);
            @(negedge clk);
        end
        const_we = 0;
    endtask

    task automatic check_word(input int addr, expected);
        read_en = 1;
        read_addr = addr;
        @(negedge clk);
        if (read_data !== expected)
            $fatal(1, "token %0d word %0d: got %0d, expected %0d", token, addr, $signed(read_data), expected);
        read_en = 0;
    endtask

    task automatic check_projection(input int raw_base, rows, frac_bits, dest);
        int acc, weight_code, scale;
        for (int n = 0; n < rows; n++) begin
            acc = 0;
            for (int k = 0; k < 64; k++) begin
                weight_code = $signed(model_bytes[raw_base + 64*n + k]);
                acc += packed_norm[k] * weight_code;
            end
            scale = word_at(raw_base + 64*rows + 2*n);
            check_word(dest+n, nearest_even(real'(acc)*scale * (2.0 ** (shift-frac_bits))));
        end
    endtask

    task automatic check_cached_vector(input int source, input bit is_value);
        int signed raw[32];
        longint signed word, magnitude, peak;
        int cache_shift;
        logic [7:0] actual_shift, actual_code, expected_code;
        peak = 0;
        for (int i = 0; i < 32; i++) begin
            raw[i] = $signed(dut.u_main_mem.act_mem.words[source+i]);
            word = raw[i];
            magnitude = word < 0 ? -word : word;
            if (magnitude > peak) peak = magnitude;
        end
        cache_shift = 0;
        while (peak > (64'd127 << cache_shift)) cache_shift++;
        actual_shift = is_value ? dut.u_main_mem.v_shift_mem[0] : dut.u_main_mem.k_shift_mem[0];
        if (actual_shift !== 8'(cache_shift))
            $fatal(1, "token %0d vector %0d: cache shift %0d expected %0d",
                   token, is_value, actual_shift, cache_shift);
        for (int i = 0; i < 32; i++) begin
            actual_code = is_value ? dut.u_main_mem.v_cache.words[i] : dut.u_main_mem.k_cache.words[i];
            expected_code = 8'(nearest_even(real'(raw[i]) / (2.0 ** cache_shift)));
            if (actual_code !== expected_code)
                $fatal(1, "token %0d vector %0d lane %0d: cache code %h expected %h",
                       token, is_value, i, actual_code, expected_code);
        end
    endtask

    task automatic check_token(input int id);
        real sum_sq;
        int scale, gain, max_abs, code;
        rst = 1;
        @(negedge clk);
        rst = 0;
        @(negedge clk);
        if (!start_ready) $fatal(1, "controller did not accept start");
        start_valid = 1;
        @(negedge clk);
        start_valid = 0;
        if (!prompt_ready) $fatal(1, "controller did not request prompt token");
        token = id;
        prompt_valid = 1;
        @(negedge clk);
        prompt_valid = 0;
        wait (ext_valid);
        @(negedge clk);
        if (ext_pc !== 8'd12 || ext_op !== 8'h0c)
            $fatal(1, "expected the test stop after WO, got PC %0d opcode %h", ext_pc, ext_op);

        sum_sq = 0.0;
        scale = word_at(64*512 + 2*id);
        for (int i = 0; i < 64; i++) begin
            code = $signed(model_bytes[64*id+i]);
            x[i] = nearest_even(real'(code)*scale/64.0);
            sum_sq += real'(x[i])*x[i];
            check_word(i, x[i]);
        end
        max_abs = 0;
        for (int i = 0; i < 64; i++) begin
            gain = $signed(word_at(ATTN_GAIN+2*i));
            norm[i] = nearest_even(16.0*x[i]*gain / $sqrt(sum_sq/64.0 + 42950.0));
            if (norm[i] > max_abs) max_abs = norm[i];
            if (-norm[i] > max_abs) max_abs = -norm[i];
            check_word(64+i, norm[i]);
        end
        shift = 0;
        while (max_abs > (127 << shift)) shift++;
        for (int i = 0; i < 64; i++)
            packed_norm[i] = nearest_even(real'(norm[i]) / (2.0 ** shift));
        check_projection(WQ, 64, 22, 128);
        check_projection(WK, 32, 22, 192);
        check_projection(WV, 32, 24, 224);
        check_cached_vector(192, 1'b0);
        check_cached_vector(224, 1'b1);
        for (int h = 0; h < 8; h++) begin
            check_word(`LLAMA_ATT_BASE + `LLAMA_CONTEXT_LENGTH*h, 32'h0000_8000);
            for (int lane = 0; lane < 8; lane++)
                check_word(256+8*h+lane, int'($signed(dut.u_main_mem.v_cache.words[8*(h/2)+lane]))
                                       <<< dut.u_main_mem.v_shift_mem[0][4:0]);
        end
    endtask

    initial begin
        $readmemh(MODEL_FILE, model_bytes);
        if ($isunknown(model_bytes[MODEL_BYTES-1])) $fatal(1, "Missing Stories260K INT8 export: %s", MODEL_FILE);
        @(negedge clk);
        // Stop before the residual changes X. SELECT waits on the extension port.
        dut.u_imem.words[12] = 32'h0c0c0b00;
        load_matrix(EMB, 512, 0, 0);
        load_matrix(WQ, 64, 512, 512);
        load_matrix(WK, 32, 576, 576);
        load_matrix(WV, 32, 608, 608);
        load_matrix(WO, 64, 640, 640);
        for (int i = 0; i < 64; i++) begin
            const_we = 1;
            const_addr = 3512+i;
            const_data = word_at(ATTN_GAIN+2*i);
            @(negedge clk);
        end
        for (int i = 0; i < 4; i++) begin
            const_addr = `LLAMA_ROPE_COS_BASE+i;
            const_data = word_at(ROPE_COS+2*i);
            @(negedge clk);
            const_addr = `LLAMA_ROPE_SIN_BASE+i;
            const_data = word_at(ROPE_SIN+2*i);
            @(negedge clk);
        end
        const_we = 0;
        for (int id = 0; id <= 8; id++) check_token(id);
        check_token(403);
        check_token(511);
        $display("PASS: EMBED through attention and WO for 11 tokens (704 cache bytes, 88 probabilities, 704 context words)");
        $finish;
    end

    initial begin
        #3000000;
        $fatal(1, "EMBED/RMSNorm integration timed out");
    end
endmodule
