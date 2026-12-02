`timescale 1ns / 1ps
`include "stories260k_config.svh"

module tb_controller #(parameter ROM_FILE = "isa/forward.mem");
    localparam int WORDS = 24;
    logic clk = 0, rst = 1;
    always #5 clk = ~clk;

    logic start_valid = 0, start_ready, sample_on_arm = 0;
    logic [`LLAMA_COUNT_WIDTH-1:0] prompt_len = 0, max_new = 0;
    logic prompt_ready, prompt_valid = 0, out_valid, out_ready = 0;
    logic [8:0] prompt_token = 0, out_token;
    logic busy, done, error, inst_read_enable;
    logic [$clog2(WORDS)-1:0] inst_addr;
    logic [31:0] inst;
    logic exec_valid, exec_ready = 0, exec_done = 0;
    logic [7:0] exec_pc, exec_op, exec_d, exec_a, exec_b;
    logic [2:0] exec_layer;
    logic [`LLAMA_POS_WIDTH-1:0] exec_pos;
    logic [8:0] exec_token, exec_selected_token = 0;
    logic [15:0] exec_m, exec_n, exec_k;
    logic [31:0] exec_b_base;
    logic sample_request, sample_valid = 0;
    logic [8:0] sample_token = 0;
    // Independent ISA expectations. Include internal control words in the ROM check.
    localparam logic [31:0] EXPECTED [0:WORDS-1] = '{
        32'h01012000, 32'h02020121, 32'h03030222, 32'h03040223, 32'h03050224, 32'h04030300,
        32'h04040400, 32'h05000405, 32'h0606030d, 32'h07060000, 32'h0807060e, 32'h03080725,
        32'h09010108, 32'h02020126, 32'h03090227, 32'h030a0228, 32'h0a09090a, 32'h03080929,
        32'h09010108, 32'h0b000117, 32'h0202012a, 32'h030b0220, 32'h0c0c0b00, 32'hff000000
    };

    controller #(.PROGRAM_WORDS(WORDS)) dut (.*);
    mem #(.DATA_WIDTH(32), .DEPTH(WORDS), .INIT_FILE(ROM_FILE)) imem (
        .clk, .read_enable(inst_read_enable), .read_addr(inst_addr), .read_data(inst),
        .write_enable(1'b0), .write_addr('0), .write_data('0)
    );

    // Check each clock, including cycles inside prompt, output and execution stalls.
    localparam int CMD_WIDTH = 5*8 + 3 + `LLAMA_POS_WIDTH + 9 + 3*16 + 32;
    wire [CMD_WIDTH-1:0] cmd = {exec_pc, exec_op, exec_d, exec_a, exec_b, exec_layer,
                                exec_pos, exec_token, exec_m, exec_n, exec_k, exec_b_base};
    logic [$bits(cmd)-1:0] saved_cmd;
    logic [8:0] saved_out;
    bit cmd_stalled, out_stalled, outstanding;
    wire fetch_buffer_full = dut.fetch_stage.rom_valid && !dut.fetch_stage.rom_ready;
    int issued_count, output_count, full_cycles, flushed_reads;
    always @(posedge clk) begin
        if (rst) begin
            cmd_stalled = 0;
            out_stalled = 0;
            outstanding = 0;
        end else begin
            if (inst_read_enable && inst_addr >= WORDS)
                $fatal(1, "Out-of-range ROM read");
            if (cmd_stalled && (exec_valid !== 1 || cmd !== saved_cmd))
                $fatal(1, "Command changed before acceptance");
            if (out_stalled && (out_valid !== 1 || out_token !== saved_out))
                $fatal(1, "Token changed before acceptance");
            cmd_stalled = exec_valid && !exec_ready;
            out_stalled = out_valid && !out_ready;
            saved_cmd = cmd;
            saved_out = out_token;
            if (outstanding && exec_valid)
                $fatal(1, "Reissued a command while a unit was busy");
            if (exec_ready && exec_valid) begin
                issued_count++;
                outstanding = 1;
            end
            if (exec_done) outstanding = 0;
            if (out_valid && out_ready) output_count++;
            if (fetch_buffer_full) begin
                full_cycles++;
                if (inst_read_enable) $fatal(1, "Fetched into a full buffer");
            end
            if (dut.redirect && dut.fetch_stage.rom_valid) flushed_reads++;
        end
    end

    task automatic start_job(input int length, limit, input bit host = 0);
        if (!start_ready || busy) $fatal(1, "Expected an idle controller");
        start_valid = 1;
        prompt_len = `LLAMA_COUNT_WIDTH'(length);
        max_new = `LLAMA_COUNT_WIDTH'(limit);
        sample_on_arm = host;
        @(negedge clk);
        start_valid = 0;
        prompt_len = 0;
        max_new = 0;
        sample_on_arm = !host;  // Configuration must have been latched.
    endtask

    task automatic send_prompt(input int id, delay_cycles = 0);
        while (!prompt_ready) begin
            if (exec_valid || sample_request || out_valid || done)
                $fatal(1, "Expected another prompt token");
            @(negedge clk);
        end
        repeat (delay_cycles) begin
            @(negedge clk);
            if (!prompt_ready || !busy || exec_valid || out_valid)
                $fatal(1, "Consumed a prompt before valid");
        end
        prompt_token = 9'(id);
        prompt_valid = 1;
        @(negedge clk);
        prompt_valid = 0;
        prompt_token = '1;
    endtask

    task automatic check_finish(input bit failed = 0);
        while (!done) begin
            if (exec_valid || sample_request || out_valid || prompt_ready)
                $fatal(1, "Unexpected work after end or fault");
            @(negedge clk);
        end
        if (error !== failed || busy || !start_ready)
            $fatal(1, "Unexpected completion: error=%b", error);
        @(negedge clk);
        if (done || error !== failed || exec_valid || out_valid || inst_read_enable)
            $fatal(1, "Incorrect idle status after completion");
    endtask

    task automatic take_output(input int id);
        while (!out_valid) begin
            if (done || exec_valid || sample_request || prompt_ready)
                $fatal(1, "Missing generated token %0d", id);
            @(negedge clk);
        end
        repeat (5) @(negedge clk);
        if (out_token !== 9'(id)) $fatal(1, "Wrong generated token");
        out_ready = 1;
        @(negedge clk);
        out_ready = 0;
    endtask

    // Reference addresses are accumulated from padded matrix sizes in export order.
    task automatic check_matrix(input int layer);
        int rows, cols, preceding;
        case (exec_b)
            8'h20: begin rows=512; cols=64;  preceding=0; end
            8'h22: begin rows=64;  cols=64;  preceding=0; end
            8'h23: begin rows=32;  cols=64;  preceding=4096; end
            8'h24: begin rows=32;  cols=64;  preceding=6144; end
            8'h25: begin rows=64;  cols=64;  preceding=8192; end
            8'h27: begin rows=172; cols=64;  preceding=12288; end
            8'h28: begin rows=172; cols=64;  preceding=12288+176*64; end
            8'h29: begin rows=64;  cols=172; preceding=12288+2*176*64; end
            default: $fatal(1, "Unknown matrix ID");
        endcase
        if (exec_b != 8'h20) preceding += 512*64 + layer*(12288 + 3*176*64);
        if (exec_m !== 16'd1 || exec_n !== 16'(rows) || exec_k !== 16'(cols) ||
            exec_b_base !== 32'(preceding))
            $fatal(1, "Wrong MATMUL descriptor at layer %0d PC %0d", layer, exec_pc);
    endtask

    task automatic tensor(input int pc, layer, pos, id, pick, input bit stalls);
        int wait_ready, latency;
        while (!exec_valid) begin
            if (done || error || sample_request || out_valid || prompt_ready)
                $fatal(1, "Missing tensor command at PC %0d", pc);
            @(negedge clk);
        end
        if ({exec_op,exec_d,exec_a,exec_b} !== EXPECTED[pc] || exec_pc !== 8'(pc) ||
            exec_layer !== 3'(layer) || exec_pos !== `LLAMA_POS_WIDTH'(pos) || exec_token !== 9'(id))
            $fatal(1, "Expected PC/layer/pos/id %0d/%0d/%0d/%0d, saw %0d/%0d/%0d/%0d",
                   pc, layer, pos, id, exec_pc, exec_layer, exec_pos, exec_token);
        if (exec_op == 3) check_matrix(layer);
        wait_ready = stalls ? ((pc == 0) ? 8 : (pc + layer + pos) % 4) : 0;
        latency = stalls ? (pc + layer + 2*pos) % 5 : 0;
        exec_done = 1;  // A pulse before acceptance must have no effect.
        repeat (wait_ready) @(negedge clk);
        exec_ready = 1;
        exec_done = latency == 0;
        exec_selected_token = 9'(pick);
        @(negedge clk);
        exec_ready = 0;
        exec_done = 0;
        if (latency > 0) begin
            repeat (latency - 1) @(negedge clk);
            exec_done = 1;
            @(negedge clk);
            exec_done = 0;
        end
        exec_selected_token = '0;
    endtask

    task automatic token_pass(input int pos, id, input bit classify, input int pick,
                              input bit host = 0, stalls = 0);
        tensor(0,0,pos,id,pick,stalls);
        for (int l=0; l<5; l++)
            for (int pc=1; pc<=18; pc++)
                tensor(pc,l,pos,id,pick,stalls);
        if (classify) begin
            tensor(20,4,pos,id,pick,stalls);
            tensor(21,4,pos,id,pick,stalls);
            if (host) begin
                while (!sample_request) begin
                    if (exec_valid || done || out_valid) $fatal(1, "Missing ARM SELECT");
                    @(negedge clk);
                end
                repeat (6) begin
                    @(negedge clk);
                    if (!sample_request || exec_valid || out_valid || done)
                        $fatal(1, "Advanced before the ARM sampler returned");
                end
                sample_token = 9'(pick);
                sample_valid = 1;
                @(negedge clk);
                sample_valid = 0;
                sample_token = '0;
            end else tensor(22,4,pos,id,pick,stalls);
        end
    endtask

    initial begin
        int before_outputs;
        repeat (2) @(negedge clk);
        for (int pc=0; pc<WORDS; pc++)
            if (imem.words[pc] !== EXPECTED[pc]) $fatal(1, "Wrong ROM word at %0d", pc);
        rst = 0;
        @(negedge clk);

        start_job(2,2);
        send_prompt(1,5);
        token_pass(0,1,0,0,0,1);
        send_prompt(511,4);
        token_pass(1,511,1,403,0,1);
        take_output(403);
        token_pass(2,403,1,407,0,1);
        take_output(407);
        check_finish();
        if (output_count != 2 || full_cycles == 0 || flushed_reads == 0)
            $fatal(1, "Expected two outputs, a full skid buffer and discarded branch fall-through");

        start_job(2,0);
        send_prompt(3);
        token_pass(0,3,0,0);
        send_prompt(25);
        token_pass(1,25,0,0);
        check_finish();

        start_job(1,7,1);
        send_prompt(1);
        token_pass(0,1,1,511,1,1);
        take_output(511);
        token_pass(1,511,1,1,1,1);  // stop ID before emission
        check_finish();

        before_outputs = output_count;
        start_job(`LLAMA_CONTEXT_LENGTH, `LLAMA_CONTEXT_LENGTH);
        for (int pos = 0; pos < `LLAMA_CONTEXT_LENGTH; pos++) begin
            send_prompt(511-pos);
            token_pass(pos, 511-pos, pos == `LLAMA_CONTEXT_LENGTH-1, 73);
        end
        take_output(73);
        check_finish();
        if (output_count != before_outputs+1) $fatal(1, "Wrong count at context limit");

        before_outputs = output_count;
        start_job(1, `LLAMA_CONTEXT_LENGTH);
        send_prompt(1);
        for (int pos = 0; pos < `LLAMA_CONTEXT_LENGTH; pos++) begin
            token_pass(pos, pos == 0 ? 1 : 73, 1, 73);
            take_output(73);
        end
        check_finish();
        if (output_count != before_outputs + `LLAMA_CONTEXT_LENGTH)
            $fatal(1, "Wrong output count for a full generation budget");

        start_job(0,1);
        check_finish(1);
        start_job(`LLAMA_CONTEXT_LENGTH+1,1);
        check_finish(1);

        start_job(1,2);
        send_prompt(123);
        while (!exec_valid) @(negedge clk);
        repeat (5) @(negedge clk);
        if (!fetch_buffer_full) $fatal(1, "Expected stalled fetch");
        exec_ready = 1;
        @(negedge clk);
        exec_ready = 0;
        rst = 1;  // cancel outstanding work and both prefetched instructions
        @(negedge clk);
        if (busy || exec_valid || out_valid || done || inst_read_enable || sample_request)
            $fatal(1, "Reset did not quiesce the controller");
        rst = 0;
        @(negedge clk);
        start_job(1,1);
        send_prompt(17);
        token_pass(0,17,1,1);
        check_finish();
        $display("PASS controller: %0d tensor issues, %0d full-buffer clocks, %0d prefetch flushes",
                 issued_count, full_cycles, flushed_reads);
        $finish;
    end

    initial begin
        #10000000;
        $fatal(1, "Controller timed out at PC %0d, layer %0d, pos %0d", exec_pc, exec_layer, exec_pos);
    end
endmodule
