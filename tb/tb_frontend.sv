`timescale 1ns / 1ps
`include "stories260k_config.svh"

// The CPU model uses the same AXI registers as frontend.py on the ARM.
module tb_frontend;
    localparam int MAX_CONTEXT = `LLAMA_CONTEXT_LENGTH, VOCAB_SIZE = 512;
    localparam logic [8:0] BOS = 9'd1;
    localparam logic [5:0] CTRL         = 6'h00,
                           CONFIG       = 6'h04,
                           STATUS       = 6'h08,
                           PROMPT_TOKEN = 6'h0c,
                           OUT_TOKEN    = 6'h10,
                           SAMPLE_TOKEN = 6'h14,
                           LOGIT_ADDR   = 6'h18,
                           LOGIT_DATA   = 6'h1c;
    localparam int DONE = 1, ERROR = 2, START_READY = 3, PROMPT_READY = 4,
                   OUT_VALID = 5, SAMPLE_REQUEST = 6;

    logic s_axi_aclk = 0, s_axi_aresetn = 0;
    logic [5:0] s_axi_awaddr, s_axi_araddr;
    logic [31:0] s_axi_wdata, s_axi_rdata;
    wire [3:0] s_axi_wstrb = 4'hf;
    logic s_axi_awvalid = 0, s_axi_wvalid = 0, s_axi_arvalid = 0;
    logic s_axi_awready, s_axi_wready, s_axi_arready;
    logic s_axi_bvalid, s_axi_rvalid;
    wire s_axi_bready = 1, s_axi_rready = 1;
    logic [1:0] s_axi_bresp, s_axi_rresp;
    logic ext_exec_valid;
    logic [7:0] ext_exec_pc, ext_exec_op;

    // prompt.mem holds [prompt length, maximum new tokens, prompt IDs, padding].
    logic [`LLAMA_COUNT_WIDTH-1:0] prompt [0:MAX_CONTEXT+1];
    always #5 s_axi_aclk = ~s_axi_aclk;

    axi_lite_accel #(
        .PROG_INIT_FILE("forward.mem"),
        .WEIGHT_INIT_FILE("weights_b_main.mem"),
        .WEIGHT_TAIL_INIT_FILE("weights_b_tail.mem"),
        .CONST_INIT_FILE("consts_rom.mem"),
        .SWIGLU_LUT_FILE("swiglu_lut.mem")
    ) dut (
        .*,
        .ext_exec_ready(1'b0), .ext_exec_done(1'b0), .ext_exec_selected_token(9'd0),
        .ext_exec_d(), .ext_exec_a(), .ext_exec_b(), .ext_exec_layer(),
        .ext_exec_pos(), .ext_exec_token()
    );

    task automatic write_reg(input logic [5:0] address, input logic [31:0] value);
        s_axi_awaddr = address;
        s_axi_wdata = value;
        s_axi_awvalid = 1;
        s_axi_wvalid = 1;
        // This slave accepts the address and data together.
        do @(posedge s_axi_aclk); while (!s_axi_awready || !s_axi_wready);
        @(negedge s_axi_aclk);
        s_axi_awvalid = 0;
        s_axi_wvalid = 0;
        wait (s_axi_bvalid);
        if (s_axi_bresp !== 2'b00) $fatal(1, "AXI write failed at %h", address);
        @(negedge s_axi_aclk);
    endtask

    task automatic read_reg(input logic [5:0] address, output logic [31:0] value);
        s_axi_araddr = address;
        s_axi_arvalid = 1;
        do @(posedge s_axi_aclk); while (!s_axi_arready);
        @(negedge s_axi_aclk);
        s_axi_arvalid = 0;
        wait (s_axi_rvalid);
        if (s_axi_rresp !== 2'b00) $fatal(1, "AXI read failed at %h", address);
        value = s_axi_rdata;
        @(negedge s_axi_aclk);
    endtask

    task automatic read_status(output logic [31:0] status);
        read_reg(STATUS, status);
        if ($isunknown(status) || status[ERROR])
            $fatal(1, "Accelerator status %h", status);
    endtask

    task automatic wait_status(input int flag);
        logic [31:0] status;
        do read_status(status); while (!status[flag]);
    endtask

    // Signed Q16.16 logits have the same ordering as the decoded real values.
    task automatic sample_greedy(output logic [8:0] token);
        logic [31:0] logit;
        int highest = 32'sh80000000;
        token = '0;
        for (int id = 0; id < VOCAB_SIZE; id++) begin
            write_reg(LOGIT_ADDR, 32'(id));
            @(negedge s_axi_aclk);  // Wait for the activation memory readback.
            read_reg(LOGIT_DATA, logit);
            if ($isunknown(logit)) $fatal(1, "Unknown logit at index %0d", id);
            if ($signed(logit) > highest) begin
                highest = $signed(logit);
                token = 9'(id);
            end
        end
    endtask

    initial begin : cpu
        logic [31:0] status, data, config_word;
        logic [8:0] selected_token = '0;
        int prompt_len, max_new, context_limit, generated_file;
        int generated = 0;

        $readmemh("prompt.mem", prompt);
        prompt_len = int'(prompt[0]);
        max_new = int'(prompt[1]);
        if ($isunknown({prompt[0], prompt[1], prompt[2]}) ||
            prompt_len < 1 || prompt_len > MAX_CONTEXT || max_new > MAX_CONTEXT || prompt[2] != BOS)
            $fatal(1, "Invalid prompt.mem header or BOS token");
        generated_file = $fopen("generated.mem", "w");
        if (!generated_file) $fatal(1, "Could not open generated.mem");

        repeat (3) @(negedge s_axi_aclk);
        s_axi_aresetn = 1;
        wait_status(START_READY);
        write_reg(CONFIG, 32'h000a_0000);  // A prompt and output count of 512.
        read_reg(CONFIG, data);
        if (data !== 32'h000a_0000) $fatal(1, "AXI CONFIG lost the high count bits");
        config_word = {12'd0, max_new[9:8], prompt_len[9:8], max_new[7:0], prompt_len[7:0]};
        write_reg(CONFIG, config_word);
        write_reg(CTRL, 32'h3);  // Start with CPU sampling enabled.

        for (int i = 0; i < prompt_len; i++) begin
            wait_status(PROMPT_READY);
            write_reg(PROMPT_TOKEN, 32'(prompt[2 + i]));
        end

        do begin
            read_status(status);
            if (status[SAMPLE_REQUEST]) begin
                sample_greedy(selected_token);
                write_reg(SAMPLE_TOKEN, 32'(selected_token));
            end else if (status[OUT_VALID]) begin
                read_reg(OUT_TOKEN, data);
                if (data[31] !== 1'b1 || data[8:0] !== selected_token || selected_token == BOS)
                    $fatal(1, "Bad OUT_TOKEN %h for sampled ID %0d", data, selected_token);
                $fdisplay(generated_file, "%03h", data[8:0]);
                generated++;
            end
        end while (!status[DONE]);

        context_limit = MAX_CONTEXT - prompt_len + 1;
        if (generated > max_new || generated > context_limit ||
            (generated < max_new && generated < context_limit && selected_token != BOS))
            $fatal(1, "Unexpected output count %0d for MAX_NEW %0d", generated, max_new);
        $fclose(generated_file);
        $display("PASS tb_frontend (%0d prompt tokens, %0d generated tokens)", prompt_len, generated);
        $finish;
    end

    always @(posedge s_axi_aclk)
        if (s_axi_aresetn && ext_exec_valid)
            $fatal(1, "Unhandled accelerator operation %h at PC %0d", ext_exec_op, ext_exec_pc);

    initial begin
        #2_000_000_000;
        $fatal(1, "Timed out waiting for the accelerator");
    end
endmodule
