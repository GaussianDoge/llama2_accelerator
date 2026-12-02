`timescale 1ns / 1ps
`include "stories260k_config.svh"

// AXI4-Lite slave wrapper around accelerator_top.sv for PYNQ-Z2 (Zynq-7020 M_AXI_GP0).
//
// Register map (32-bit word-aligned byte offsets):
//   0x00 CTRL         (W)     : [0] START (1-cycle pulse), [1] SAMPLE_ON_ARM,
//                               [2] SOFT_RST (1 = hold accelerator in reset)
//   0x04 CONFIG       (R/W)   : [7:0] prompt length low, [15:8] max new low
//                              [17:16] prompt length high, [19:18] max new high
//   0x08 STATUS       (R/W1C) : [0] BUSY, [1] DONE_STICKY (W1C), [2] ERROR,
//                               [3] START_READY, [4] PROMPT_READY,
//                               [5] OUT_VALID, [6] SAMPLE_REQUEST
//   0x0C PROMPT_TOKEN (W)     : [8:0] push next 9-bit prompt token ID
//   0x10 OUT_TOKEN    (R)     : [8:0] out_token, [31] out_valid
//                               (reading while out_valid==1 pops the token)
//   0x14 SAMPLE_TOKEN (W)     : [8:0] push ARM-sampled 9-bit token ID
//   0x18 LOGIT_ADDR   (R/W)   : [8:0] logit index 0..511 (triggers act_mem read)
//   0x1C LOGIT_DATA   (R)     : [31:0] signed Q16.16 logit at LOGIT_ADDR
module axi_lite_accel #(
    parameter int PROGRAM_WORDS     = 24,
    parameter PROG_INIT_FILE        = "isa/forward.mem",
    parameter WEIGHT_INIT_FILE      = "mem/weights_b_main.mem",
    parameter WEIGHT_TAIL_INIT_FILE = "mem/weights_b_tail.mem",
    parameter CONST_INIT_FILE       = "mem/consts_rom.mem",
    parameter int AXI_ADDR_WIDTH    = 6,
    parameter SWIGLU_LUT_FILE       = "src/swiglu_lut.mem"
) (
    input  logic                      s_axi_aclk,
    input  logic                      s_axi_aresetn,

    // AXI4-Lite Write Address Channel
    input  logic [AXI_ADDR_WIDTH-1:0] s_axi_awaddr,
    input  logic                      s_axi_awvalid,
    output logic                      s_axi_awready,

    // AXI4-Lite Write Data Channel
    input  logic [31:0]               s_axi_wdata,
    input  logic [3:0]                s_axi_wstrb,
    input  logic                      s_axi_wvalid,
    output logic                      s_axi_wready,

    // AXI4-Lite Write Response Channel
    output logic [1:0]                s_axi_bresp,
    output logic                      s_axi_bvalid,
    input  logic                      s_axi_bready,

    // AXI4-Lite Read Address Channel
    input  logic [AXI_ADDR_WIDTH-1:0] s_axi_araddr,
    input  logic                      s_axi_arvalid,
    output logic                      s_axi_arready,

    // AXI4-Lite Read Data Channel
    output logic [31:0]               s_axi_rdata,
    output logic [1:0]                s_axi_rresp,
    output logic                      s_axi_rvalid,
    input  logic                      s_axi_rready,

    // Extension command port for remaining non-MATMUL opcodes (remove once internal)
    output logic                      ext_exec_valid,
    input  logic                      ext_exec_ready,
    input  logic                      ext_exec_done,
    output logic [7:0]                ext_exec_pc,
    output logic [7:0]                ext_exec_op,
    output logic [7:0]                ext_exec_d,
    output logic [7:0]                ext_exec_a,
    output logic [7:0]                ext_exec_b,
    output logic [2:0]                ext_exec_layer,
    output logic [`LLAMA_POS_WIDTH-1:0] ext_exec_pos,
    output logic [8:0]                ext_exec_token,
    input  logic [8:0]                ext_exec_selected_token
);
    localparam logic [2:0] REG_CTRL         = 3'd0;  // 0x00
    localparam logic [2:0] REG_CONFIG       = 3'd1;  // 0x04
    localparam logic [2:0] REG_STATUS       = 3'd2;  // 0x08
    localparam logic [2:0] REG_PROMPT_TOKEN = 3'd3;  // 0x0C
    localparam logic [2:0] REG_OUT_TOKEN    = 3'd4;  // 0x10
    localparam logic [2:0] REG_SAMPLE_TOKEN = 3'd5;  // 0x14
    localparam logic [2:0] REG_LOGIT_ADDR   = 3'd6;  // 0x18
    localparam logic [2:0] REG_LOGIT_DATA   = 3'd7;  // 0x1C

    localparam logic [`LLAMA_ACT_AW-1:0] LOGITS_BASE_WORD = 768;

    // Accelerator control / status wires
    logic       soft_rst;
    wire        accel_rst = !s_axi_aresetn || soft_rst;

    logic       start_valid, start_ready;
    logic [`LLAMA_COUNT_WIDTH-1:0] prompt_len, max_new;
    logic       sample_on_arm;
    logic       prompt_ready, prompt_valid;
    logic [8:0] prompt_token;
    logic       out_valid, out_ready;
    logic [8:0] out_token;
    logic       busy, done, error, done_sticky;
    logic       sample_request, sample_valid;
    logic [8:0] sample_token;

    // Logit readback via accelerator_top's ext_act read port
    logic        logit_rd_en, logit_rd_d1;
    logic [8:0]  logit_addr_reg;
    logic [31:0] ext_act_read_data, logit_data_reg;

    // AXI4-Lite write-channel handshake (accept AW and W together)
    wire wr_fire = s_axi_awvalid && s_axi_wvalid && !s_axi_bvalid;
    assign s_axi_awready = wr_fire;
    assign s_axi_wready  = wr_fire;
    assign s_axi_bresp   = 2'b00;  // OKAY

    // AXI4-Lite read-channel handshake
    wire rd_fire = s_axi_arvalid && !s_axi_rvalid;
    assign s_axi_arready = rd_fire;
    assign s_axi_rresp   = 2'b00;  // OKAY

    wire [2:0] wr_reg = s_axi_awaddr[4:2];
    wire [2:0] rd_reg = s_axi_araddr[4:2];

    // Pop out_token atomically on a read of REG_OUT_TOKEN while out_valid is high
    assign out_ready = rd_fire && (rd_reg == REG_OUT_TOKEN) && out_valid;

    always_ff @(posedge s_axi_aclk) begin
        if (!s_axi_aresetn) begin
            s_axi_bvalid   <= 1'b0;
            s_axi_rvalid   <= 1'b0;
            s_axi_rdata    <= 32'd0;
            soft_rst       <= 1'b0;
            start_valid    <= 1'b0;
            sample_on_arm  <= 1'b0;
            prompt_len     <= `LLAMA_COUNT_WIDTH'(1);
            max_new        <= `LLAMA_COUNT_WIDTH'(8);
            prompt_valid   <= 1'b0;
            prompt_token   <= 9'd0;
            sample_valid   <= 1'b0;
            sample_token   <= 9'd0;
            done_sticky    <= 1'b0;
            logit_addr_reg <= 9'd0;
            logit_rd_en    <= 1'b0;
            logit_rd_d1    <= 1'b0;
            logit_data_reg <= 32'd0;
        end else begin
            // Default 1-cycle pulses
            start_valid  <= 1'b0;
            sample_valid <= 1'b0;
            logit_rd_en  <= 1'b0;

            // Capture 1-cycle synchronous read from act_mem
            logit_rd_d1 <= logit_rd_en;
            if (logit_rd_d1)
                logit_data_reg <= ext_act_read_data;

            // Clear pending prompt token once controller accepts it or on soft reset
            if (accel_rst || (prompt_valid && prompt_ready))
                prompt_valid <= 1'b0;

            // Latch done pulse until cleared
            if (accel_rst)
                done_sticky <= 1'b0;
            else if (done)
                done_sticky <= 1'b1;

            // AXI Write Response
            if (wr_fire)
                s_axi_bvalid <= 1'b1;
            else if (s_axi_bvalid && s_axi_bready)
                s_axi_bvalid <= 1'b0;

            // AXI Register Writes
            if (wr_fire) begin
                case (wr_reg)
                    REG_CTRL: begin
                        if (s_axi_wstrb[0]) begin
                            soft_rst      <= s_axi_wdata[2];
                            sample_on_arm <= s_axi_wdata[1];
                            if (s_axi_wdata[0] && !s_axi_wdata[2]) begin
                                start_valid <= 1'b1;
                                done_sticky <= 1'b0;
                            end
                        end
                    end
                    REG_CONFIG: begin
                        if (s_axi_wstrb[0]) prompt_len[7:0] <= s_axi_wdata[7:0];
                        if (s_axi_wstrb[1]) max_new[7:0] <= s_axi_wdata[15:8];
                        if (s_axi_wstrb[2]) begin
                            prompt_len[9:8] <= s_axi_wdata[17:16];
                            max_new[9:8] <= s_axi_wdata[19:18];
                        end
                    end
                    REG_STATUS: begin
                        if (s_axi_wstrb[0] && s_axi_wdata[1])
                            done_sticky <= 1'b0;
                    end
                    REG_PROMPT_TOKEN: begin
                        prompt_token <= s_axi_wdata[8:0];
                        prompt_valid <= 1'b1;
                    end
                    REG_SAMPLE_TOKEN: begin
                        sample_token <= s_axi_wdata[8:0];
                        sample_valid <= 1'b1;
                    end
                    REG_LOGIT_ADDR: begin
                        logit_addr_reg <= s_axi_wdata[8:0];
                        logit_rd_en    <= 1'b1;
                    end
                    default: ;
                endcase
            end

            // AXI Read Response
            if (rd_fire) begin
                s_axi_rvalid <= 1'b1;
                case (rd_reg)
                    REG_CTRL:         s_axi_rdata <= {29'd0, soft_rst, sample_on_arm, 1'b0};
                    REG_CONFIG:       s_axi_rdata <= {12'd0, max_new[9:8], prompt_len[9:8],
                                                      max_new[7:0], prompt_len[7:0]};
                    REG_STATUS:       s_axi_rdata <= {25'd0, sample_request, out_valid, prompt_ready,
                                                      start_ready, error, done_sticky, busy};
                    REG_OUT_TOKEN:    s_axi_rdata <= {out_valid, 22'd0, out_token};
                    REG_LOGIT_ADDR:   s_axi_rdata <= {23'd0, logit_addr_reg};
                    REG_LOGIT_DATA:   s_axi_rdata <= logit_data_reg;
                    default:          s_axi_rdata <= 32'd0;
                endcase
            end else if (s_axi_rvalid && s_axi_rready) begin
                s_axi_rvalid <= 1'b0;
            end
        end
    end

    accelerator_top #(
        .PROGRAM_WORDS         (PROGRAM_WORDS),
        .PROG_INIT_FILE        (PROG_INIT_FILE),
        .WEIGHT_INIT_FILE      (WEIGHT_INIT_FILE),
        .WEIGHT_TAIL_INIT_FILE (WEIGHT_TAIL_INIT_FILE),
        .CONST_INIT_FILE       (CONST_INIT_FILE),
        .SWIGLU_LUT_FILE       (SWIGLU_LUT_FILE)
    ) u_accel (
        .clk                     (s_axi_aclk),
        .rst                     (accel_rst),
        .start_valid             (start_valid),
        .start_ready             (start_ready),
        .prompt_len              (prompt_len),
        .max_new                 (max_new),
        .sample_on_arm           (sample_on_arm),
        .prompt_ready            (prompt_ready),
        .prompt_valid            (prompt_valid),
        .prompt_token            (prompt_token),
        .out_valid               (out_valid),
        .out_ready               (out_ready),
        .out_token               (out_token),
        .busy                    (busy),
        .done                    (done),
        .error                   (error),
        .sample_request          (sample_request),
        .sample_valid            (sample_valid),
        .sample_token            (sample_token),
        .ext_exec_valid          (ext_exec_valid),
        .ext_exec_ready          (ext_exec_ready),
        .ext_exec_done           (ext_exec_done),
        .ext_exec_pc             (ext_exec_pc),
        .ext_exec_op             (ext_exec_op),
        .ext_exec_d              (ext_exec_d),
        .ext_exec_a              (ext_exec_a),
        .ext_exec_b              (ext_exec_b),
        .ext_exec_layer          (ext_exec_layer),
        .ext_exec_pos            (ext_exec_pos),
        .ext_exec_token          (ext_exec_token),
        .ext_exec_selected_token (ext_exec_selected_token),
        .ext_act_read_enable     (logit_rd_en),
        .ext_act_read_addr       (LOGITS_BASE_WORD + `LLAMA_ACT_AW'(logit_addr_reg)),
        .ext_act_read_data       (ext_act_read_data),
        .ext_act_write_enable    (1'b0),
        .ext_act_write_addr      ('0),
        .ext_act_write_data      ('0),
        .ext_b_write_enable      (1'b0),
        .ext_b_write_addr        ('0),
        .ext_b_write_data        ('0),
        .ext_const_write_enable  (1'b0),
        .ext_const_write_addr    ('0),
        .ext_const_write_data    ('0)
    );
endmodule
