`timescale 1ns / 1ps

// MATMUL execution wrapper (ISA opcode 0x03).
//
// Bridges controller.sv's exec_* command port to main_mem.sv and matmul.sv:
//   1. SCAN_MAX  : Scans K signed Q16.16 elements of tensor A in act_mem and
//                  picks the smallest shift s >= 0 with max(|raw|) <= 127 * 2^s.
//   2. PACK_A    : Quantizes each element via round-to-nearest-even(raw / 2^s)
//                  into signed INT8 and packs tile row 0 into a_mem (zeroing
//                  spare rows and trailing edge lanes).
//   3. RUN_MM    : Issues (m=1, n, k, a_base=0, b_base=exec_b_base, c_base=0)
//                  to matmul.sv and waits for completion.
//   4. SCALE_OUT : Reads INT32 accumulators from c_mem and uint16 row scales
//                  from const_mem, computes round-to-nearest-even(
//                  acc[n] * scale_word[n] * 2^(s - F)) with saturation to
//                  signed INT32, and writes tensor D back to act_mem.
//   5. Pulses exec_done on the cycle after the final output write commits.
module matmul_exec #(
    parameter int ACT_AW   = 11,
    parameter int A_AW     = 5,
    parameter int C_AW     = 9,
    parameter int CONST_AW = 13
) (
    input  logic clk,
    input  logic rst,  // active-high synchronous reset

    // Controller exec_* handshake (gated to OP == 8'h03 by top-level dispatcher)
    input  logic        exec_valid,
    output logic        exec_ready,
    output logic        exec_done,
    input  logic [7:0]  exec_d,
    input  logic [7:0]  exec_a,
    input  logic [7:0]  exec_b,
    input  logic [2:0]  exec_layer,
    input  logic [15:0] exec_m,
    input  logic [15:0] exec_n,
    input  logic [15:0] exec_k,
    input  logic [31:0] exec_b_base,

    // Shared matmul.sv command port
    output logic        mm_valid,
    input  logic        mm_ready,
    input  logic        mm_done,
    output logic [31:0] mm_a_base,
    output logic [31:0] mm_b_base,
    output logic [31:0] mm_c_base,
    output logic [15:0] mm_m,
    output logic [15:0] mm_n,
    output logic [15:0] mm_k,

    // main_mem.sv activation scratchpad (1-cycle read latency)
    output logic              act_read_enable,
    output logic [ACT_AW-1:0] act_read_addr,
    input  logic [31:0]       act_read_data,
    output logic              act_write_enable,
    output logic [ACT_AW-1:0] act_write_addr,
    output logic [31:0]       act_write_data,

    // main_mem.sv activation tile bank A write port
    output logic            a_write_enable,
    output logic [A_AW-1:0] a_write_addr,
    output logic [511:0]    a_write_data,

    // main_mem.sv INT32 accumulator bank C read port (1-cycle read latency)
    output logic            c_read_enable,
    output logic [C_AW-1:0] c_read_addr,
    input  logic [31:0]     c_read_data,

    // main_mem.sv row-scale constants read port (1-cycle read latency)
    output logic                const_read_enable,
    output logic [CONST_AW-1:0] const_read_addr,
    input  logic [15:0]         const_read_data
);
    typedef enum logic [2:0] {
        IDLE,
        SCAN_MAX,
        PACK_A,
        RUN_MM,
        SCALE_OUT
    } state_t;
    state_t state;

    // Latched command parameters
    logic [ACT_AW-1:0]   a_word_base, d_word_base;
    logic [CONST_AW-1:0] scale_base;
    logic [4:0]          frac_bits;
    logic [15:0]         m_reg, n_reg, k_reg;
    logic [31:0]         b_base_reg;

    // Scan / pack / scale counters and pipeline state
    logic [15:0] rd_idx, proc_idx;
    logic        rd_valid;
    logic [32:0] max_abs;
    logic [4:0]  act_shift;

    logic [511:0]    tile_word;
    logic [A_AW-1:0] tile_idx;
    logic            mm_issued;

    logic               mul_valid;
    logic signed [63:0] prod_reg;
    logic [15:0]        wr_idx;

    `include "tensor_base.svh"

    // (layer, weight matrix ID) -> {const_mem word base, fraction_bits F}
    // F values match weights_export/int8.json for Stories260K.
    function automatic logic [CONST_AW+4:0] weight_scale_desc(
        input logic [2:0] layer,
        input logic [7:0] wid
    );
        logic [CONST_AW-1:0] base;
        logic [4:0]          f;
        logic [CONST_AW-1:0] layer_off;
        layer_off = CONST_AW'(13'd512) + CONST_AW'(layer) * CONST_AW'(13'd600);

        case (wid)
            8'h20: begin base = CONST_AW'(13'd0);            f = 5'd22; end // EMB
            8'h22: begin base = layer_off + CONST_AW'(0);    f = 5'd22; end // WQ
            8'h23: begin base = layer_off + CONST_AW'(64);   f = (layer == 3'd2) ? 5'd23 : 5'd22; end // WK
            8'h24: begin base = layer_off + CONST_AW'(96);   f = (layer == 3'd1) ? 5'd25 : 5'd24; end // WV
            8'h25: begin base = layer_off + CONST_AW'(128);  f = (layer == 3'd0 || layer == 3'd4) ? 5'd23 : 5'd24; end // WO
            8'h27: begin base = layer_off + CONST_AW'(192);  f = 5'd23; end // W1
            8'h28: begin base = layer_off + CONST_AW'(364);  f = 5'd23; end // W3
            8'h29: begin base = layer_off + CONST_AW'(536);  f = 5'd23; end // W2
            default: begin base = '0; f = 5'd22; end
        endcase
        return {base, f};
    endfunction

    // Smallest integer s in 0..25 such that peak <= 127 * 2^s (0 for zero vector).
    function automatic logic [4:0] calc_act_shift(input logic [32:0] peak);
        logic [4:0] s;
        s = 5'd25;
        for (int i = 25; i >= 0; i--) begin
            if (peak <= (33'd127 << i))
                s = 5'(i);
        end
        return s;
    endfunction

    // Signed Q16.16 -> signed INT8 via round-to-nearest-even(raw / 2^s) + saturate.
    function automatic logic [7:0] quantize_act(
        input logic [31:0] raw_bits,
        input logic [4:0]  s
    );
        logic signed [32:0] raw_ext, q_floor, rounded;
        logic [32:0]        mask, rem, half;
        logic               round_up;

        raw_ext = $signed({raw_bits[31], raw_bits});
        if (s == 5'd0) begin
            rounded = raw_ext;
        end else begin
            q_floor  = raw_ext >>> s;
            mask     = (33'd1 << s) - 33'd1;
            rem      = raw_ext & mask;
            half     = 33'd1 << (s - 5'd1);
            round_up = (rem > half) || ((rem == half) && q_floor[0]);
            rounded  = q_floor + (round_up ? 33'sd1 : 33'sd0);
        end

        if (rounded > 33'sd127)
            return 8'h7f;
        else if (rounded < -33'sd128)
            return 8'h80;
        else
            return rounded[7:0];
    endfunction

    // Signed accumulator * unsigned row scale * 2^(s - F) with round-to-nearest-even
    // and saturation to signed INT32 (Q16.16).
    function automatic logic [31:0] rescale_acc(
        input logic signed [63:0] prod,
        input logic [4:0]         s,
        input logic [4:0]         f
    );
        logic [4:0]         shift_amt;
        logic signed [63:0] q_floor, shifted;
        logic [63:0]        mask, rem, half;
        logic               round_up;

        if (s >= f) begin
            shift_amt = s - f;
            shifted   = prod <<< shift_amt;
        end else begin
            shift_amt = f - s;
            q_floor   = prod >>> shift_amt;
            mask      = (64'd1 << shift_amt) - 64'd1;
            rem       = prod & mask;
            half      = 64'd1 << (shift_amt - 5'd1);
            round_up  = (rem > half) || ((rem == half) && q_floor[0]);
            shifted   = q_floor + (round_up ? 64'sd1 : 64'sd0);
        end

        if (shifted > 64'sd2147483647)
            return 32'h7fff_ffff;
        else if (shifted < -64'sd2147483648)
            return 32'h8000_0000;
        else
            return shifted[31:0];
    endfunction

    // Combinational helpers for active phases
    wire scan_rd_en  = (state == SCAN_MAX)  && (rd_idx < k_reg);
    wire pack_rd_en  = (state == PACK_A)    && (rd_idx < k_reg);
    wire scale_rd_en = (state == SCALE_OUT) && (rd_idx < n_reg);

    wire [32:0] abs_val  = act_read_data[31]
                         ? (33'd0 - {1'b1, act_read_data})
                         : {1'b0, act_read_data};
    wire [32:0] next_max = (abs_val > max_abs) ? abs_val : max_abs;

    wire [2:0]  pack_lane   = proc_idx[2:0];
    wire        pack_last_k = (proc_idx == k_reg - 16'd1);
    wire        tile_commit = (pack_lane == 3'd7) || pack_last_k;
    wire [7:0]  pack_q      = quantize_act(act_read_data, act_shift);

    logic [511:0] next_tile_word;
    always_comb begin
        next_tile_word = (pack_lane == 3'd0) ? 512'd0 : tile_word;
        next_tile_word[8*pack_lane +: 8] = pack_q;
    end

    // Top-level handshakes & memory ports
    assign exec_ready        = !rst && (state == IDLE);

    assign act_read_enable   = !rst && (scan_rd_en || pack_rd_en);
    assign act_read_addr     = a_word_base + ACT_AW'(rd_idx);

    assign a_write_enable    = !rst && (state == PACK_A) && rd_valid && tile_commit;
    assign a_write_addr      = tile_idx;
    assign a_write_data      = next_tile_word;

    assign mm_valid          = !rst && (state == RUN_MM) && !mm_issued;
    assign mm_a_base         = 32'd0;
    assign mm_b_base         = b_base_reg;
    assign mm_c_base         = 32'd0;
    assign mm_m              = m_reg;
    assign mm_n              = n_reg;
    assign mm_k              = k_reg;

    assign c_read_enable     = !rst && scale_rd_en;
    assign c_read_addr       = rd_idx[C_AW-1:0];

    assign const_read_enable = !rst && scale_rd_en;
    assign const_read_addr   = scale_base + CONST_AW'(rd_idx);

    assign act_write_enable  = !rst && (state == SCALE_OUT) && mul_valid;
    assign act_write_addr    = d_word_base + ACT_AW'(wr_idx);
    assign act_write_data    = rescale_acc(prod_reg, act_shift, frac_bits);

    wire [CONST_AW+4:0] init_scale_desc = weight_scale_desc(exec_layer, exec_b);

    always_ff @(posedge clk) begin
        if (rst) begin
            state       <= IDLE;
            exec_done   <= 1'b0;
            rd_idx      <= '0;
            proc_idx    <= '0;
            rd_valid    <= 1'b0;
            max_abs     <= '0;
            act_shift   <= '0;
            tile_word   <= '0;
            tile_idx    <= '0;
            mm_issued   <= 1'b0;
            mul_valid   <= 1'b0;
            prod_reg    <= '0;
            wr_idx      <= '0;
            a_word_base <= '0;
            d_word_base <= '0;
            scale_base  <= '0;
            frac_bits   <= '0;
            m_reg       <= '0;
            n_reg       <= '0;
            k_reg       <= '0;
            b_base_reg  <= '0;
        end else begin
            exec_done <= 1'b0;

            case (state)
                IDLE: if (exec_valid) begin
                    if (exec_m == 16'd0 || exec_n == 16'd0 || exec_k == 16'd0) begin
                        exec_done <= 1'b1;
                    end else begin
                        a_word_base             <= tensor_base_word(exec_a);
                        d_word_base             <= tensor_base_word(exec_d);
                        {scale_base, frac_bits} <= init_scale_desc;
                        m_reg                   <= exec_m;
                        n_reg                   <= exec_n;
                        k_reg                   <= exec_k;
                        b_base_reg              <= exec_b_base;
                        rd_idx                  <= '0;
                        proc_idx                <= '0;
                        rd_valid                <= 1'b0;
                        max_abs                 <= '0;
                        state                   <= SCAN_MAX;
                    end
                end

                SCAN_MAX: begin
                    rd_valid <= scan_rd_en;
                    if (scan_rd_en)
                        rd_idx <= rd_idx + 16'd1;

                    if (rd_valid) begin
                        max_abs <= next_max;
                        if (proc_idx == k_reg - 16'd1) begin
                            act_shift <= calc_act_shift(next_max);
                            rd_idx    <= '0;
                            proc_idx  <= '0;
                            rd_valid  <= 1'b0;
                            tile_word <= '0;
                            tile_idx  <= '0;
                            state     <= PACK_A;
                        end else begin
                            proc_idx <= proc_idx + 16'd1;
                        end
                    end
                end

                PACK_A: begin
                    rd_valid <= pack_rd_en;
                    if (pack_rd_en)
                        rd_idx <= rd_idx + 16'd1;

                    if (rd_valid) begin
                        if (tile_commit) begin
                            tile_word <= '0;
                            tile_idx  <= tile_idx + 1'b1;
                        end else begin
                            tile_word <= next_tile_word;
                        end

                        if (pack_last_k) begin
                            rd_valid  <= 1'b0;
                            mm_issued <= 1'b0;
                            state     <= RUN_MM;
                        end else begin
                            proc_idx <= proc_idx + 16'd1;
                        end
                    end
                end

                RUN_MM: begin
                    if (mm_valid && mm_ready)
                        mm_issued <= 1'b1;
                    if ((mm_issued || (mm_valid && mm_ready)) && mm_done) begin
                        rd_idx    <= '0;
                        rd_valid  <= 1'b0;
                        mul_valid <= 1'b0;
                        wr_idx    <= '0;
                        state     <= SCALE_OUT;
                    end
                end

                SCALE_OUT: begin
                    rd_valid <= scale_rd_en;
                    if (scale_rd_en)
                        rd_idx <= rd_idx + 16'd1;

                    mul_valid <= rd_valid;
                    if (rd_valid)
                        prod_reg <= $signed(c_read_data) * $signed({1'b0, const_read_data});

                    if (mul_valid) begin
                        if (wr_idx == n_reg - 16'd1) begin
                            exec_done <= 1'b1;
                            mul_valid <= 1'b0;
                            state     <= IDLE;
                        end else begin
                            wr_idx <= wr_idx + 16'd1;
                        end
                    end
                end

                default: state <= IDLE;
            endcase
        end
    end
endmodule
