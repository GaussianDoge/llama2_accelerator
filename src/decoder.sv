`timescale 1ns / 1ps

module decoder (
    input  logic clk, rst, flush,
    input  logic in_valid,
    output logic in_ready,
    input  logic [7:0] in_pc,
    input  logic [31:0] in_inst,

    output logic out_valid,
    input  logic out_ready,
    output logic [7:0] exec_pc, exec_op, exec_d, exec_a, exec_b,
    input  logic [18:0] layer_base,
    output logic [15:0] exec_m, exec_n, exec_k,
    output logic [31:0] exec_b_base
);
    // Hold this instruction until execute retires it. A new word can enter
    // on the same edge that the current word retires.
    assign in_ready = !out_valid || out_ready;
    always_ff @(posedge clk) begin
        if (rst || flush) begin
            out_valid <= 1'b0;
        end else if (in_ready) begin
            out_valid <= in_valid;
            if (in_valid) begin
                exec_pc <= in_pc;
                {exec_op, exec_d, exec_a, exec_b} <= in_inst;
            end
        end
    end

    // MATMUL shapes and byte offsets in the tiled B bank.
    localparam logic [7:0] EMB=8'h20, WQ=8'h22, WK=8'h23, WV=8'h24,
                           WO=8'h25, W1=8'h27, W3=8'h28, W2=8'h29;
    logic [15:0] weight_offset;
    assign exec_m = 16'd1;
    always_comb begin
        case (exec_b)
            EMB: {exec_n, exec_k, weight_offset} = {16'd512, 16'd64,  16'h0000};
            WQ:  {exec_n, exec_k, weight_offset} = {16'd64,  16'd64,  16'h0000};
            WK:  {exec_n, exec_k, weight_offset} = {16'd32,  16'd64,  16'h1000};
            WV:  {exec_n, exec_k, weight_offset} = {16'd32,  16'd64,  16'h1800};
            WO:  {exec_n, exec_k, weight_offset} = {16'd64,  16'd64,  16'h2000};
            W1:  {exec_n, exec_k, weight_offset} = {16'd172, 16'd64,  16'h3000};
            W3:  {exec_n, exec_k, weight_offset} = {16'd172, 16'd64,  16'h5c00};
            W2:  {exec_n, exec_k, weight_offset} = {16'd64,  16'd172, 16'h8800};
            default: {exec_n, exec_k, weight_offset} = '0;
        endcase
    end
    assign exec_b_base = exec_b == EMB ? 32'd0 : 32'(layer_base) + 32'(weight_offset);
endmodule
