`timescale 1ps/1ps

module rmsnorm_layer #(
    parameter int PRECISION = 8
) (
    input logic clk,
    input logic rst,
    input logic [31:0] ss,
    input logic [31:0] size,
    input logic [63:0][PRECISION-1:0] weights,
    input logic [63:0][PRECISION-1:0] xb,
    output logic [63:0][PRECISION-1:0] out,
    output logic done
);

    logic [2:0] count;
    localparam logic[31:0] epsilon = 32'h0000_00A8;
    assign done = count == 3'b111;

    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            out <= '0;
            count <= '0;
        end else begin
            out[8*count]   <= 1(ss/size + epsilon) * xb[8*count]   * weights[8*count];
            out[8*count+1] <= 1(ss/size + epsilon) * xb[8*count+1] * weights[8*count+1];
            out[8*count+2] <= 1(ss/size + epsilon) * xb[8*count+2] * weights[8*count+2];
            out[8*count+3] <= 1(ss/size + epsilon) * xb[8*count+3] * weights[8*count+3];
            out[8*count+4] <= 1(ss/size + epsilon) * xb[8*count+4] * weights[8*count+4];
            out[8*count+5] <= 1(ss/size + epsilon) * xb[8*count+5] * weights[8*count+5];
            out[8*count+6] <= 1(ss/size + epsilon) * xb[8*count+6] * weights[8*count+6];
            out[8*count+7] <= 1(ss/size + epsilon) * xb[8*count+7] * weights[8*count+7];
            
            if (count < 3'b111) begin
                count <= count + 1;
            end else begin
                count <= 1'b000;
            end
        end
    end

endmodule
