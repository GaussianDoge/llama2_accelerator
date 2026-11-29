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
    logic [31:0] denom;
    assign denom = (size != 32'd0) ? ((ss / size) + epsilon) : epsilon;

    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            out <= '0;
            count <= '0;
            done <= 1'b0;
        end else begin
            for (int i = 0; i < 8; i++) begin
                out[8*count + i] <= (xb[8*count + i] * weights[8*count + i]) / denom;
            end
            
            if (count < 3'b111) begin
                count <= count + 3'd1;
                done <= 1'b0;
            end else begin
                count <= 3'b000;
                done <= 1'b1;
            end
        end
    end

endmodule
