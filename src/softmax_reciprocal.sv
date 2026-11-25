module softmax_reciprocal #(
    parameter int SUM_WIDTH = 27
) (
    input  logic clk,
    input  logic rst,
    input  logic start,
    // Available on the clock after start and held through done.
    input  logic [SUM_WIDTH-1:0] denominator,
    output logic done,
    // The rounded value is finalized on the rising edge with done high.
    output logic [20:0] value
);
    logic [SUM_WIDTH-1:0] remainder;
    logic [SUM_WIDTH:0] difference;
    logic quotient_bit;
    logic [4:0] steps_left;

    // A nonnegative difference means the denominator fits in the remainder.
    assign difference = {1'b0, remainder} - {1'b0, denominator};
    assign quotient_bit = !difference[SUM_WIDTH];
    assign done = steps_left == 5'd1;

    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            remainder <= '0;
            steps_left <= '0;
            value <= '0;
        end else if (start) begin
            remainder <= SUM_WIDTH'(21'd1048576);
            steps_left <= 5'd22;
            value <= '0;
        end else if (steps_left != '0) begin
            steps_left <= steps_left - 1'b1;
            if (done) begin
                value <= value + 21'(quotient_bit);
            end else begin
                // Shift in the integer bit followed by 20 fractional bits.
                value <= {value[19:0], quotient_bit};
                remainder <= (quotient_bit ? difference[SUM_WIDTH-1:0] : remainder) << 1;
            end
        end
    end
endmodule
