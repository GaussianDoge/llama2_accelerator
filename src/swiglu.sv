`timescale 1ns / 1ps

// One Q16.16 lane of SiLU(gate) * up.
module swiglu #(
    parameter LUT_FILE = "src/swiglu_lut.mem"
) (
    input  logic clk, rst,
    input  logic in_valid,
    input  logic [31:0] gate, up,
    output logic out_valid,
    output logic [31:0] result
);
    `include "activation_quantize.svh"

    // SiLU(x) = max(x, 0) - |x|/(1 + exp(|x|)).
    // The Q30 correction table has intervals of 1/128 up to |x| = 32.
    (* rom_style = "block" *) logic [28:0] correction [0:4095];
    initial $readmemh(LUT_FILE, correction);

    logic [7:0] valid;
    logic [32:0] magnitude;
    logic [31:0] positive_gate, lookup_gate;
    logic [31:0] up_pipe [0:4];
    wire in_table = !(|magnitude[32:21]);
    wire [11:0] index = in_table ? magnitude[20:9] : '0;
    // Both the zero entry and the rounded endpoint at 32 are zero.
    wire [11:0] next_index = in_table ? index + 1'b1 : '0;

    logic [28:0] lower, upper;
    logic [8:0] lookup_fraction, fraction;
    // Adjacent Q30 entries differ by less than 2^22.
    logic signed [22:0] delta;
    logic signed [32:0] interpolated_delta;
    logic signed [54:0] base, delayed_base, gate_q39;

    logic signed [71:0] low_product;
    logic signed [70:0] high_product;
    logic signed [86:0] product;

    function automatic logic [31:0] round_result(input logic signed [86:0] value);
        logic signed [86:0] whole;
        logic round_up;
        whole = value >>> 39;
        round_up = value[38] && ((|value[37:0]) || whole[0]);
        if (whole >= 87'sd2147483647) return 32'h7fff_ffff;
        if (whole < -87'sd2147483648) return 32'h8000_0000;
        return whole[31:0] + 32'(round_up);
    endfunction

    assign out_valid = valid[7];
    always_ff @(posedge clk) begin
        if (rst) valid <= '0;
        else valid <= {valid[6:0], in_valid};
    end

    always_ff @(posedge clk) begin
        if (in_valid) begin
            magnitude <= activation_magnitude(gate);
            positive_gate <= gate[31] ? '0 : gate;
            up_pipe[0] <= up;
        end
        for (int i = 1; i <= 4; i++)
            if (valid[i-1]) up_pipe[i] <= up_pipe[i-1];

        if (valid[0]) begin
            lower <= correction[index];
            upper <= correction[next_index];
            lookup_fraction <= magnitude[8:0];
            lookup_gate <= positive_gate;
        end
        if (valid[1]) begin
            delta <= 23'($signed({1'b0, upper}) - $signed({1'b0, lower}));
            fraction <= lookup_fraction;
            base <= $signed({lookup_gate, 23'd0}) - $signed({17'd0, lower, 9'd0});
        end
        if (valid[2]) begin
            interpolated_delta <= delta * $signed({1'b0, fraction});
            delayed_base <= base;
        end
        if (valid[3]) gate_q39 <= delayed_base - 55'(interpolated_delta);
        if (valid[4]) begin
            low_product <= gate_q39 * $signed({1'b0, up_pipe[4][15:0]});
            high_product <= gate_q39 * $signed(up_pipe[4][31:16]);
        end
        if (valid[5]) product <= 87'(low_product) + (87'(high_product) <<< 16);
        if (valid[6]) result <= round_result(product);
    end
endmodule
