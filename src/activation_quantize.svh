// Include in module scope for the signed Q16.16 to INT8 packing rule.
function automatic logic [32:0] activation_magnitude(input logic [31:0] raw_bits);
    logic [32:0] extended;
    extended = {raw_bits[31], raw_bits};
    return raw_bits[31] ? (33'd0 - extended) : extended;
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

// Round to nearest with ties to even, then saturate to signed INT8.
function automatic logic [7:0] quantize_act(
    input logic [31:0] raw_bits,
    input logic [4:0]  s
);
    logic signed [32:0] q_floor;
    logic [31:0] discarded;
    logic round_up;

    q_floor = $signed({raw_bits[31], raw_bits}) >>> s;
    // Left-align the discarded bits. The top bit represents exactly one half.
    discarded = raw_bits << (6'd32 - {1'b0, s});
    round_up = discarded[31] && ((|discarded[30:0]) || q_floor[0]);

    // Rounding only adds one. Outside this range the saturated byte is fixed.
    if (q_floor >= 33'sd127)
        return 8'h7f;
    else if (q_floor < -33'sd128)
        return 8'h80;
    else
        return q_floor[7:0] + 8'(round_up);
endfunction
