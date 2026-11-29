`timescale 1ns / 1ps

module execute (
    input  logic clk, rst,
    input  logic instr_valid,
    input  logic [7:0] op, a, b,
    output logic retire,

    input  logic more_layers, more_prompt, want_output, arm_sampling,
    output logic advance_layer, commit_token, redirect,
    output logic [7:0] redirect_pc,

    output logic exec_valid,
    input  logic exec_ready, exec_done,
    input  logic [8:0] exec_selected_token,
    output logic sample_request,
    input  logic sample_valid,
    input  logic [8:0] sample_token,
    output logic out_valid,
    input  logic out_ready,
    output logic [8:0] out_token
);
    localparam logic [7:0] LAYER_NEXT=8'h0b, SELECT_ID=8'h0c, END_TOKEN=8'hff;
    wire layer_next = instr_valid && op == LAYER_NEXT;
    wire select_id = instr_valid && op == SELECT_ID;
    wire end_token = instr_valid && op == END_TOKEN;

    // Issue each tensor command once. A unit can finish on its acceptance edge.
    logic issued;
    assign sample_request = select_id && arm_sampling;
    assign exec_valid = instr_valid && !issued && !layer_next && !end_token && !sample_request;
    wire issue = exec_valid && exec_ready;
    wire unit_done = (issue || issued) && exec_done;
    assign retire = unit_done || (sample_request && sample_valid) || layer_next || commit_token;

    always_ff @(posedge clk) begin
        if (rst || retire) issued <= 1'b0;
        else if (issue) issued <= 1'b1;
    end

    always_ff @(posedge clk) begin
        if (!rst && select_id && retire)
            out_token <= arm_sampling ? sample_token : exec_selected_token;
    end

    assign out_valid = end_token && !more_prompt && want_output && out_token != 9'd1;
    assign commit_token = end_token && (!out_valid || out_ready);
    assign advance_layer = layer_next && more_layers;
    assign redirect = (layer_next && (more_layers || more_prompt || !want_output)) || commit_token;
    assign redirect_pc = commit_token ? 8'd0 : (more_layers ? a : b);
endmodule
