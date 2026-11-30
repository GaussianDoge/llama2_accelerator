// Include in module scope. Addresses are 32-bit words in main_mem.act_mem.
function automatic logic [10:0] tensor_base_word(input logic [7:0] id);
    case (id)
        8'h01:   return 11'd0;     // X
        8'h02:   return 11'd64;    // NORM
        8'h03:   return 11'd128;   // Q
        8'h04:   return 11'd192;   // K
        8'h05:   return 11'd224;   // V
        8'h06:   return 11'd1280;  // ATT
        8'h07:   return 11'd256;   // CTX
        8'h08:   return 11'd320;   // TMP
        8'h09:   return 11'd384;   // GATE
        8'h0a:   return 11'd560;   // UP
        8'h0b:   return 11'd768;   // LOGITS
        default: return '0;
    endcase
endfunction
