`include "stories260k_config.svh"

// Include in module scope. Addresses are 32-bit words in main_mem.act_mem.
function automatic logic [`LLAMA_ACT_AW-1:0] tensor_base_word(input logic [7:0] id);
    case (id)
        8'h01:   return 0;               // X
        8'h02:   return 64;              // NORM
        8'h03:   return 128;             // Q
        8'h04:   return 192;             // K
        8'h05:   return 224;             // V
        8'h06:   return `LLAMA_ATT_BASE;  // ATT
        8'h07:   return 256;             // CTX
        8'h08:   return 320;             // TMP
        8'h09:   return 384;             // GATE
        8'h0a:   return 560;             // UP
        8'h0b:   return 768;             // LOGITS
        default: return '0;
    endcase
endfunction
