#include "accelerator.h"
#include "tokenizer.h"

#include "xil_printf.h"

#define MAX_NEW_TOKENS ACCELERATOR_CONTEXT_LENGTH

static char prompt[4096];
static uint16_t prompt_ids[sizeof(prompt) + 1];

static void uart_text(const char *text)
{
    for (; *text; text++) {
        if (*text == '\n') {
            outbyte('\r');
        }
        outbyte(*text);
    }
}

enum line_result { LINE_READY, LINE_TOO_LONG, LINE_EXIT };

static enum line_result read_prompt(void)
{
    static int skip_lf;
    size_t length = 0;
    unsigned excess = 0;

    for (;;) {
        unsigned char c = (unsigned char)inbyte();
        if (skip_lf) {
            skip_lf = 0;
            if (c == '\n') {
                continue;
            }
        }
        if (c == '\r' || c == '\n') {
            skip_lf = c == '\r';
            uart_text("\n");
            prompt[length] = '\0';
            return excess ? LINE_TOO_LONG : LINE_READY;
        }
        if (c == 4 && length == 0) {
            return LINE_EXIT;
        }
        if (c == '\b' || c == 127) {
            if (excess) {
                excess--;
            } else if (length) {
                do {
                    length--;
                } while (length && ((unsigned char)prompt[length] & 0xc0) == 0x80);
                uart_text("\b \b");
            }
        } else if (c >= 32 || c == '\t') {
            if (length + 1 < sizeof(prompt)) {
                prompt[length++] = (char)c;
                outbyte((char)c);
            } else {
                excess++;
            }
        }
    }
}

static void emit_token(uint16_t token, void *context)
{
    uint16_t *previous = context;
    char byte_piece[2];
    uart_text(tokenizer_decode(*previous, token, byte_piece));
    *previous = token;
}

int main(void)
{
    uart_text("\nStories260K FPGA demo\n");
    const char *error = accelerator_init();
    if (error) {
        uart_text(error);
        uart_text("\n");
        return 1;
    }

    uart_text("Type a prompt and press Enter. Ctrl-D exits.\n");
    for (;;) {
        uart_text("\n> ");
        enum line_result line = read_prompt();
        if (line == LINE_EXIT) {
            uart_text("\n");
            return 0;
        }
        if (line == LINE_TOO_LONG) {
            uart_text("Prompt is too long.\n");
            continue;
        }

        size_t count = tokenizer_encode(prompt, prompt_ids,
                                        sizeof(prompt_ids) / sizeof(prompt_ids[0]));
        if (count > ACCELERATOR_CONTEXT_LENGTH) {
            uart_text("Prompt exceeds the FPGA context length.\n");
            continue;
        }

        uint16_t previous = prompt_ids[count - 1];
        uart_text(prompt);
        error = accelerator_generate(prompt_ids, count, MAX_NEW_TOKENS, emit_token, &previous);
        uart_text("\n");
        if (error) {
            uart_text(error);
            uart_text("\n");
            accelerator_reset();
        }
    }
}
