#include "accelerator.h"
#include "tokenizer.h"

#include "xil_printf.h"
#include "xiltimer.h"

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

struct generation_output {
    uint16_t previous;
    unsigned count;
};

static void emit_token(uint16_t token, void *context)
{
    struct generation_output *output = context;
    char byte_piece[2];
    uart_text(tokenizer_decode(output->previous, token, byte_piece));
    output->previous = token;
    output->count++;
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

        struct generation_output output = { .previous = prompt_ids[count - 1] };
        XTime start, end;
        uart_text(prompt);
        XTime_GetTime(&start);
        error = accelerator_generate(prompt_ids, count, MAX_NEW_TOKENS, emit_token, &output);
        XTime_GetTime(&end);
        uart_text("\n");
        if (error) {
            uart_text(error);
            uart_text("\n");
            accelerator_reset();
            continue;
        }

        // Time the full accelerator run, including prompt prefill and streamed output.
        XTime elapsed = end - start;
        uint64_t scaled_count = (uint64_t)output.count * (COUNTS_PER_SECOND) * 100;
        uint64_t rate_hundredths = elapsed ? (scaled_count + elapsed / 2) / elapsed : 0;
        xil_printf("%d.%02d tokens/s (%d generated)\r\n",
                   (int)(rate_hundredths / 100), (int)(rate_hundredths % 100), (int)output.count);
    }
}
