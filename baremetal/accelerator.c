#include "accelerator.h"
#include "tokenizer.h"

#include "sleep.h"
#include "xil_io.h"

/* Address Editor assigns axi_lite_accel_bd_0 a 4 KiB segment here. */
#define ACCEL_BASE       0x40000000U

/* Byte offsets and bits from axi_lite_accel.sv. */
enum {
    REG_CTRL         = 0x00,
    REG_CONFIG       = 0x04,
    REG_STATUS       = 0x08,
    REG_PROMPT_TOKEN = 0x0c,
    REG_OUT_TOKEN    = 0x10,
    REG_SAMPLE_TOKEN = 0x14,
    REG_LOGIT_ADDR   = 0x18,
    REG_LOGIT_DATA   = 0x1c,
};

enum {
    CTRL_START         = 1U << 0,
    CTRL_SAMPLE_ON_ARM = 1U << 1,
    CTRL_SOFT_RESET    = 1U << 2,
    STATUS_DONE        = 1U << 1,
    STATUS_ERROR       = 1U << 2,
    STATUS_START_READY = 1U << 3,
    STATUS_PROMPT_READY = 1U << 4,
    STATUS_OUT_VALID   = 1U << 5,
    STATUS_SAMPLE      = 1U << 6,
    TOKEN_MASK         = 0x1ffU,
};

#define OUT_TOKEN_VALID  (1U << 31)

static uint32_t read_reg(unsigned offset)
{
    return Xil_In32(ACCEL_BASE + offset);
}

static void write_reg(unsigned offset, uint32_t value)
{
    Xil_Out32(ACCEL_BASE + offset, value);
}

const char *accelerator_init(void)
{
    /* Vitis initializes FCLK0 from the hardware platform before main(). */
    accelerator_reset();
    return NULL;
}

void accelerator_reset(void)
{
    write_reg(REG_CTRL, CTRL_SOFT_RESET);
    write_reg(REG_CTRL, 0);
}

static const char *wait_status(uint32_t mask, uint32_t *status)
{
    enum { POLL_DELAY_US = 50, POLL_ATTEMPTS = 200000 };

    for (unsigned attempt = 0; attempt < POLL_ATTEMPTS; attempt++) {
        *status = read_reg(REG_STATUS);
        if (*status & STATUS_ERROR) {
            return "Accelerator reported an error.";
        }
        if (*status & mask) {
            return NULL;
        }
        usleep(POLL_DELAY_US);
    }
    return "Timed out waiting for the accelerator.";
}

static uint16_t greedy_sample(void)
{
    uint16_t best_id = 0;
    int32_t best_score = INT32_MIN;

    for (uint16_t id = 0; id < TOKENIZER_VOCAB_SIZE; id++) {
        write_reg(REG_LOGIT_ADDR, id);
        /* The AXI readback gives the synchronous BRAM read time to settle. */
        (void)read_reg(REG_LOGIT_ADDR);
        int32_t score = (int32_t)read_reg(REG_LOGIT_DATA);
        if (score > best_score) {
            best_score = score;
            best_id = id;
        }
    }
    return best_id;
}

const char *accelerator_generate(const uint16_t *prompt, size_t count, unsigned max_new,
                                 void (*emit)(uint16_t, void *), void *context)
{
    if (count == 0 || count > ACCELERATOR_CONTEXT_LENGTH || max_new > ACCELERATOR_CONTEXT_LENGTH) {
        return "Invalid prompt length or output budget.";
    }

    uint32_t status;
    const char *error = wait_status(STATUS_START_READY, &status);
    if (error) {
        return error;
    }
    /* Low bytes hold the original counts, with the high bits in byte two. */
    uint32_t prompt_len = (uint32_t)count;
    uint32_t config = (prompt_len & 0xffU) | ((max_new & 0xffU) << 8);
    config |= ((prompt_len & 0x300U) << 8) | ((max_new & 0x300U) << 10);
    write_reg(REG_CONFIG, config);
    write_reg(REG_CTRL, CTRL_START | CTRL_SAMPLE_ON_ARM);

    for (size_t i = 0; i < count; i++) {
        error = wait_status(STATUS_PROMPT_READY, &status);
        if (error) {
            return error;
        }
        write_reg(REG_PROMPT_TOKEN, prompt[i]);
    }

    for (;;) {
        error = wait_status(STATUS_SAMPLE | STATUS_OUT_VALID | STATUS_DONE, &status);
        if (error) {
            return error;
        }
        if (status & STATUS_SAMPLE) {
            write_reg(REG_SAMPLE_TOKEN, greedy_sample());
        } else if (status & STATUS_OUT_VALID) {
            uint32_t token = read_reg(REG_OUT_TOKEN);
            if (!(token & OUT_TOKEN_VALID)) {
                return "Accelerator output was withdrawn before the AXI read.";
            }
            emit((uint16_t)(token & TOKEN_MASK), context);
        } else {
            write_reg(REG_STATUS, STATUS_DONE);
            return NULL;
        }
    }
}
