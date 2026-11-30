#include "accelerator.h"
#include "tokenizer.h"

#include "sleep.h"
#include "xil_io.h"
#include "xtime_l.h"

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
#define SLCR_LOCK        0xf8000004U
#define SLCR_UNLOCK      0xf8000008U
#define FPGA0_CLK_CTRL   0xf8000170U
#define FPGA_RST_CTRL    0xf8000240U
#define FCLK0_RESET      1U
#define FCLK0_CONFIG     0x03f03f30U
#define FCLK0_100MHZ     0x00200500U
#define FCLK0_50MHZ      0x00200a00U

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
    uint32_t clock = Xil_In32(FPGA0_CLK_CTRL);
    uint32_t config = clock & FCLK0_CONFIG;
    if (config != FCLK0_100MHZ && config != FCLK0_50MHZ) {
        return "Unexpected FCLK0 configuration. Initialize PS7 from the demo XSA.";
    }

    /* This routed build meets timing at 50 MHz. Hold PL in reset while
     * doubling the first FCLK0 divider from the exported PS7 settings. */
    uint32_t resets = Xil_In32(FPGA_RST_CTRL);
    Xil_Out32(SLCR_UNLOCK, 0xdf0dU);
    Xil_Out32(FPGA_RST_CTRL, resets | FCLK0_RESET);
    usleep(1);
    Xil_Out32(FPGA0_CLK_CTRL, (clock & ~FCLK0_CONFIG) | FCLK0_50MHZ);
    uint32_t actual = Xil_In32(FPGA0_CLK_CTRL) & FCLK0_CONFIG;
    Xil_Out32(FPGA_RST_CTRL, resets & ~FCLK0_RESET);
    Xil_Out32(SLCR_LOCK, 0x767bU);
    if (actual != FCLK0_50MHZ) {
        return "Could not set the 50 MHz demo clock.";
    }

    usleep(10);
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
    XTime start, now;
    XTime_GetTime(&start);
    do {
        *status = read_reg(REG_STATUS);
        if (*status & STATUS_ERROR) {
            return "Accelerator reported an error.";
        }
        if (*status & mask) {
            return NULL;
        }
        XTime_GetTime(&now);
    } while (now - start < (XTime)COUNTS_PER_SECOND * 10);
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
    if (count == 0 || count > ACCELERATOR_CONTEXT_LENGTH || max_new > 127) {
        return "Invalid prompt length or output budget.";
    }

    uint32_t status;
    const char *error = wait_status(STATUS_START_READY, &status);
    if (error) {
        return error;
    }
    write_reg(REG_CONFIG, (max_new << 8) | (uint32_t)count);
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
