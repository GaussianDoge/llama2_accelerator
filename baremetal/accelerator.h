#ifndef DEMO_ACCELERATOR_H
#define DEMO_ACCELERATOR_H

#include <stddef.h>
#include <stdint.h>

enum { ACCELERATOR_CONTEXT_LENGTH = 512 };

/* Return NULL on success or a message to print on the UART. */
const char *accelerator_init(void);
void accelerator_reset(void);
const char *accelerator_generate(const uint16_t *prompt, size_t count, unsigned max_new,
                                 void (*emit)(uint16_t, void *), void *context);

#endif
