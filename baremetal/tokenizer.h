#ifndef DEMO_TOKENIZER_H
#define DEMO_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

enum { TOKENIZER_BOS = 1, TOKENIZER_VOCAB_SIZE = 512 };

/* The work buffer must hold the prompt byte count plus two token IDs. */
size_t tokenizer_encode(const char *prompt, uint16_t *tokens, size_t capacity);
const char *tokenizer_decode(uint16_t previous, uint16_t token, char byte_piece[2]);

#endif
