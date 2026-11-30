#include "tokenizer.h"

#include <string.h>

struct token_piece {
    const char *text;
    float score;
};

#include "tokenizer_data.h"

static int find_piece(const char *text)
{
    size_t first = 0;
    size_t end = TOKENIZER_VOCAB_SIZE;

    while (first < end) {
        size_t middle = first + (end - first) / 2;
        uint16_t id = sorted_ids[middle];
        int order = strcmp(text, vocabulary[id].text);
        if (order == 0) {
            return id;
        }
        if (order < 0) {
            end = middle;
        } else {
            first = middle + 1;
        }
    }
    return -1;
}

size_t tokenizer_encode(const char *prompt, uint16_t *tokens, size_t capacity)
{
    if (strlen(prompt) + 2 > capacity) {
        return 0;
    }
    size_t count = 0;
    tokens[count++] = TOKENIZER_BOS;
    if (*prompt) {
        tokens[count++] = (uint16_t)find_piece(" ");
    }

    const unsigned char *input = (const unsigned char *)prompt;
    while (*input) {
        /* Look up one UTF-8 character, then fall back to byte tokens. */
        size_t width = 1;
        while (width < 4 && (input[width] & 0xc0) == 0x80) {
            width++;
        }
        char piece[5];
        memcpy(piece, input, width);
        piece[width] = '\0';

        int id = find_piece(piece);
        if (id >= 0) {
            tokens[count++] = (uint16_t)id;
        } else {
            for (size_t i = 0; i < width; i++) {
                tokens[count++] = (uint16_t)(input[i] + 3);
            }
        }
        input += width;
    }

    /* Apply the highest-scoring merge, choosing the leftmost on ties. */
    for (;;) {
        float best_score = -1e10f;
        int best_id = -1;
        size_t best_index = 0;
        char merged[2 * MAX_PIECE_BYTES + 1];

        for (size_t i = 0; i + 1 < count; i++) {
            strcpy(merged, vocabulary[tokens[i]].text);
            strcat(merged, vocabulary[tokens[i + 1]].text);
            int id = find_piece(merged);
            if (id >= 0 && vocabulary[id].score > best_score) {
                best_score = vocabulary[id].score;
                best_id = id;
                best_index = i;
            }
        }
        if (best_id < 0) {
            return count;
        }
        tokens[best_index] = (uint16_t)best_id;
        memmove(tokens + best_index + 1, tokens + best_index + 2,
                (count - best_index - 2) * sizeof(*tokens));
        count--;
    }
}

const char *tokenizer_decode(uint16_t previous, uint16_t token, char byte_piece[2])
{
    if (token >= 3 && token < 259) {
        unsigned byte = token - 3U;
        if ((byte >= 32 && byte <= 126) || byte == '\t' || byte == '\n' || byte == '\r') {
            byte_piece[0] = (char)byte;
            byte_piece[1] = '\0';
            return byte_piece;
        }
        return "";
    }
    const char *piece = vocabulary[token].text;
    return previous == TOKENIZER_BOS && piece[0] == ' ' ? piece + 1 : piece;
}
