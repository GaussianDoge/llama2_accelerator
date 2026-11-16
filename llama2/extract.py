from pathlib import Path
import struct
import numpy as np

data = Path("./stories260K.bin").read_bytes()

dim, hidden, layers, heads, kv_heads, signed_vocab, seq_len = \
    struct.unpack_from("<7i", data, 0)

shared_classifier = signed_vocab > 0
vocab = abs(signed_vocab)
head_dim = dim // heads
kv_dim = head_dim * kv_heads
offset = 28

def take(shape):
    global offset
    count = int(np.prod(shape))
    result = np.frombuffer(
        data, dtype="<f4", count=count, offset=offset
    ).reshape(shape).copy()
    offset += count * 4
    return result

weights = {}

weights["embedding"] = take((vocab, dim))
weights["attention_norm"] = take((layers, dim))
weights["wq"] = take((layers, dim, dim))
weights["wk"] = take((layers, kv_dim, dim))
weights["wv"] = take((layers, kv_dim, dim))
weights["wo"] = take((layers, dim, dim))
weights["ffn_norm"] = take((layers, dim))
weights["w1"] = take((layers, hidden, dim))
weights["w2"] = take((layers, dim, hidden))
weights["w3"] = take((layers, hidden, dim))
weights["final_norm"] = take((dim,))
weights["rope_cos"] = take((seq_len, head_dim // 2))
weights["rope_sin"] = take((seq_len, head_dim // 2))

if shared_classifier:
    weights["classifier"] = weights["embedding"]
else:
    weights["classifier"] = take((vocab, dim))

assert offset == len(data)

for name, tensor in weights.items():
    print(name, tensor.shape)

# Example: save layer 0 Wq
np.save("wq_layer0.npy", weights["wq"][0])