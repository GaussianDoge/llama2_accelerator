from pathlib import Path
import struct
import numpy as np

root = Path(__file__).resolve().parent
data = (root / "stories260K.bin").read_bytes()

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
import json

out_dir = root / "weights_export"
out_dir.mkdir(exist_ok=True)

context_tokens = seq_len
kv_cache_bytes = 2 * layers * context_tokens * kv_dim  # K and V, one byte each

# Export the original FP32 tensors. Store the tied table once.
original = weights.copy()
if shared_classifier:
    del original["classifier"]
np.savez(out_dir / "fp32_weights.npz",
         shared_classifier=np.bool_(shared_classifier), **original)

matrices = {"embedding": weights["embedding"]}
for layer in range(layers):
    for name in ("wq", "wk", "wv", "wo", "w1", "w2", "w3"):
        matrices[f"{name}_layer{layer}"] = weights[name][layer]
if not shared_classifier:
    matrices["classifier"] = weights["classifier"]

# Signed 16-bit constants and their numbers of fractional bits.
constants = {
    "attention_norm": (weights["attention_norm"], 12),
    "ffn_norm": (weights["ffn_norm"], 12),
    "final_norm": (weights["final_norm"], 12),
    "rope_cos": (weights["rope_cos"][:context_tokens], 14),
    "rope_sin": (weights["rope_sin"][:context_tokens], 14),
}


def quantize_rows(matrix, bits):
    w = matrix.astype(np.float64)
    qmax = (1 << (bits - 1)) - 1
    scales = np.max(np.abs(w), axis=1) / qmax

    # Store one uint16 scale per row, with a shared binary point per matrix.
    peak = float(scales.max())
    frac = int(np.floor(np.log2(65535.0 / peak))) if peak else 0
    rounded_scales = np.rint(np.ldexp(scales, frac))
    rounded_scales = np.maximum(rounded_scales, scales > 0)
    scale_words = np.clip(rounded_scales, 0, 65535).astype("<u2")

    # Use the stored scales so the error includes scale rounding.
    decoded_scales = np.ldexp(scale_words.astype(np.float64), -frac)
    divisor = np.where(decoded_scales > 0, decoded_scales, 1.0)
    q = np.clip(np.rint(w / divisor[:, None]), -qmax, qmax).astype(np.int8)
    restored = q * decoded_scales[:, None]

    return q, scale_words, frac, np.sum((restored - w) ** 2), np.sum(w ** 2)


def pack_int4(q):
    nibbles = q.astype(np.uint8) & 0x0F
    if q.shape[1] % 2:
        nibbles = np.pad(nibbles, ((0, 0), (0, 1)))
    return nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)


def append_array(rom, array):
    offset = len(rom)
    rom.extend(array.tobytes(order="C"))
    return {"offset_bytes": offset, "size_bytes": array.nbytes}


def relative_error_pct(error_sq, reference_sq):
    return float(100 * np.sqrt(error_sq / reference_sq)) if reference_sq else 0.0


report = [f"Layers: {layers} | Context: {context_tokens} tokens"]
report.append("\nCheckpoint tensor dimensions")

for name, tensor in weights.items():
    note = ""
    if name == "classifier" and shared_classifier:
        note = " (shared with embedding)"
    report.append(f"  {name:<18} {str(tensor.shape)}{note}")

for bits in (8, 4):
    rom = bytearray()
    layout = {
        "matrix_weight_bits": bits,
        "matrix_order": "row-major",
        "int4_packing": "first weight in low nibble, pad odd rows with zero",
        "byte_order_16bit": "little",
        "context_tokens": context_tokens,
        "aliases": {"classifier": "embedding"} if shared_classifier else {},
        "tensors": {},
    }
    matrix_bytes = scale_bytes = 0
    total_error_sq = total_reference_sq = 0.0
    report.append(f"\nINT{bits} relative weight error by matrix")

    for name, matrix in matrices.items():
        q, scales, frac, error_sq, reference_sq = quantize_rows(matrix, bits)
        stored = pack_int4(q) if bits == 4 else q
        error_pct = relative_error_pct(error_sq, reference_sq)

        layout["tensors"][name] = {
            "shape": list(matrix.shape),
            "row_stride_bytes": stored.shape[1],
            "weights": append_array(rom, stored),
            "row_scales": {
                **append_array(rom, scales),
                "dtype": "uint16",
                "fraction_bits": frac,
            },
            "relative_weight_error_pct": error_pct,
        }
        matrix_bytes += stored.nbytes
        scale_bytes += scales.nbytes
        total_error_sq += error_sq
        total_reference_sq += reference_sq
        report.append(f"  {name:<18} {str(matrix.shape):>12}  {error_pct:8.4f}%")

    for name, (values, frac) in constants.items():
        fixed = np.rint(values.astype(np.float64) * (1 << frac))
        if not np.all((-32768 <= fixed) & (fixed <= 32767)):
            raise ValueError(f"{name} exceeds the signed 16-bit range")
        layout["tensors"][name] = {
            **append_array(rom, fixed.astype("<i2")),
            "shape": list(values.shape),
            "dtype": "int16",
            "fraction_bits": frac,
        }

    memory = {
        "matrix_weight_bytes": matrix_bytes,
        "row_scale_bytes": scale_bytes,
        "norm_and_rope_bytes": len(rom) - matrix_bytes - scale_bytes,
        "rom_bytes": len(rom),
        "kv_cache_bytes": kv_cache_bytes,
        "total_bytes": len(rom) + kv_cache_bytes,
    }
    layout["memory"] = memory
    combined_error = relative_error_pct(total_error_sq, total_reference_sq)
    report.append(f"  Combined matrix error: {combined_error:.4f}%")
    for name, size in memory.items():
        report.append(f"  {name:<24} {size:>9,} B  ({size / 1024:.2f} KiB)")

    stem = out_dir / f"int{bits}"
    stem.with_suffix(".bin").write_bytes(rom)
    stem.with_suffix(".mem").write_text(
        "".join(f"{byte:02X}\n" for byte in rom), encoding="ascii"
    )
    stem.with_suffix(".json").write_text(
        json.dumps(layout, indent=2) + "\n", encoding="utf-8"
    )

report_text = "\n".join(report) + "\n"
(out_dir / "precision_report.txt").write_text(report_text, encoding="utf-8")
print(report_text)
# Example: save layer 0 Wq
np.save("wq_layer0.npy", weights["wq"][0])

wq = weights["wq"][0]
words = wq.flatten(order="C").view("<u4")

out_path = Path(__file__).resolve().parent / "wq_layer0.mem"
with out_path.open("w") as f:
    for word in words:
        f.write(f"{int(word):08x}\n")
