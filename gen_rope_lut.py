"""Generate the stories260K RoPE ROM. Run from any working directory."""

import math
from pathlib import Path


def main():
    head_size = 8
    path = Path(__file__).resolve().parent / "src" / "rope_lut.mem"
    with path.open("w", encoding="ascii") as table:
        for pos in range(512):
            pairs = []
            for dim in range(0, head_size, 2):
                angle = pos / 10000 ** (dim / head_size)
                cosine = round(math.cos(angle) * (1 << 14))
                sine = round(math.sin(angle) * (1 << 14))
                pairs.append(f"{cosine & 0xffff:04x}{sine & 0xffff:04x}")
            # Pair zero occupies the least significant 32 bits of the row.
            table.write("".join(reversed(pairs)) + "\n")


if __name__ == "__main__":
    main()
