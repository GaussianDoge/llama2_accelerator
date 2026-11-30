"""Generate the Q30 correction table used by src/swiglu.sv."""

from math import exp
from pathlib import Path


def main():
    path = Path(__file__).resolve().parent / "src" / "swiglu_lut.mem"
    with path.open("w", encoding="ascii", newline="\n") as table:
        for index in range(4096):
            x = index / 128
            correction = x / (1 + exp(x))
            table.write(f"{round(correction * (1 << 30)):08x}\n")


if __name__ == "__main__":
    main()
