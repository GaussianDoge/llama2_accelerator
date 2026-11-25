"""Generate the exponential lookup table entries for src/expo.sv."""

from math import exp


def exp_lut_entries():
    """Yield the interval index and packed ROM word."""
    intervals_per_unit = 8
    num_intervals = 16 * intervals_per_unit
    exp_scale = 1 << 20
    drop_bits = 17

    # Sample both ends of every interval and round to 20 fractional bits.
    samples = [
        round(exp_scale * exp(-index / intervals_per_unit))
        for index in range(num_intervals + 1)
    ]

    for index in range(num_intervals):
        base = samples[index]
        if base == 0:
            break  # The default case covers the remaining zero entries.
        drop = base - samples[index + 1]
        yield index, (base << drop_bits) | drop


if __name__ == "__main__":
    for index, word in exp_lut_entries():
        label = f"7'd{index}:"
        print(f"            {label:7s} exp_lut = 38'h{word:010X};")
    print("            default: exp_lut = '0;")
