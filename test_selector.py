"""Independent regression test. All values are integers in units of 2^-140."""

from fractions import Fraction
from random import Random
from verify import choose_scale

rng = Random(20261213)
scales = [1 << (140 + e) for e in range(-127, 128)]
grids = [[s * m // 2 for m in (0, 1, 2, 3, 4, 6, 8, 12)] for s in scales]


def loss(xs, grid):
    return sum(min((abs(x) - q) ** 2 for q in grid) for x in xs)


def cases():
    yield [0] * 32
    for e in (-127, -126, -1, 0, 126, 127):
        step = 1 << (140 + e - 6)
        for m in (
            1,
            223,
            224,
            225,
            253,
            254,
            255,
            256,
            257,
            285,
            286,
            287,
            448,
            512,
            1024,
        ):
            for a in (0, 16, 48, m):
                yield [m * step] + [min(m, a) * step] * 31
    for _ in range(256):
        e = rng.randrange(-135, 130)
        yield [rng.randrange(-256, 257) << (e + 140) for _ in range(32)]


if __name__ == "__main__":
    for count, xs in enumerate(cases(), 1):
        s = choose_scale([Fraction(x, 1 << 140) for x in xs])
        selected = scales.index(int(s * (1 << 140)))
        losses = [loss(xs, grid) for grid in grids]
        if losses[selected] != min(losses):
            raise ValueError((xs, selected, losses.index(min(losses))))
    print("PASS", count, "blocks x", len(scales), "scales")

    # Decode via exact IEEE binary32 embedding, independently of the selector.
    from struct import pack, unpack
    from verify import bf16_exponent

    def mixed():
        yield [0x8000] * 32
        for e in (0, 1, 2, 3, 4, 64, 127, 130, 240, 254):
            for _ in range(16):
                yield [
                    (rng.randrange(2) << 15)
                    | (max(0, e - rng.randrange(7)) << 7)
                    | rng.randrange(128)
                    for _ in range(32)
                ]
        for _ in range(32):
            yield [rng.randrange(0x7F80) for _ in range(32)]

    for i, words in enumerate(mixed(), 1):
        xs = [int(unpack(">f", pack(">I", w << 16))[0] * (1 << 140)) for w in words]
        exponent = bf16_exponent(words)
        losses = [loss(xs, grid) for grid in grids]
        if losses[exponent + 127] != min(losses):
            raise ValueError((words, exponent, losses.index(min(losses)) - 127))
    print("PASS", i, "BF16 blocks x", len(scales), "scales")
