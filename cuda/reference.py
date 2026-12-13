import numpy as np


def check(x, sc, codes):
    # Decode via IEEE binary32, then work in binary64 for these bounded inputs.
    levels = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    edges = (levels[1:] + levels[:-1]) / 2
    for i in range(0, len(x), 8192):
        w = x[i : i + 8192]
        v = np.abs((w.astype(np.uint32) << 16).view(np.float32).astype(np.float64))
        e = np.frexp(v.max(axis=1))[1] - 3

        def candidate(k):
            y = np.ldexp(v, -k[:, None])
            c = np.searchsorted(edges, y)
            c += (c % 2 == 1) & (y == edges[np.minimum(c, 6)]) & (c < 7)
            diff = np.ldexp(levels[c], k[:, None]) - v
            return (
                np.where(c == 0, 0, np.ldexp(levels[c], k[:, None]) * (diff - v)).sum(
                    axis=1
                ),
                c,
            )

        lo, mid, hi = [candidate(e + j) for j in (-1, 0, 1)]
        exp = sc[i : i + len(w)].astype(int) - 127
        loss, c = candidate(exp)
        if not np.array_equal(loss, np.minimum(np.minimum(lo[0], mid[0]), hi[0])):
            raise ValueError("CPU loss")
        signed = c | ((w >> 12) & 8)
        if not np.array_equal(
            (signed[:, 0::2] + 16 * signed[:, 1::2]).ravel(),
            codes[16 * i : 16 * (i + len(w))],
        ):
            raise ValueError("CPU payload")
