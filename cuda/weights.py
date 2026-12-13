import numpy as np
import json, hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pythia import fetch


def weights():
    start = 10672 + 103025664
    end = 10672 + 140851308
    h = fetch(0, 10672)
    raw = b"".join(fetch(i, min(i + 8000000, end)) for i in range(start, end, 8000000))
    if (
        hashlib.sha256(h + raw).hexdigest()
        != "36872d671ea6a0ee3a97d1a5684123f5fa9a3fab8f6f019c4fe99aeaa9701a41"
    ):
        raise ValueError("checkpoint")
    return np.concatenate(
        [
            np.frombuffer(raw, dtype="<f2", offset=a - 103025664, count=(b - a) // 2)
            for k, v in json.loads(h[8:]).items()
            if ".layers." in k and len(v["shape"]) == 2
            for a, b in [v["data_offsets"]]
        ]
    ).reshape(-1, 32)


def compare(x):
    # Units of 2^-27 for these FP16 weights, sums in Python integers.
    q = np.rint(np.abs(x.astype(np.float64)) * 2**27).astype(np.int64)
    base = best = count = 0
    for start in range(0, len(q), 4096):
        z = q[start : start + 4096]
        m = z.max(axis=1)
        f = 1 << (np.frexp(m)[1] - 3).astype(np.int64)
        if np.any(m == 0) or m.max() >= 2**29:
            raise ValueError("range")

        def loss(s):
            err = z.copy()
            for k in [1, 2, 3, 4, 6, 8, 12]:
                err = np.minimum(err, abs(z - (s[:, None] * k // 2)))
            return (err**2).sum(axis=1)

        a = np.minimum(loss(f), loss(2 * f))
        b = np.minimum(a, loss(f // 2))
        base += sum(map(int, a))
        best += sum(map(int, b))
        count += int((b < a).sum())
    print(
        "floor/next SSE, optimal SSE, strictly better, gain:",
        base,
        best,
        count,
        (base - best) / base,
    )
    if best != 16905476102487414592 or base != best or count != 0:
        raise ValueError("unexpected SSE")


if __name__ == "__main__":
    x = weights()
    u = x.astype("<f4").view("<u4")
    words = ((u + 32767 + ((u >> 16) & 1)) >> 16).astype("<u2")
    np.save("weights.npy", words)
    compare(x)
