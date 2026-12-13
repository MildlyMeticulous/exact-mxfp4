"""Optional replication on pinned public Pythia-70M weights. No model code runs."""

import json
import sys
from array import array
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from urllib.request import Request, urlopen
from collections import Counter

URL = "https://huggingface.co/EleutherAI/pythia-70m/resolve/a39f36b100fe8a5377810d56c3f4789b9c53ac42/model.safetensors"


def fetch(a, b):
    req = Request(URL, headers={"Range": f"bytes={a}-{b-1}"})
    with urlopen(req, timeout=60) as r:
        if r.status != 206 or not r.headers["Content-Range"].startswith(
            f"bytes {a}-{b-1}/"
        ):
            raise ValueError("unexpected byte range")
        data = r.read()
        if len(data) != b - a:
            raise ValueError("truncated response")
        return data


@lru_cache(None)
def error(x, s):
    return min((x - s * k // 2) ** 2 for k in (0, 1, 2, 3, 4, 6, 8, 12))


def experiment(header, data):
    # Integer units 2^-27 resolve both the FP16 values and the smallest
    # half-step of any candidate scale for nonzero FP16 blocks.
    units = [
        ((i & 1023) + 1024 * (i >= 1024)) << (max(1, i >> 10) + 2) for i in range(31744)
    ]
    units += [None] * 1024
    units *= 2
    midmax = uos = 0
    bins = Counter()
    energy = base = best = cap = changed = compared = blocks = 0
    for k, v in header.items():
        if ".layers." not in k or len(v["shape"]) != 2:
            continue
        a, b = v["data_offsets"]
        if (
            v["dtype"] != "F16"
            or v["shape"][1] % 32
            or b - a != 2 * v["shape"][0] * v["shape"][1]
        ):
            raise ValueError(k)
        raw = array("H", data[a - 103025664 : b - 103025664])
        if sys.byteorder != "little":
            raw.byteswap()
        if len(raw) * 2 != b - a:
            raise ValueError(k)
        for i in range(0, len(raw), 32):
            xs = [units[w] for w in raw[i : i + 32]]
            blocks += 1
            m = max(xs)
            if m == 0:
                continue
            energy += sum(x * x for x in xs)
            floor = 1 << (m.bit_length() - 3)
            s = 2 * floor if m >= 7 * floor else floor
            coarse = sum(error(x, s) for x in xs)
            fine = coarse
            if m * 32 < 143 * s:
                compared += 1
                fine = sum(error(x, s // 2) for x in xs)
                bins[Fraction(m, s)] += fine - coarse
                # Independent integer evaluation of the analytic score in
                # units of s/16. Nearest-neighbour errors above are separate.
                score = sum(
                    max(0, 32 * x - 112 * s)
                    - max(0, s - abs(8 * x - 2 * s))
                    - max(0, s - abs(8 * x - 6 * s))
                    for x in xs
                )
                if score * s != 16 * (fine - coarse):
                    raise ValueError("score mismatch")
            actual = coarse if s == floor else fine
            midmax += coarse
            uos += coarse if 8 * m > 29 * s else fine
            base += actual
            cap += coarse if 48 * m >= 191 * s else fine
            best += min(coarse, fine)
            changed += min(coarse, fine) < actual
    running = tuned = midmax
    cut = None
    for ratio in sorted(bins):
        running += bins[ratio]
        if running < tuned:
            cut, tuned = ratio, running
    print("Best fitted threshold (fine through):", cut)
    for name, total in (
        ("Midmax", midmax),
        ("UOS", uos),
        ("best fitted threshold", tuned),
    ):
        print(name, total, "gain", float(Fraction(total - best, total)))
    if (energy, base, cap, best) != (
        1355754169328945993536,
        17951593289662469952,
        17856574726069950272,
        16905476102487414592,
    ):
        raise ValueError("pinned benchmark mismatch")
    if blocks != 589824:
        raise ValueError(blocks)
    print("blocks, comparisons, strict improvements:", blocks, compared, changed)
    print(
        "energy, floor SSE, constrained SSE, optimal SSE (units 2^-54):",
        energy,
        base,
        cap,
        best,
    )
    print(
        "relative reduction vs floor:",
        Fraction(base - best, base),
        float(Fraction(base - best, base)),
    )
    print(
        "normalised SSE floor, constrained, optimal:",
        *[float(Fraction(t, energy)) for t in (base, cap, best)],
    )


if __name__ == "__main__":
    header = fetch(0, 10672)
    if int.from_bytes(header[:8], "little") != 10664:
        raise ValueError("header")
    start = 10672 + 103025664
    end = 10672 + 140851308
    data = b"".join(fetch(a, min(a + 8000000, end)) for a in range(start, end, 8000000))
    print("SHA256(header + layer range)", sha256(header + data).hexdigest())
    if (
        sha256(header + data).hexdigest()
        != "36872d671ea6a0ee3a97d1a5684123f5fa9a3fab8f6f019c4fe99aeaa9701a41"
    ):
        raise ValueError("source mismatch")
    experiment(json.loads(header[8:]), data)
