"""Exact certificates for 32-element MXFP4, using rational arithmetic only.

See PROOF.md for the reductions from arbitrary real vectors. This also
exports choose_scale(), an exact reference encoder for rational inputs.
"""

from fractions import Fraction as F
from itertools import pairwise

GRID = tuple(F(i, 2) for i in (0, 1, 2, 3, 4, 6, 8, 12))
LOW, HIGH = F(7, 2), F(7)
CUT = F(143, 32)
T = F(31, 16)
R = F(47, 431)


def require(test, message):
    if not test:
        raise ValueError(message)


def err(x, scale):
    return min((x - scale * q) ** 2 for q in GRID)


def delta(x):
    return err(x, F(1, 2)) - err(x, 1)


def knots(*scales):
    """Nearest-neighbour changes. Error differences are affine between these."""
    return {s * (a + b) / 2 for s in scales for a, b in pairwise(GRID)}


def cubic(x):
    return 64 * x**3 - 255 * x * x + 62 * x - 217


def score(y):
    """Fine minus coarse squared error on [0,CUT], without quantising twice."""
    return (
        max(0, 2 * y - 7)
        - max(0, F(1, 16) - abs(y - F(1, 4)) / 2)
        - max(0, F(1, 16) - abs(y - F(3, 4)) / 2)
    )


def choose_scale(values, max_only=False, *, preserve_bound=False):
    """E8M0 scale. max_only minimises worst relative regret, otherwise exact SSE."""
    xs = [abs(F(x)) for x in values]
    require(len(xs) == 32, "need 32 entries")
    m = max(xs)
    s = F(2) ** -127
    while m >= HIGH * s and s < 2**127:
        s *= 2
    if s == F(2) ** -127 or m >= CUT * s:
        return s
    if preserve_bound:
        return s if 48 * m >= 191 * s else s / 2
    if max_only:
        return s if cubic(m / s) >= 0 else s / 2
    return s if sum(score(x / s) for x in xs) >= 0 else s / 2


def bf16_score(j):
    """2048 times the score for j = floor(1024*y) in the comparison branch."""
    return (
        max(0, 4 * j - 14336) - max(0, 128 - abs(j - 256)) - max(0, 128 - abs(j - 768))
    )


def bf16_exponent(words):
    """Input: 32 finite BF16 bit patterns. Output: unbiased E8M0 exponent."""
    require(
        len(words) == 32
        and all(
            type(w) is int and 0 <= w < 65536 and (w & 0x7FFF) < 0x7F80 for w in words
        ),
        "invalid BF16 block",
    )
    mags = [w & 0x7FFF for w in words]

    def units(w):
        # Exact magnitude in units of the minimum BF16 subnormal.
        e, f = divmod(w, 128)
        return f if e == 0 else (128 + f) << (e - 1)

    peak = units(max(mags))
    if peak < 7 * (1 << 6):
        return -127
    e = peak.bit_length() - 1 - 133 - 2
    if peak >= 7 << (e + 133):
        e += 1
    if e <= -127:
        return -127
    shift = e + 123

    def index(v):
        return v >> shift if shift >= 0 else v << (-shift)

    if index(peak) >= 4576:
        return e
    total = sum(bf16_score(index(units(w))) for w in mags)
    return e if total >= 0 else e - 1


def integer_identity():
    # BF16 spacing for y in [1/8, 143/32] is at least 1/1024
    # and a multiple of it. Smaller y and its downward truncation score zero.
    require(F(1, 8) / 128 == F(1, 1024) and CUT * 1024 == 4576, "BF16 grid")
    totals = []
    for j in range(4577):
        v = bf16_score(j)
        require(v == 2048 * score(F(j, 1024)), "integer score mismatch")
        totals.append(v)
    require(-(2**17) <= 32 * min(totals) and 32 * max(totals) < 2**17, "score overflow")
    # Check all finite positive magnitude encodings in constant blocks.
    # Below the minimum scale only a coarser choice could be available.
    for w in range(0x7F80):
        exp, frac = divmod(w, 128)
        x = F(frac + 128 * (exp > 0), 128) * F(2) ** (max(1, exp) - 127)
        e = bf16_exponent([w] * 32)
        s = F(2) ** e
        require(
            -127 <= e <= 127 and (e == -127 or x >= LOW * s) and x <= HIGH * s,
            "constant BF16 block",
        )
    print("BF16 integer score PASS: 4577 grid indices, 32640 magnitudes")


def dominance():
    # For y <= 7 the nearest level at any coarser scale belongs to GRID,
    # or is >=8 and cannot beat 6. Above 7 the saturated top scale wins
    # against every finer level. These facts also handle exponent endpoints.
    require(all(2 * q in GRID or 2 * q >= 8 for q in GRID), "coarser levels")
    require(HIGH == (GRID[-1] + 8) / 2, "coarse tie")
    # Scales <=1/4 top out at 3/2. Above 3/2 the half-scale has that
    # level. Below it the largest possible saving is its maximum squared gap.
    cap = GRID[-1] / 4
    half = [q / 2 for q in GRID if q / 2 <= cap]
    require(half[-1] == cap and half[0] == 0, "fine grid")
    saving = max((b - a) ** 2 / 4 for a, b in pairwise(half))
    require((LOW - cap) ** 2 - (LOW - 3) ** 2 > 31 * saving, "small scales")
    # At a block maximum >= 7, compare directly with all finer scales:
    # their top is <=3, and 3 belongs to GRID. Below 3 the largest saving
    # is the squared half-gap of GRID restricted to [0,3].
    require(
        3 in GRID
        and (7 - 3) ** 2 - (7 - 6) ** 2
        > 31 * max((b - a) ** 2 / 4 for a, b in pairwise(GRID) if b <= 3),
        "upper end",
    )
    points = sorted(
        {F(0), F(1, 4), F(3, 4), LOW, CUT, F(5), HIGH}
        | {F(i, 8) for i in (1, 3, 5, 7)}
        | knots(F(1, 2), F(1))
    )
    for y in points:
        if y <= CUT:
            require(score(y) == delta(y), "piecewise linear score")
        require(delta(y) >= -F(1, 16), "tail saving")
        if y <= LOW:
            require(delta(y) <= 0, "early coarse advantage")
        else:
            require(delta(y) == (2 * y - 7 if y <= 5 else 6 * y - 27), "advantage")
    require(delta(CUT) == T and delta(F(1, 4)) == -F(1, 16), "threshold")


def distortion():
    # Under the floor rule the maximum lies in [4,8). Subtract R*x^2
    # from squared error. Each piece has positive curvature 2*(1-R),
    # so the maximum on every closed piece occurs at an endpoint.
    require(0 < R < 1, "convexity")
    nodes = {F(0), F(4), F(8)} | knots(F(1))
    penalty = lambda y: err(y, 1) - R * y * y
    require(
        max(penalty(y) for y in nodes if y >= 4) + 31 * max(map(penalty, nodes)) == 0,
        "distortion upper bound",
    )
    block = [F(5)] + [F(1, 4)] * 31
    require(
        choose_scale(block) == 1
        and sum(err(y, 1) for y in block) == R * sum(y * y for y in block),
        "distortion equality",
    )


def regret():
    # On [LOW,CUT], fine regret increases and coarse regret decreases.
    # Derivative numerators are 14-2x and -2*(x^2+T)-2x*(T-delta(x)).
    require(LOW < 4 < CUT < 5 and 14 - 2 * CUT > 0 and delta(CUT) == T, "derivatives")
    # Check the cubic identity via four distinct evaluations (degree <=3).
    for x in (LOW, F(15, 4), F(4), CUT):
        require(
            cubic(x) == 16 * (delta(x) * (x * x + T) - (T - delta(x)) * x * x), "cubic"
        )
    a, b = F(395614131698769, 10**14), F(395614131698771, 10**14)
    require(LOW < a < b < 4 and cubic(a) < 0 < cubic(b), "root isolation")
    fine = lambda x: delta(x) / (x * x)
    require(
        F(5828889396088, 10**14) < fine(a) < fine(b) < F(5828889396089, 10**14),
        "regret interval",
    )
    require(fine(4) == F(1, 16) and (T - delta(4)) / (16 + T) < fine(4), "floor regret")
    print("Minimax threshold bracket", a, b)
    print(
        "Worst excess squared relative error: 0.05828889396088 < optimum < 0.05828889396089"
    )


def constrained():
    """Sharp regret among maximum-only rules subject to distortion <= R."""
    a = F(191, 48)
    require(LOW < a < 4 and cubic(a) > 0, "constrained threshold")
    for x in (LOW, a, F(4)):
        require(
            431 * ((4 - x) ** 2 + T) - 47 * (x * x + T) == 8 * (x - 5) * (48 * x - 191),
            "quadratic identity",
        )
    require(delta(a) / (a * a) == F(2208, 36481) < F(1, 16), "constrained regret")
    require((T - delta(a)) / (a * a + T) < F(2208, 36481), "coarse side")
    nodes = {F(0), a, 2 * a} | knots(F(1))
    h = lambda y: err(y, 1) - R * y * y
    require(
        max(h(y) for y in nodes if a <= y <= 2 * a)
        + 31 * max(h(y) for y in nodes if y <= 2 * a)
        == 0,
        "cap",
    )
    example = [F(127, 32)] + [F(1, 4)] * 31
    require(
        choose_scale(example, True) == 1
        and choose_scale(example, preserve_bound=True) == F(1, 2)
        and sum(err(y, 1) for y in example) / sum(y * y for y in example)
        == F(1985, 18113)
        > R,
        "objectives must differ",
    )
    print("Constrained threshold", a, "sharp regret", F(2208, 36481), "distortion", R)


def finite_inputs():
    """Normal inputs near the switching point have spacing 2**(1-f)."""
    for bits in (7, 10, 23):
        h = F(2, 2**bits)
        a = F(395614131698769, 10**14) // h * h
        b = a + h
        require(LOW < a < b < 4 and cubic(a) < 0 < cubic(b), "wrong adjacent inputs")

        def fine(x):
            return delta(x) / (x * x)

        def coarse(x):
            return (T - delta(x)) / (x * x + T)

        optimum = max(fine(a), coarse(b))
        baseline = max(fine(4 - h), coarse(F(4)))
        require(optimum < baseline, "no strict improvement")
        for x, expected in ((a, F(1, 2)), (b, 1)):
            require(choose_scale([x] * 32, True) == expected, "max-only switch")
            require(choose_scale([x] * 32) == 1, "dense adversary")
            require(choose_scale([x] + [F(1, 4)] * 31) == F(1, 2), "sparse adversary")
        print(f"fraction bits {bits}: switch {b}, floor {baseline}, minimax {optimum}")


def adjacent_example():
    """BitDecoding-FP4 Appendix E chooses between scales 1 and 2 here."""
    block = [F(4)] + [F(1, 4)] * 31
    losses = {e: sum(err(x, F(2) ** e) for x in block) for e in range(-127, 128)}
    require(losses[0] == losses[1] == F(31, 16), "floor/next")
    require(
        choose_scale(block) == F(1, 2) and losses[-1] == min(losses.values()) == 1,
        "smaller scale",
    )
    print("Appendix E example PASS: floor and next 31/16, optimum 1")


if __name__ == "__main__":
    dominance()
    distortion()
    regret()
    print("PASS: two-scale reduction, cutoff", CUT, "sharp distortion", R)
    finite_inputs()
    integer_identity()

    constrained()
    adjacent_example()
