# Exact quantization-free scale selection for MXFP4 and sharp minimax bounds

Choose an E8M0 power-of-two scale that minimises the sum of squared reconstruction errors for 32 signed E2M1 values. The selector computes the scale without encoding either candidate block. The final output still needs one quantisation pass.

## Reproduce

Python 3.10+ and the standard library suffice for all three commands. Only the last command needs network access.

```sh
python3 -B -O -W error verify.py
python3 -B -O -W error test_selector.py
python3 -B -O -W error pythia.py
```

[The proof](PROOF.md) reduces the continuous claims to finite certificates checked by [verify.py](verify.py). The regression suite enumerates all 255 legal scales on 617 test blocks and 193 BF16 blocks. These are exhaustive searches over scales for selected inputs.

## Scale selection

Let M be the largest absolute entry. Choose a power of two s with 7/2 <= M/s < 7, clamped to the legal exponent range. Use the smallest scale for an all-zero block. Only s and s/2 need consideration. Return s if s/2 is unavailable or M/s >= 143/32. Otherwise sum the following score over y = |v_i|/s.

```text
D(y) = max(0, 2y - 7)
     - max(0, 1/16 - |y - 1/4|/2)
     - max(0, 1/16 - |y - 3/4|/2)
```

A negative sum selects s/2. Otherwise choose s. The score equals the fine minus coarse error in units of s squared on the comparison interval. For BF16, `bf16_exponent(words)` accepts 32 finite bit patterns and returns the unbiased exponent using integer arithmetic. For rational values, `choose_scale(values)` returns the scale itself.

## Why the direction matters

[BitDecoding-FP4, Appendix E](https://arxiv.org/pdf/2611.09825#page=16) considers the floor scale f = 2^(floor(log2 M) - 2) and 2f. This pair can miss the global minimum. With one 4 and 31 copies of 1/4, both 1 and 2 incur squared error 31/16. Scale 1/2 represents all 31 small entries exactly and clips 4 to 3, giving total error 1. Run `adjacent_example()` in the verifier to check the example.

For available neighbouring scales, the full rule in floor units is

| M/f | Action |
| --- | --- |
| [4, 143/32) | Compare f/2 and f |
| [143/32, 7) | Use f |
| [7, 8) | Compare f and 2f |

Throughout [4, 7], 2f cannot improve on f. Skipping **all** comparisons below 7 would miss the example above.

## Bounds and measurements

* With a legal floor exponent, the sharp worst-case ratio of squared error to input energy is 47/431, even with optimal scale selection.
* For rules that see only M, the minimax switch in units of s solves 64x^3 - 255x^2 + 62x - 217 = 0 in [7/2, 143/32]. Requiring the sharp distortion guarantee moves the optimal switch to 191/48, with worst additive regret 2208/36481.
* On the [pinned Pythia-70M weights](PROOF.md#reproduction-on-real-weights), the exact rule and the floor/next pair gave identical total squared error on the original FP16 sample. The counterexample establishes a worst-case distinction.
* The [optional CUDA microbenchmark](cuda/) measured 8.13% lower median wall time on BF16-converted Pythia weights and 1.80% higher time on a forced-comparison workload. These preliminary RTX 2060 results cover software encoding only. Blackwell hardware and end-to-end model performance remain untested.

[MIT licence](LICENSE)
