# Exact scale selection for MXFP4 blocks of 32

Run `python3 verify.py` (standard library, Python 3.10+). The proof below reduces the continuum to rational endpoint tests. The script checks these certificates, including the signs isolating an algebraic root. For a separate integer exhaustive-scale regression run `python3 test_selector.py`.

## Model

For a nonzero real block v of 32 entries let M be the maximum magnitude. Use a shared E8M0 scale s = 2^e for -127 <= e <= 127, signed E2M1 magnitudes G = {0, 1/2, 1, 3/2, 2, 3, 4, 6}, saturation and nearest rounding. Ties give equal squared error. Let L(s) be the sum of squared distances to the scaled signed grid, divided by the squared norm of v. Regret is L(chosen) minus the least L over all legal scales. This is an additive excess in normalised squared error. The analysis assumes exact arithmetic before rounding. It concerns neither stochastic rounding nor a loss weighted by a model Hessian.

## Exact block selector

Choose the dyadic s with x=M/s in [7/2,7), clamping its exponent to the legal range. Express magnitudes y in units of s. Write E_a(y) for squared distance to aG and D=E_(1/2)-E_1.

* Coarser scales cannot help for x <= 7. Every coarser magnitude is in G or at least 8, and 6 is at least as close as 8. This follows by repeated doubling. If s is already the minimum and x<7, use it.
* For x >= 7/2 any scale at most s/4 tops out at 3/2 in these units. Against s/2, it loses at least (7/2-3/2)^2-(7/2-3)^2 = 15/4 on a maximum. This difference increases with x. It cannot help above 3/2 and can save at most 1/16 per remaining entry below that level, by the half-scale gaps. Thus it loses overall.
* If the exponent hits its upper limit and x >= 7, every finer scale tops out at 3. Its loss on a maximum is at least 15 and its saving below 3 is at most 31/4 in total. Use s.

This leaves only s/2 and s. On [0,7], D is piecewise affine since the quadratic terms cancel. Its minimum is -1/16. On [7/2,5] it is 2y-7, then 6y-27 up to 7. Thus x >= 143/32 guarantees s is optimal since the maximum pays for 31 possible savings. The cutoff is sharp by taking all other entries equal to 1/4. In the remaining region the exact score is

    D(y) = max(0,2y-7) - max(0,1/16-|y-1/4|/2) - max(0,1/16-|y-3/4|/2).

The verifier checks equality at every kink of both sides. Choose s if the sum is nonnegative and s/2 otherwise. Only entries in (1/8,3/8), (5/8,7/8) and (7/2,143/32) can contribute. This needs no candidate block reconstruction.

For BF16 inputs the score can be implemented using integers. All y >= 1/8 in the comparison branch are multiples of 1/1024, since the smallest normalised spacing there is 2^-10 and subnormal spacing can only be coarser. Smaller values truncate to a zero-score index. The verifier checks 2048 D(j/1024) on the entire grid and the signed 18-bit sum bound. Function bf16_exponent accepts 32 finite BF16 bit patterns, including signed zeros and subnormals. The Python implementation is a reference, with no timing claim.

## Best deterministic rule using only M

For x between 7/2 and 143/32 put T=31/16 and d=2x-7. Both candidate scales are assumed legal. The exact worst regrets at fixed M are

    finer s/2: F(x) = d/x^2
    coarser s: C(x) = (T-d)/(x^2+T).

For F, the positive ratio D(y)/y^2 is increasing up to x since its derivative has numerator 14-2y. A weighted average cannot exceed F. A constant block attains it. For C, each remaining coordinate saves at most min(y^2,1/16), using zero as an available level. If the sum of these caps is U, positive regret is at most (U-d)/(x^2+U), increasing in U up to T. Taking all 31 remaining entries equal to 1/4 attains equality. These two blocks have identical maxima. The excluded scales are dominated for both, so no deterministic function of M alone can beat the lesser of these two worst regrets at that M.

F increases and C decreases. Their intersection is the unique root in this interval of

    64 x^3 - 255 x^2 + 62 x - 217 = 0.

Use the finer scale below the root and the coarser at or above it. The resulting minimax regret lies strictly between 0.05828889396088 and 0.05828889396089. The floor rule switches at 4 and has supremum 1/16 (approached from below). The comparison uses blocks where the floor exponent is representable, or clamps both rules at the endpoints. When the candidates are unavailable the optimal clamped choice has zero regret. For normal binary inputs the neighbouring representable maxima bracket the root. Both adversaries are attainable at unit scale. Subnormals supply no finer significand grid. The verifier evaluates BF16, FP16 and FP32 exactly.

## Sharp distortion, a different objective

When the floor scale 2^(floor(log2 M)-2) is legal, even an unrestricted oracle has worst normalised squared error exactly R=47/431. Under that scale x is in [4,8). On each nearest-level cell E_1(y)-R y^2 is convex. Its maximum on [4,8] plus 31 times its maximum on [0,8] is zero by rational endpoint evaluation. This bounds the floor rule and hence the oracle. Equality holds at (5,1/4,...,1/4), where s=1 is optimal by the cutoff. This bound excludes blocks whose floor exponent is out of range. The minimax regret rule optimises a different quantity and need not attain R.

## Preserving the best distortion while reducing regret

The two objectives differ even on BF16 inputs. At (127/32, 1/4, ..., 1/4) the unconstrained minimax rule selects scale 1 and incurs 1985/18113 > 47/431. To retain the sharp distortion guarantee, set the coarse switch to a=191/48. Use choose_scale(values, preserve_bound=True) for this maximum-only policy. Its normalised interval [a,2a) replaces [4,8) in the convex endpoint check. If the finer scale is unavailable at the lower exponent limit the clamped choice equals the legal floor rule there. At the upper limit the distortion claim still assumes a legal floor exponent.

This threshold is optimal for regret under the cap. For 7/2 <= x < a, the block (x, 1/4, ..., 1/4) forces a finer scale, since

    431*((4-x)^2+T) - 47*(x^2+T) = 8*(x-5)*(48*x-191) > 0.

Every coarser scale is at least as bad. On a constant block at the same maximum, any finer choice therefore incurs at least F(x). Taking x up to a gives the lower bound F(a)=2208/36481. Our rule attains this supremum since C(a)<F(a) and C decreases. The reduction from 1/16 is about 3.16% in worst regret, with the distortion cap unchanged. These supremum statements use real inputs. Among BF16 maxima the switch rounds up to 255/64.

## Prior checks, 13 December 2026

* [OCP MX specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) defines the grid and scale. The floor benchmark is the Stats rule in [arXiv:2611.32873](https://arxiv.org/abs/2611.32873), which also proposes Midmax at upper boundary 7.
* [MXAttention, Theorem 1](https://arxiv.org/pdf/2607.24377#page=8) gives 7.25 for its distributional objective. Our upper boundary is twice the root above. The objectives differ.
* [CHALICE](https://arxiv.org/abs/2612.04850) concerns a different global multiplier and reconstruction objective. Searches for MXFP4 E2M1 scale optimality, exact MSE pruning, minimax regret, 47/431 and 4.46875 did not locate the same sharp guarantees. The OpenReview mirror was blocked, but [ScaleSearch](https://arxiv.org/abs/2605.12464) was accessible through arXiv. Its fine-grained search does not establish the threshold proved here. No claim of exclusive priority or empirical performance follows.

## Reproduction on real weights

Optional network command: `python3 pythia.py`. This reads only the safetensors header and layer byte range of [EleutherAI Pythia-70M](https://huggingface.co/EleutherAI/pythia-70m/tree/a39f36b100fe8a5377810d56c3f4789b9c53ac42), checks SHA-256 and evaluates all 24 two-dimensional transformer-layer weight matrices in stored order. Consecutive groups of 32 FP16 entries stay within rows. Embeddings, output head, biases, normalisation and activations are excluded. The benchmark evaluates the score and independently checks it against exact nearest-level squared errors wherever comparison is required.

Measured across 589,824 blocks, 210,985 required a comparison and 86,167 strictly improved on floor scaling. The exact sums below are in units of 2^-54. The denominator for normalisation is 1355754169328945993536 in those units.

| Rule | Squared error sum | Reduction from that rule to exact block selection |
| --- | ---: | ---: |
| Floor | 17951593289662469952 | 5.8274% |
| Distortion-constrained maximum-only | 17856574726069950272 | |
| Midmax | 17042082411906471744 | 0.8016% |
| UOS, upper boundary 7.25 inclusive | 16924155854328829760 | 0.1104% |
| Single threshold fitted on this same sample | 16922514157639440192 | 0.1007% |
| Exact block selector | 16905476102487414592 | 0% |

The fitted baseline sorts by x and considers every distinct cut between the fine and coarse choices, including ties grouped together. Its best cut chooses fine through x=925/256. Above 143/32 switching to fine cannot improve this baseline. The constrained rule addresses worst-case regret, and fares worse than Midmax here. Gains over stronger baselines are small. These are single-checkpoint reconstruction measurements. The separate [CUDA benchmark](cuda/) measures encoding time on BF16 inputs. Inference, power and downstream accuracy were not measured.
