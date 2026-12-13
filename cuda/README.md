# CUDA microbenchmark

One warp encodes a contiguous block of 32 BF16 inputs as 16 packed E2M1 bytes and one E8M0 scale byte. All three kernels read inputs once and use the same adaptive scale pair. The baseline evaluates both candidates in registers.

* `dual` quantises twice and reduces squared-error differences.
* `pruned` skips the second candidate when the cutoff applies.
* `score` uses the cutoff and integer score, then encodes the selected scale.

## Reproduce on Windows

Use a 64-bit Python environment and an NVIDIA driver. Run from this directory. The harness loads Windows NVRTC 12.8 DLLs from the local installation or the directory named by NVRTC_DIR.

```powershell
python -m pip install numpy==2.4.6
python -m pip install --target .local nvidia-cuda-nvrtc-cu12==12.8.93
python weights.py
python bench.py
```

The download is pinned and hash-checked. The reconstruction comparison uses the original FP16 weights. Timing uses BF16 round-to-nearest-even conversions. The kernel is specialised to these finite input ranges, with normal nonzero block maxima and complete thread blocks. For arbitrary finite BF16 inputs use the Python reference.

## Recorded run

Windows, GeForce RTX 2060, driver 621.47, NVRTC 12.8.93, compute_75. Measured median synchronised wall time in microseconds per launch over 589,824 blocks. The two controls replace a largest-magnitude entry in each block by 4 or 5.

| Input | Blocks pruned | dual | pruned | score |
| --- | ---: | ---: | ---: | ---: |
| Pythia-70M | 379,327 | 680.90 | 651.83 | 625.53 |
| Force comparison | 0 | 622.57 | 640.43 | 633.81 |
| Force pruning | 589,824 | 643.14 | 518.46 | 508.48 |

[Raw samples](results.json) contain pairs of CUDA-event and host wall time in microseconds per launch. New runs write timings.json. Each workload uses five warm-up rounds and 31 measured rounds in shuffled kernel order, with 30 launches per timing and synchronisation on the final event. Timing excludes compilation, host-device copies and validation.

Before timing, the harness compares all outputs byte for byte, checks packed values and loss against NumPy, and checks 256 scale decisions against the exact Python selector per workload. It checks the final output buffers again after timing.

This is a single software-emulated run on Turing. Native FP4 conversion on Blackwell could change the relative cost substantially. The experiment measures neither a production serving kernel nor model throughput.
