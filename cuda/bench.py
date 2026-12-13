"""Windows CUDA driver + local NVRTC. No PyTorch required."""

import ctypes as c, os, pathlib, random, time
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify import bf16_exponent

P, I, F = c.c_void_p, c.c_int, c.c_float
ref = c.byref
folder = pathlib.Path(
    os.environ.get("NVRTC_DIR", ".local/nvidia/cuda_nvrtc/bin")
).resolve()
dllpath = os.add_dll_directory(str(folder))
builtins = c.CDLL(str(folder / "nvrtc-builtins64_128.dll"))
rt = c.CDLL(str(folder / "nvrtc64_120_0.dll"))
cu = c.WinDLL("nvcuda.dll")


def call(f, *a):
    err = f(*a)
    if err:
        raise RuntimeError(f.__name__, err)


call(cu.cuInit, 0)
ctx = P()
call(cu.cuCtxCreate_v2, ref(ctx), 0, 0)
prog = P()
call(
    rt.nvrtcCreateProgram,
    ref(prog),
    pathlib.Path("bench.cu").read_bytes(),
    b"bench.cu",
    0,
    None,
    None,
)
opts = (c.c_char_p * 2)(b"-arch=compute_75", b"-std=c++17")


def read(tag):
    n = c.c_size_t()
    call(getattr(rt, "nvrtcGet" + tag + "Size"), prog, ref(n))
    buf = c.create_string_buffer(n.value)
    call(getattr(rt, "nvrtcGet" + tag), prog, buf)
    return buf


if rt.nvrtcCompileProgram(prog, 2, opts):
    raise ValueError(read("ProgramLog").value)
mod = P()
call(cu.cuModuleLoadData, ref(mod), read("PTX"))
funcs = {}
for name in ["dual", "pruned", "score"]:
    fn = P()
    call(cu.cuModuleGetFunction, ref(fn), mod, name.encode())
    funcs[name] = fn

words = np.load("weights.npy")
if (
    words.dtype != np.uint16
    or words.shape != (589824, 32)
    or not words.flags.c_contiguous
):
    raise ValueError("expected contiguous Pythia BF16 bit patterns")
n = words.size


def alloc(size):
    ptr = P()
    call(cu.cuMemAlloc_v2, ref(ptr), c.c_size_t(size))
    return ptr


inp, out, scale = map(alloc, [2 * n, n // 2, n // 32])
args = (P * 3)(*[c.addressof(t) for t in (inp, out, scale)])


def launch(fn):
    call(cu.cuLaunchKernel, fn, n // 256, 1, 1, 256, 1, 1, 0, None, args, None)


def result(ptr, size):
    a = np.empty(size, dtype=np.uint8)
    call(cu.cuMemcpyDtoH_v2, P(a.ctypes.data), ptr, c.c_size_t(size))
    return a


def run(x):
    peak = (x & 32767).max(axis=1)
    if n % 256 or peak.min() < 12 * 128 or peak.max() >= 255 * 128:
        raise ValueError("range")
    call(cu.cuMemcpyHtoD_v2, inp, P(x.ctypes.data), c.c_size_t(x.nbytes))
    for i, fn in enumerate(funcs.values()):
        # Poison output buffers so a missing write cannot reuse a previous result.
        call(cu.cuMemsetD8_v2, out, 0x55 if i == 0 else 0xAA, c.c_size_t(n // 2))
        call(cu.cuMemsetD8_v2, scale, 255, c.c_size_t(n // 32))
        launch(fn)
        codes = result(out, n // 2)
        sc = result(scale, n // 32)
        if i == 0:
            base = codes, sc
        elif not np.array_equal(codes, base[0]) or not np.array_equal(sc, base[1]):
            raise ValueError("mismatch", i, np.count_nonzero(sc != base[1]))
    from reference import check

    check(x, sc, codes)
    for idx in np.linspace(0, len(x) - 1, 256, dtype=int):
        if int(sc[idx]) != 127 + bf16_exponent(x[idx].tolist()):
            raise ValueError(idx)
    print(
        "blocks",
        len(x),
        "pruned",
        np.count_nonzero(((peak & 127) >= 15) & ((peak & 127) < 96)),
    )
    start, end = P(), P()
    for event in [start, end]:
        call(cu.cuEventCreate, ref(event), 0)

    def measure(fn):
        call(cu.cuEventRecord, start, None)
        t = time.perf_counter_ns()
        for _ in range(30):
            launch(fn)
        call(cu.cuEventRecord, end, None)
        call(cu.cuEventSynchronize, end)
        wall = (time.perf_counter_ns() - t) / 30000
        ms = F()
        call(cu.cuEventElapsedTime, ref(ms), start, end)
        return (ms.value * 1000 / 30, wall)

    stats = {k: [] for k in funcs}
    rng = random.Random(413)
    for i in range(36):
        order = list(funcs)
        rng.shuffle(order)
        for k in order:
            pair = measure(funcs[k])
            if i >= 5:
                stats[k].append(pair)
    for k, s in stats.items():
        print(
            k,
            "GPU us p25/median/p75",
            np.percentile(np.array(s)[:, 0], [25, 50, 75]),
            "wall us median",
            np.median(np.array(s)[:, 1]),
        )
    call(cu.cuEventDestroy_v2, start)
    call(cu.cuEventDestroy_v2, end)
    if not np.array_equal(result(out, n // 2), base[0]) or not np.array_equal(
        result(scale, n // 32), base[1]
    ):
        raise ValueError("post-timing mismatch")
    return stats


import json

results = {}
for name, x in [("pythia", words), ("compare", words.copy()), ("prune", words.copy())]:
    if name != "pythia":
        top = (x & 32767).argmax(axis=1)
        x[np.arange(len(x)), top] = 0x4080 if name == "compare" else 0x40A0
    print(name)
    results[name] = run(x)
pathlib.Path(os.environ.get("RESULT", "timings.json")).write_text(json.dumps(results))
