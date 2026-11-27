"""Boost5070 engine: proven GPU inference tricks, composed and measured.

TF32 + cuDNN autotune, FP16/BF16 weights, channels-last, CUDA graphs, optional torch.compile.
"""
from __future__ import annotations

import copy
import gc
import importlib.util
from dataclasses import dataclass

import torch
from torch.utils._pytree import tree_leaves, tree_map

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
HAS_TRITON = importlib.util.find_spec("triton") is not None


def _map(fn, x):
    return tree_map(lambda t: fn(t) if torch.is_tensor(t) else t, x)


def _tensors(x):
    return [t for t in tree_leaves(x) if torch.is_tensor(t)]


class Boosted:
    """Callable wrapper: `Boosted(model)(x)` runs the optimized model.

    `x` is a tensor, a tuple of tensors, or a dict of tensors (kwargs, e.g. Hugging Face inputs).
    Returned tensors are fresh copies, safe to keep across calls.
    """

    def __init__(self, model, precision="fp16", tune=True, channels_last=True, graphs=True, compile=False):
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required")
        torch.backends.cudnn.benchmark = tune
        torch.backends.cuda.matmul.allow_tf32 = tune
        torch.backends.cudnn.allow_tf32 = tune
        self.dtype, self.cl, self.graphs = DTYPES[precision], channels_last, graphs
        m = copy.deepcopy(model).eval().to("cuda", self.dtype)
        if channels_last:
            m = m.to(memory_format=torch.channels_last)
        if compile:
            m = torch.compile(m, mode="max-autotune-no-cudagraphs")
        self.m, self._cache = m, {}

    def _prep(self, x):
        def f(t):
            t = t.to("cuda", self.dtype) if t.is_floating_point() else t.to("cuda")
            return t.contiguous(memory_format=torch.channels_last) if self.cl and t.dim() == 4 else t

        return _map(f, x)

    def _fwd(self, x):
        if isinstance(x, dict):
            return self.m(**x)
        return self.m(*x) if isinstance(x, tuple) else self.m(x)

    def _capture(self, x):
        static = _map(torch.clone, x)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):  # warmup (also triggers compilation) off the capture stream
            for _ in range(3):
                self._fwd(static)
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = self._fwd(static)
        return g, static, out

    @torch.inference_mode()
    def __call__(self, x):
        x = self._prep(x)
        if not self.graphs:
            return self._fwd(x)
        key = tuple(t.shape for t in _tensors(x))  # one graph per input shape
        if key not in self._cache:
            self._cache[key] = self._capture(x)
        g, static, out = self._cache[key]
        for s, t in zip(_tensors(static), _tensors(x)):
            s.copy_(t)
        g.replay()
        return _map(torch.clone, out)


def boost(model, **kw) -> Boosted:
    return Boosted(model, **kw)


def bench(fn, x, warmup=10) -> float:
    """Mean milliseconds per call, GPU-timed."""
    for _ in range(warmup):
        fn(x)
    torch.cuda.synchronize()

    def run(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(n):
            fn(x)
        b.record()
        torch.cuda.synchronize()
        return a.elapsed_time(b) / n

    ms = run(5)
    return run(max(20, min(500, int(1000 / ms))))  # ~1 s of measurement


@dataclass
class Result:
    label: str
    ms: float | None  # None = stage failed, see note
    thr: float = 0.0  # samples / second
    mem_mb: float = 0.0
    err: float | None = None  # relative L2 error vs FP32 baseline output
    note: str = ""


def stages(precision="fp16", compile=False):
    p = precision.upper()
    base = dict(precision=precision, tune=True, channels_last=True)
    s = [
        ("FP32 eager (baseline)", dict(precision="fp32", tune=False, channels_last=False, graphs=False)),
        ("+ TF32 & cuDNN autotune", dict(precision="fp32", tune=True, channels_last=False, graphs=False)),
        (f"+ {p} & channels-last", dict(**base, graphs=False)),
        ("+ CUDA graphs", dict(**base, graphs=True)),
    ]
    if compile:
        s.append(("+ torch.compile", dict(**base, graphs=True, compile=True)))
    return s


def _first(out):
    return next(t for t in _tensors(out) if t.is_floating_point()).float()


def ladder(model, x, precision="fp16", compile=False):
    """Yield a Result per stage, each adding one optimization on top of the last."""
    batch = _tensors(x)[0].shape[0]
    x = _map(lambda t: t.to("cuda"), x)
    ref = None
    for label, cfg in stages(precision, compile):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            b = Boosted(model, **cfg)
            y = _first(b(x))
            if ref is None:
                ref = y
            err = ((y - ref).norm() / ref.norm().clamp_min(1e-12)).item()
            ms = bench(b, x)
            r = Result(label, ms, batch * 1000 / ms, torch.cuda.max_memory_allocated() / 2**20, err)
        except Exception as e:  # e.g. torch.compile without a C++ toolchain
            r = Result(label, None, note=f"{type(e).__name__}: {e}"[:160])
        b = None
        yield r
