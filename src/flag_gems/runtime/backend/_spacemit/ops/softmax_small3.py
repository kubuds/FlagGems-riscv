# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""wave133: softmax family over a SHORT middle axis (inner == 3) as a 1-D stream.

Measured problem (wave132, this board): the 2-D column walk that `_softmax_nonlast`
uses for a non-last dim costs 155 ms forward and 16.0 ms backward at
(200, 2560, 3) dim=1.  Every 3-wide row there goes through a masked 2-D load,
which this backend scalarises at ~39 ns per lane, and the element count does not
change that (K=3/4/8/16 all measured 155 ms forward).

Why a 1-D walk is possible: for a fixed outer index the whole [n_cols, 3] slab
is contiguous, and element i of the slab belongs to column i % 3.  One flat 1-D
load therefore carries all three columns; the per-column split is a lane pattern.
Three rules make it fast (all measured, probe2..probe9):
  * the pattern must be a compile-time constant - a vector `%` lowers to a
    scalarised integer division and cost 4.7 ms per pass.  A group of three
    BLOCK-wide chunks starts 3-aligned, so inside a group (lane + j*BLOCK) % 3
    folds to a constant.
  * `exp` of a select-derived (per-lane scalar) vector costs 10x what `exp` of a
    splat-shifted vector costs: 20.1 ms vs 8.8 ms for the same 3-accumulator
    pass.  The forward therefore shifts by ONE scalar max per call (mathematically
    identical to a per-column max - same shift in numerator and denominator) and
    keeps the per-column maxima only for the safety check.
  * a per-lane select is fine in a kernel body but poison inside a loop-carried
    accumulation (26.8 -> 3.6 ms), so the looping passes use only scalar-free
    `tl.where(cls == c, v, 0)` masks and the pass that needs the select (apply)
    runs one chunk per program with no loop.

Numerical guard: the shared shift is exact as long as no element of the call is
more than ~60 in log space below the call's maximum; beyond that a whole column
could underflow to zero.  After the max kernel the host checks that spread
(max - min over the per-column maxima, one .item()) and falls back to the column
walk when it is too wide, so the 1-D route never trades accuracy for speed.

Layout:
  forward:  _sm3_fwd_max   one program per outer  (loops, 3 max accumulators)
            host: M = max, spread check
            _sm3_fwd_sum   one program per outer  (loops, 3 sum accumulators)
            _sm3_fwd_apply one program per chunk  (rescale)
  backward: _sm3_bwd_stats one program per outer  (loops, 3 dot accumulators)
            _sm3_bwd_apply one program per chunk  (dx = y * (g - s[col]))

Gates: inner == 3, numel >= 65536, n_cols >= 8, f32/f16/bf16, contiguous.
Kill switch: FLAGGEMS_SPACEMIT_SM3=0.
"""

import os

import torch
import triton
import triton.language as tl

from ._dispatch import nested_dispatch
from .fastmath import exp_fast, exp_fast_lo
from .softmax_smalln import _exp_deg  # wave141: shared 16-bit exp degree

_KILL = "FLAGGEMS_SPACEMIT_SM3"
_MIN_N = 1 << 16
_LOOP_BLOCK = 256    # one program per outer index, loops over the slab
_GRID_BLOCK = 1024   # one program per chunk, no loop
_MAX_SPREAD = 60.0   # shared-shift guard; f32 underflow starts near 87


def sm3_enabled() -> bool:
    return os.environ.get(_KILL, "1") != "0"


def _inner_of(shape, dim):
    inner = 1
    for s in shape[dim + 1:]:
        inner *= s
    return inner


def _sm3_geom(inp, dim):
    d = dim % inp.ndim
    n_cols = inp.shape[d]
    k = _inner_of(inp.shape, d)
    outer = inp.numel() // (n_cols * k)
    return outer, n_cols, k


def _sm3_common_ok(inp, dim) -> bool:
    if not sm3_enabled() or inp.ndim < 2 or not inp.is_contiguous():
        return False
    if inp.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return False
    if _inner_of(inp.shape, dim % inp.ndim) != 3:
        return False
    outer, n_cols, k = _sm3_geom(inp, dim)
    if n_cols < 8 or inp.numel() < _MIN_N:
        return False
    return True


@triton.jit
def _sm3_fwd_max(X, MB, N, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * N * K
    total = N * K
    lanes = tl.arange(0, BLOCK)
    m0 = tl.full([BLOCK], float("-inf"), dtype=tl.float32)
    m1 = tl.full([BLOCK], float("-inf"), dtype=tl.float32)
    m2 = tl.full([BLOCK], float("-inf"), dtype=tl.float32)
    for off in range(0, total, 3 * BLOCK):
        for j in tl.static_range(3):
            idx = off + j * BLOCK + lanes
            mk = idx < total
            v = tl.load(X + base + idx, mask=mk, other=float("-inf")).to(tl.float32)
            cls = (lanes + j * BLOCK) % 3
            m0 = tl.maximum(m0, tl.where(cls == 0, v, float("-inf")))
            m1 = tl.maximum(m1, tl.where(cls == 1, v, float("-inf")))
            m2 = tl.maximum(m2, tl.where(cls == 2, v, float("-inf")))
    t0 = tl.max(m0, axis=0)
    t1 = tl.max(m1, axis=0)
    t2 = tl.max(m2, axis=0)
    kp = tl.arange(0, 4)
    tl.store(MB + pid * 4 + kp, tl.where(kp == 0, t0, tl.where(kp == 1, t1, t2)))


@triton.jit
def _sm3_fwd_sum(X, SB, M0, N, K: tl.constexpr, BLOCK: tl.constexpr,
                 DEG: tl.constexpr):
    """z[c] = sum over column c of exp(x - M0); M0 is one scalar for the launch."""
    pid = tl.program_id(0)
    base = pid * N * K
    total = N * K
    lanes = tl.arange(0, BLOCK)
    z0 = tl.zeros([BLOCK], dtype=tl.float32)
    z1 = tl.zeros([BLOCK], dtype=tl.float32)
    z2 = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, total, 3 * BLOCK):
        for j in tl.static_range(3):
            idx = off + j * BLOCK + lanes
            mk = idx < total
            v = tl.load(X + base + idx, mask=mk, other=float("-inf")).to(tl.float32)
            if DEG == 6:
                e = exp_fast(v - M0, 1)
            else:
                e = exp_fast_lo(v - M0, DEG)
            cls = (lanes + j * BLOCK) % 3
            z0 += tl.where(cls == 0, e, 0.0)
            z1 += tl.where(cls == 1, e, 0.0)
            z2 += tl.where(cls == 2, e, 0.0)
    t0 = tl.sum(z0, axis=0)
    t1 = tl.sum(z1, axis=0)
    t2 = tl.sum(z2, axis=0)
    kp = tl.arange(0, 4)
    tl.store(SB + pid * 4 + kp, tl.where(kp == 0, t0, tl.where(kp == 1, t1, t2)))


@triton.jit
def _sm3_fwd_apply(Y, X, SB, M0, N, K: tl.constexpr, BLOCK: tl.constexpr,
                   DEG: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    base = pid_m * N * K
    total = N * K
    lanes = tl.arange(0, BLOCK)
    i0 = 1.0 / tl.load(SB + pid_m * 4 + 0)
    i1 = 1.0 / tl.load(SB + pid_m * 4 + 1)
    i2 = 1.0 / tl.load(SB + pid_m * 4 + 2)
    start = pid_c * 3 * BLOCK
    for j in tl.static_range(3):
        idx = start + j * BLOCK + lanes
        mk = idx < total
        v = tl.load(X + base + idx, mask=mk, other=0.0).to(tl.float32)
        cls = (lanes + j * BLOCK) % 3
        ii = tl.where(cls == 0, i0, tl.where(cls == 1, i1, i2))
        if DEG == 6:
            y = exp_fast(v - M0, 1) * ii
        else:
            y = exp_fast_lo(v - M0, DEG) * ii
        tl.store(Y + base + idx, y.to(Y.dtype.element_ty), mask=mk)


@triton.jit
def _sm3_bwd_stats(O, G, SB, N, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * N * K
    total = N * K
    lanes = tl.arange(0, BLOCK)
    z0 = tl.zeros([BLOCK], dtype=tl.float32)
    z1 = tl.zeros([BLOCK], dtype=tl.float32)
    z2 = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, total, 3 * BLOCK):
        for j in tl.static_range(3):
            idx = off + j * BLOCK + lanes
            mk = idx < total
            v = tl.load(O + base + idx, mask=mk, other=0.0).to(tl.float32) * tl.load(
                G + base + idx, mask=mk, other=0.0
            ).to(tl.float32)
            cls = (lanes + j * BLOCK) % 3
            z0 += tl.where(cls == 0, v, 0.0)
            z1 += tl.where(cls == 1, v, 0.0)
            z2 += tl.where(cls == 2, v, 0.0)
    t0 = tl.sum(z0, axis=0)
    t1 = tl.sum(z1, axis=0)
    t2 = tl.sum(z2, axis=0)
    kp = tl.arange(0, 4)
    tl.store(SB + pid * 4 + kp, tl.where(kp == 0, t0, tl.where(kp == 1, t1, t2)))


@triton.jit
def _sm3_bwd_apply(D, O, G, SB, N, K: tl.constexpr, BLOCK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    base = pid_m * N * K
    total = N * K
    lanes = tl.arange(0, BLOCK)
    s0 = tl.load(SB + pid_m * 4 + 0)
    s1 = tl.load(SB + pid_m * 4 + 1)
    s2 = tl.load(SB + pid_m * 4 + 2)
    start = pid_c * 3 * BLOCK
    for j in tl.static_range(3):
        idx = start + j * BLOCK + lanes
        mk = idx < total
        o = tl.load(O + base + idx, mask=mk, other=0.0).to(tl.float32)
        g = tl.load(G + base + idx, mask=mk, other=0.0).to(tl.float32)
        cls = (lanes + j * BLOCK) % 3
        sc = tl.where(cls == 0, s0, tl.where(cls == 1, s1, s2))
        tl.store(D + base + idx, (o * (g - sc)).to(D.dtype.element_ty), mask=mk)


def sm3_forward(inp, out, dim):
    """Return `out` (softmax over a 3-wide middle axis) or None if not applicable."""
    if not _sm3_common_ok(inp, dim):
        return None
    if out.dtype != inp.dtype or not out.is_contiguous():
        return None
    outer, n_cols, k = _sm3_geom(inp, dim)
    nch = triton.cdiv(n_cols * k, 3 * _GRID_BLOCK)
    dev = inp.device
    mb = torch.empty((outer, 4), dtype=torch.float32, device=dev)
    sb = torch.empty((outer, 4), dtype=torch.float32, device=dev)
    deg = _exp_deg(out.dtype)
    with nested_dispatch(inp.numel()):
        _sm3_fwd_max[(outer,)](inp, mb, n_cols, k, BLOCK=_LOOP_BLOCK)
    cols = mb[:, :3]
    top = float(cols.max().item())
    spread = top - float(cols.min().item())
    if not (spread <= _MAX_SPREAD):  # also rejects NaN
        return None
    with nested_dispatch(inp.numel()):
        _sm3_fwd_sum[(outer,)](inp, sb, top, n_cols, k, BLOCK=_LOOP_BLOCK, DEG=deg)
        _sm3_fwd_apply[(outer, nch)](out, inp, sb, top, n_cols, k, BLOCK=_GRID_BLOCK,
                                     DEG=deg)
    return out


def sm3_backward(grad_output, output, dim, input_dtype, grad_input=None):
    """Return dx for softmax over a 3-wide middle axis, or None."""
    if not _sm3_common_ok(output, dim):
        return None
    if grad_output.shape != output.shape or grad_output.dtype != output.dtype:
        return None
    if input_dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return None
    g = grad_output.contiguous()
    outer, n_cols, k = _sm3_geom(output, dim)
    nch = triton.cdiv(n_cols * k, 3 * _GRID_BLOCK)
    dev = output.device
    if grad_input is None:
        dx = torch.empty_like(output, dtype=input_dtype)
    else:
        if not grad_input.is_contiguous():
            return None
        dx = grad_input
    sb = torch.empty((outer, 4), dtype=torch.float32, device=dev)
    with nested_dispatch(output.numel()):
        _sm3_bwd_stats[(outer,)](output, g, sb, n_cols, k, BLOCK=_LOOP_BLOCK)
        _sm3_bwd_apply[(outer, nch)](dx, output, g, sb, n_cols, k, BLOCK=_GRID_BLOCK)
    return dx
