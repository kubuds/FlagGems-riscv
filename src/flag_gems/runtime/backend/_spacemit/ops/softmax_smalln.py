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

"""wave135: softmax family over a SHORT NON-POW2 middle axis (5..31).

Same wall as wave133/134: a non-last softmax whose inner axis is short goes
through the 2-D column walk, and every column of it is a masked 2-D load that
this backend scalarises (~39 ns/lane).  (200, 2560, K) dim=1 costs 155-160 ms
for K = 5/6/7/12/20/24, and the element count does not move it.

pow2 K is already handled by `softmax_smallk` (a [R, K] reshape of a flat
1-D chunk) and K == 3 by `softmax_small3`.  A non-pow2 K cannot reshape (the
1-D tile must be a power of two AND divisible by K), so this module splits the
work by what each pass actually needs.  All four rules below were measured on
the board (probe scripts /tmp/w135_probe.py, /tmp/w135_probe2.py):

  * the REDUCTION passes read a strided 2-D tile [K2, R] (column on the slow
    axis, row on the fast axis, element (c, r) at c + r*K).  One load covers
    every column, the mask is the compile-time `cc < K`, and it runs at
    2.3 GB/s: 4.4 ms for the 10.2 MB slab at K=5 (the whole old call was 156).
    A flat 1-D + lane-mask form is faster still (2.8 ms) but needs one named
    accumulator per column, i.e. a generated kernel per K - not worth it.
  * the APPLY passes must NOT use the strided tile: a strided *store* costs
    60 ms on that same 10.2 MB (a strided load-only pass is 4.4, so the store
    is the whole bill).  They stream flat and contiguous, and get the
    per-column scalar from a small int8 class table: one BLOCK-wide row
    `cls[i] = (i + shift) % K` picked by `shift = start % K` (a scalar mod),
    then K2 `tl.where(cls == c, ...)` terms.  5.8 ms for read+write of the
    same slab at K=5 - 3.5 GB/s against a 9.6 GB/s stream ceiling.
  * the forward's max is ONE scalar for the whole call (a flat pass, 1.1 ms),
    not a per-column max.  The shift cancels between numerator and
    denominator, so a shared shift is exact; it only has to keep the sums
    from underflowing, and the host checks the resulting z instead of a
    per-column spread: any z <= 1e-30 (or NaN) falls back to the column walk.
  * one program per outer index for the reductions, and one program per
    (outer, NCH*BLOCK chunk) for the apply: the per-program fixed cost is
    ~7 us, so 2000 single-chunk programs would cost more than the data.

Gates: inner in 5..31 minus (2, 3, 4, 8, 16), numel >= 65536, n_cols >= 8,
outer >= 2, f32/f16/bf16, contiguous.  Kill switch: FLAGGEMS_SPACEMIT_SMN=0.
"""

import os

import torch
import triton
import triton.language as tl

from ._dispatch import nested_dispatch
from .fastmath import exp_fast

_KILL = "FLAGGEMS_SPACEMIT_SMN"
_MIN_N = 1 << 16
_KS = frozenset(range(5, 32)) - {8, 16}
_MAX_BLOCK = 1024
_MAX_NP = 16
_RED_R = 32       # rows per strided tile
_APPLY_BLOCK = 2048
_APPLY_NCH = 3
_Z_FLOOR = 1e-30  # a column sum below this (or NaN) falls back

_CLS = {}


def smn_enabled() -> bool:
    return os.environ.get(_KILL, "1") != "0"


def _inner_of(shape, dim):
    inner = 1
    for s in shape[dim + 1:]:
        inner *= s
    return inner


def _smn_geom(inp, dim):
    d = dim % inp.ndim
    n_cols = inp.shape[d]
    k = _inner_of(inp.shape, d)
    outer = inp.numel() // (n_cols * k)
    return outer, n_cols, k


def _smn_common_ok(inp, dim) -> bool:
    if not smn_enabled() or inp.ndim < 2 or not inp.is_contiguous():
        return False
    if inp.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return False
    if _inner_of(inp.shape, dim % inp.ndim) not in _KS:
        return False
    outer, n_cols, k = _smn_geom(inp, dim)
    if n_cols < 8 or outer < 2 or inp.numel() < _MIN_N:
        return False
    return True


def _cls_table(k, block, dev):
    key = (k, block, str(dev))
    t = _CLS.get(key)
    if t is None:
        s = torch.arange(k, dtype=torch.int32).view(k, 1)
        i = torch.arange(block, dtype=torch.int32).view(1, block)
        t = ((i + s) % k).to(torch.int8).contiguous().to(dev)
        _CLS[key] = t
    return t


@triton.jit
def _smn_max(X, MB, N, BLOCK: tl.constexpr, NP: tl.constexpr):
    """One scalar maximum for the whole call (shift only has to avoid underflow)."""
    pid = tl.program_id(0)
    lanes = tl.arange(0, BLOCK)
    acc = tl.full([BLOCK], float("-inf"), tl.float32)
    for off in range(pid * BLOCK, N, NP * BLOCK):
        idx = off + lanes
        v = tl.load(X + idx, mask=idx < N, other=float("-inf")).to(tl.float32)
        acc = tl.maximum(acc, v)
    tl.store(MB + pid, tl.max(acc, axis=0))


@triton.jit
def _smn_fwd_sum(X, ZB, NC, M0, K: tl.constexpr, K2: tl.constexpr, R: tl.constexpr):
    """z[c] = sum over rows of exp(x - M0), one program per outer index."""
    pid = tl.program_id(0)
    base = pid * NC * K
    cc = tl.arange(0, K2)
    rows = tl.arange(0, R)
    acc = tl.zeros([K2, R], tl.float32)
    nfull = NC - NC % R
    for r0 in range(0, nfull, R):
        off = cc[:, None] + (r0 + rows)[None, :] * K
        v = tl.load(X + base + off, mask=cc[:, None] < K, other=0.0).to(tl.float32)
        acc += exp_fast(v - M0, 1)
    if nfull < NC:
        rt = nfull + rows
        mk = (cc[:, None] < K) & (rt[None, :] < NC)
        off = cc[:, None] + rt[None, :] * K
        v = tl.load(X + base + off, mask=mk, other=float("-inf")).to(tl.float32)
        acc += exp_fast(v - M0, 1)
    tl.store(ZB + pid * K2 + cc, tl.sum(acc, axis=1))


@triton.jit
def _smn_bwd_stats(O, G, SB, NC, K: tl.constexpr, K2: tl.constexpr, R: tl.constexpr):
    """s[c] = sum over rows of y*g, one program per outer index."""
    pid = tl.program_id(0)
    base = pid * NC * K
    cc = tl.arange(0, K2)
    rows = tl.arange(0, R)
    acc = tl.zeros([K2, R], tl.float32)
    nfull = NC - NC % R
    for r0 in range(0, nfull, R):
        off = cc[:, None] + (r0 + rows)[None, :] * K
        v = tl.load(O + base + off, mask=cc[:, None] < K, other=0.0).to(tl.float32)
        v *= tl.load(G + base + off, mask=cc[:, None] < K, other=0.0).to(tl.float32)
        acc += v
    if nfull < NC:
        rt = nfull + rows
        mk = (cc[:, None] < K) & (rt[None, :] < NC)
        off = cc[:, None] + rt[None, :] * K
        v = tl.load(O + base + off, mask=mk, other=0.0).to(tl.float32)
        v *= tl.load(G + base + off, mask=mk, other=0.0).to(tl.float32)
        acc += v
    tl.store(SB + pid * K2 + cc, tl.sum(acc, axis=1))


@triton.jit
def _smn_apply_fwd(Y, X, CLS, ZB, NC, M0, K: tl.constexpr, K2: tl.constexpr,
                   BLOCK: tl.constexpr, NCH: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    base = pid_m * NC * K
    total = NC * K
    lanes = tl.arange(0, BLOCK)
    start = pid_c * NCH * BLOCK
    for j in tl.static_range(NCH):
        rel = start + j * BLOCK
        idx = rel + lanes
        mk = idx < total
        cls = tl.load(CLS + (rel % K) * BLOCK + lanes).to(tl.int32)
        s = tl.zeros([BLOCK], tl.float32)
        for c in tl.static_range(K2):
            s += tl.where(cls == c, 1.0 / tl.load(ZB + pid_m * K2 + c), 0.0)
        v = tl.load(X + base + idx, mask=mk, other=0.0).to(tl.float32)
        tl.store(Y + base + idx, (exp_fast(v - M0, 1) * s).to(Y.dtype.element_ty), mask=mk)


@triton.jit
def _smn_apply_bwd(D, O, G, CLS, SB, NC, K: tl.constexpr, K2: tl.constexpr,
                   BLOCK: tl.constexpr, NCH: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    base = pid_m * NC * K
    total = NC * K
    lanes = tl.arange(0, BLOCK)
    start = pid_c * NCH * BLOCK
    for j in tl.static_range(NCH):
        rel = start + j * BLOCK
        idx = rel + lanes
        mk = idx < total
        cls = tl.load(CLS + (rel % K) * BLOCK + lanes).to(tl.int32)
        sc = tl.zeros([BLOCK], tl.float32)
        for c in tl.static_range(K2):
            sc += tl.where(cls == c, tl.load(SB + pid_m * K2 + c), 0.0)
        o = tl.load(O + base + idx, mask=mk, other=0.0).to(tl.float32)
        g = tl.load(G + base + idx, mask=mk, other=0.0).to(tl.float32)
        tl.store(D + base + idx, (o * (g - sc)).to(D.dtype.element_ty), mask=mk)


def _apply_grid(nc_k):
    return triton.cdiv(nc_k, _APPLY_NCH * _APPLY_BLOCK)


def smn_forward(inp, out, dim):
    """Return `out` (softmax over a short non-pow2 middle axis) or None."""
    if not _smn_common_ok(inp, dim):
        return None
    if out.dtype != inp.dtype or not out.is_contiguous():
        return None
    outer, n_cols, k = _smn_geom(inp, dim)
    k2 = 1 << (k - 1).bit_length()
    dev = inp.device
    mb = torch.empty((_MAX_NP,), dtype=torch.float32, device=dev)
    zb = torch.empty((outer, k2), dtype=torch.float32, device=dev)
    cls = _cls_table(k, _APPLY_BLOCK, dev)
    with nested_dispatch(inp.numel()):
        _smn_max[(_MAX_NP,)](inp, mb, inp.numel(), BLOCK=_MAX_BLOCK, NP=_MAX_NP)
    top = float(mb.max().item())
    with nested_dispatch(inp.numel()):
        _smn_fwd_sum[(outer,)](inp, zb, n_cols, top, k, k2, R=_RED_R)
    zmin = float(zb[:, :k].min().item())
    if not (zmin > _Z_FLOOR):  # also rejects NaN
        return None
    with nested_dispatch(inp.numel()):
        _smn_apply_fwd[(outer, _apply_grid(n_cols * k))](
            out, inp, cls, zb, n_cols, top, k, k2,
            BLOCK=_APPLY_BLOCK, NCH=_APPLY_NCH)
    return out


def smn_backward(grad_output, output, dim, input_dtype, grad_input=None):
    """Return dx for softmax over a short non-pow2 middle axis, or None."""
    if not _smn_common_ok(output, dim):
        return None
    if grad_output.shape != output.shape or grad_output.dtype != output.dtype:
        return None
    if input_dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return None
    g = grad_output.contiguous()
    outer, n_cols, k = _smn_geom(output, dim)
    k2 = 1 << (k - 1).bit_length()
    dev = output.device
    if grad_input is None:
        dx = torch.empty_like(output, dtype=input_dtype)
    else:
        if not grad_input.is_contiguous():
            return None
        dx = grad_input
    sb = torch.empty((outer, k2), dtype=torch.float32, device=dev)
    cls = _cls_table(k, _APPLY_BLOCK, dev)
    with nested_dispatch(output.numel()):
        _smn_bwd_stats[(outer,)](output, g, sb, n_cols, k, k2, R=_RED_R)
        _smn_apply_bwd[(outer, _apply_grid(n_cols * k))](
            dx, output, g, cls, sb, n_cols, k, k2,
            BLOCK=_APPLY_BLOCK, NCH=_APPLY_NCH)
    return dx
