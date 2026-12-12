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

"""Direct-kernel binary fast paths for K3 (campaign 1012night, wave2b).

probe21 (1012night, f32, ms, gain = current-stack / direct):
  op           @1M (gain)   @2048^2 (gain)  @512x4096 (gain)   launch path
  add          0.635 (1.90) 2.649 (1.84)    1.165 (2.31)       default
  sub          0.583 (2.16) 2.473 (1.93)    1.241 (2.07)       default
  gt           1.047 (1.79) 4.211 (1.55)    1.999 (1.78)       nested
  lt           1.102 (1.70) 4.004 (1.63)    2.011 (1.74)       nested
  eq           0.981 (2.04) 4.224 (1.56)    1.973 (1.80)       nested
  clamp        0.471 (1.93) 1.729 (1.54)    0.841 (1.78)       default
  clamp_max    0.448 (2.01) 1.682 (1.59)    0.816 (1.79)       default
  clamp_min    0.442 (5.37) 1.837 (4.91)    0.822 (5.62)       default
  clamp_tensor 0.850 (2.14) 3.378 (1.97)    1.756 (2.12)       default
  where_self   1.254 (2.00) 5.254 (1.79)    2.610 (1.86)       nested
All rows bitwise-identical to the current stack (diff=0).

Key findings: pure memory-flow ops (add/sub/clamp family) saturate on the
default launcher path at BLOCK=8192 (nested adds overhead); comparison and
select kernels are compute/lowering-bound on this backend, so the nested
launcher path wins there (same kernel body, ~1.5-2x).  clamp_min was never
wired to nested before (default path; 5-9 ms / 4M) -> direct kernel is the
biggest single win of the batch (4.9-5.6x).

Fast-path gates: both operands tensors, same dtype in {f32, f16} (add/sub),
{f32, f16} (comparisons; scalar-compare variants NOT fast-pathed, they keep
the nested wrapper), clamp family f32/f16 with scalar bounds of int/float
type (clamp_tensor: f32/f16 all-tensor), where: bool condition + two tensors
same dtype.  alpha: every fast path (same-shape flat, out=, broadcast fold and periodic)
  keeps wave154's form -- f32 alpha, one rounding -- which reproduces the
  generic path's numbers bit for bit in f32/f16/bf16 (probe w224/1: 0 words
  differ over 6 shapes x 3 dtypes x 4 alphas, specials and odd n); aten rounds
  f16/bf16 alpha to the element dtype first and sits 1 ulp away at fractional
  alpha.  n >=
65536; contiguous only;
otherwise fall back to the elemwise_nested wrappers (previous behaviour).
Kill switches: FLAGGEMS_SPACEMIT_BINARY_FAST=0 or FLAGGEMS_SPACEMIT_NESTED=0.

Campaign 1013pm (wave2d) correction for the bool-output comparison family:
  * ALL bool-output comparisons (gt/lt/eq/ge/le/ne + scalar variants + the
    alias family) now write the predicate as a BYTE through a uint8 view of
    the bool buffer, and use the DEFAULT launcher at BLOCK 32768.  The
    previous form (direct i1 store, nested launch) was ~3x slower: spine
    PtrAnalysis cannot rewrite that predicate store ("PtrAnalysis: storeOp
    cannot be rewritten"), leaving a slow per-element path.  Measured f32:
    ge_scalar 2048^2 4.37 -> 1.01 ms (torch 1.93); ge 2048^2 5.09 -> 1.78
    (torch 3.28); 1M scalar 1.32 -> 0.31, 1M tensor 1.32 -> 0.47.  Inplace
    and float-output paths are unchanged by this batch.
"""

import os

import torch
import triton
import triton.language as tl

from flag_gems.runtime.backend._spacemit.ops import elemwise_nested as _en
from flag_gems.runtime.backend._spacemit.ops import where as _vw
from flag_gems.runtime.backend._spacemit.ops._dispatch import nested_dispatch
from flag_gems.ops.clamp import (
    clamp as _c_clamp,
    clamp_tensor as _c_clamp_tensor,
    clamp_min as _c_clamp_min,
    clamp_min_ as _c_clamp_min_,
    clamp_min_tensor as _c_clamp_min_tensor,
    clamp_max_tensor as _c_clamp_max_tensor,
)
from flag_gems.ops.clamp_max import clamp_max as _c_clamp_max

_BLOCK = 8192
_MIN_N = 1 << 16
_CMP_BLOCK = 1 << 15  # bool-output comparisons: default launch, byte stores

_FLT2 = (torch.float32, torch.float16)
_FLT3 = (torch.float32, torch.float16, torch.bfloat16)


def _fast_enabled() -> bool:
    return (
        os.environ.get("FLAGGEMS_SPACEMIT_BINARY_FAST", "1") != "0"
        and os.environ.get("FLAGGEMS_SPACEMIT_NESTED", "1") != "0"
    )


def _ok2(A, B, dtypes=_FLT2, min_n=_MIN_N) -> bool:
    return (
        isinstance(A, torch.Tensor)
        and isinstance(B, torch.Tensor)
        and A.shape == B.shape
        and A.dtype == B.dtype
        and A.dtype in dtypes
        and A.is_contiguous()
        and B.is_contiguous()
        and A.numel() >= min_n
    )


def _ok2_arith(A, B, alpha) -> bool:
    """wave220/223/224: same-shape add/sub gates, all three float dtypes.

    The flat kernels reproduce the generic elemwise_nested path bit for bit at
    every alpha (probe w224/1: 6 shapes x 3 dtypes x 4 alphas + specials + odd
    n, 0 words differ), so opening bf16 changes no numbers -- it only stops
    bf16 alpha != 1 in-place/out= from falling back to the generic kernel (and,
    for out=, from paying an extra copy).

    aten is not the oracle: its f16/bf16 kernel rounds alpha to the element
    dtype first, so at fractional alpha it differs from the generic path by
    1 ulp on ~30-37% of the elements (probe w224/1, alpha 1.7/-1.3), while at
    alpha 2.0/0.5 all three agree exactly.
    """
    return _ok2(A, B, dtypes=_FLT3)


def _ok1(A, dtypes=_FLT2) -> bool:
    return (
        isinstance(A, torch.Tensor)
        and A.dtype in dtypes
        and not A.is_complex()
        and A.is_contiguous()
        and A.numel() >= _MIN_N
    )


def _ok1c(A) -> bool:
    """wave168: clamp-family gate.  bf16 joins f32/f16: bf16 -> f32 is
    lossless, every bound compare sees the same real numbers, and clamp/max/min
    return one of the input words -- the store back to bf16 is exact, so the
    f32 kernels are bitwise identical for bf16 too (probe w168/2)."""
    return _ok1(A, dtypes=_FLT3)


def _scalar(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _bcast_pair(A, B) -> bool:
    """Cheap guard for the broadcast-only alpha paths: same-shape pairs belong
    to the flat kernels (or the generic path) and must not pay the fold walk."""
    return (
        isinstance(A, torch.Tensor)
        and isinstance(B, torch.Tensor)
        and tuple(A.shape) != tuple(B.shape)
    )


def _nan_scalar(v) -> bool:
    """A NaN scalar bound (Python float or 0-dim tensor).  aten's scalar clamp
    treats this specially: with both bounds present every element becomes NaN,
    with only one bound the NaN is ignored and the input passes through.  The
    generic pointwise kernels encode both rules, so a NaN bound is never handed
    to a scalar fast kernel.
    """
    if isinstance(v, float):
        return v != v
    if isinstance(v, torch.Tensor) and v.dim() == 0:
        return v.dtype.is_floating_point and bool(torch.isnan(v).item())
    return False


def _sct0(v) -> bool:
    """A 0-dim tensor operand.

    Torch's wrapped-number rule makes a 0-dim tensor equivalent to a Python
    scalar for promotion and value, so the scalar kernel applies; the pointwise
    broadcast path instead builds a rank-2 i64 addptr that PtrAnalysis refuses
    and runs per lane (add 4096x4096 f32 + 0-dim 57.96 ms against 8.88 for the
    scalar kernel, probe w161/5).
    """
    return (
        isinstance(v, torch.Tensor)
        and v.dim() == 0
        and v.dtype
        in (
            torch.float32,
            torch.float16,
            torch.bfloat16,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        )
    )


def _sct_float(v):
    """A 0-dim tensor bound as an exact Python float, or None.

    Torch's wrapped-number rule makes a 0-dim tensor value-equal to a scalar
    bound, so the scalar clamp kernel applies (the broadcast nd fold keeps
    1.5-2.2x more per-element work for the same answer).  Rounding the bound to
    the tensor dtype -- what the tensor-bound path does -- cannot change the
    stored result: the input words already sit on the dtype lattice and
    rounding is monotone, so ``round(clamp(x, v)) == clamp(x, round(v))``.
    int bounds past 2**24 lose bits in the f32 kernel argument and stay on the
    generic path.
    """
    if not _sct0(v):
        return None
    if v.dtype.is_floating_point:
        return float(v.item())
    i = int(v.item())
    return float(i) if abs(i) <= (1 << 24) else None


def _sct_fast(A, B) -> bool:
    """A is a float tensor on the proven scalar path, B is a 0-dim tensor."""
    return (
        isinstance(A, torch.Tensor)
        and A.dtype in _FLT3
        and A.is_contiguous()
        and A.numel() >= _MIN_N
        and _sct0(B)
    )


def _sct_first(A, B) -> bool:
    """A is a 0-dim tensor, B is a float tensor on the proven scalar path.

    With the 0-dim operand first the broadcast pointwise path is both slow
    (sub 16.8M f32 s0-x 57.8 ms against 9.0 for the scalar entry, probe
    w162/3) and, for a mixed-dtype 0-dim, wrong: an f32 0-dim against an f16
    tensor is computed in f32 and loses the wrapped-number cast (109k of 1M
    elements differ from aten), while the scalar entry after
    ``A.to(B.dtype).item()`` is bit-exact.
    """
    return (
        _sct0(A)
        and isinstance(B, torch.Tensor)
        and B.dtype in _FLT3
        and B.is_contiguous()
        and B.numel() >= _MIN_N
    )


# --- kernels -----------------------------------------------------------------


@triton.jit
def _add_kernel(x_ptr, y_ptr, o_ptr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(o_ptr + offs, tl.load(x_ptr + offs) + tl.load(y_ptr + offs))


@triton.jit
def _add_kernel_m(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(o_ptr + offs, tl.load(x_ptr + offs, mask=m) + tl.load(y_ptr + offs, mask=m), mask=m)


@triton.jit
def _sub_kernel(x_ptr, y_ptr, o_ptr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(o_ptr + offs, tl.load(x_ptr + offs) - tl.load(y_ptr + offs))


@triton.jit
def _sub_kernel_m(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(o_ptr + offs, tl.load(x_ptr + offs, mask=m) - tl.load(y_ptr + offs, mask=m), mask=m)


# alpha-carrying twins, used only by the same-shape out= entry when alpha != 1
# (wave154: f32 16.8M 9.3 ms against 23.6 for generic add + copy, f16 7.1
# against 23.7).  wave223 keeps this form exactly as it was: it multiplies by
# the f32 alpha and rounds once, which is what the generic elemwise_nested path
# does (probe w223/16: 0 words differ at f16/bf16 alpha 1.7), and the repo's
# f64-tolerance tests are written against that accuracy.  aten instead rounds
# alpha to the element dtype and rounds the product first -- those two differ by
# 1 ulp -- so the flat path is left exactly as it was and the broadcast paths
# reuse its arithmetic (f32 alpha) rather than changing anybody's numbers.


@triton.jit
def _add_alpha_kernel(x_ptr, y_ptr, o_ptr, alpha, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    y = tl.load(y_ptr + offs)
    tl.store(o_ptr + offs, x + y * alpha)


@triton.jit
def _add_alpha_kernel_m(x_ptr, y_ptr, o_ptr, n, alpha, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = tl.load(y_ptr + offs, mask=m)
    tl.store(o_ptr + offs, x + y * alpha, mask=m)


@triton.jit
def _sub_alpha_kernel(x_ptr, y_ptr, o_ptr, alpha, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    y = tl.load(y_ptr + offs)
    tl.store(o_ptr + offs, x - y * alpha)


@triton.jit
def _sub_alpha_kernel_m(x_ptr, y_ptr, o_ptr, n, alpha, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = tl.load(y_ptr + offs, mask=m)
    tl.store(o_ptr + offs, x - y * alpha, mask=m)


@triton.jit
def _gt_kernel(x_ptr, y_ptr, o_ptr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    y = tl.load(y_ptr + offs)
    tl.store(o_ptr + offs, (x.to(tl.float32) > y).to(o_ptr.dtype.element_ty))


@triton.jit
def _gt_kernel_m(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = tl.load(y_ptr + offs, mask=m)
    tl.store(o_ptr + offs, (x.to(tl.float32) > y).to(o_ptr.dtype.element_ty), mask=m)


@triton.jit
def _lt_kernel(x_ptr, y_ptr, o_ptr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    y = tl.load(y_ptr + offs)
    tl.store(o_ptr + offs, (x.to(tl.float32) < y).to(o_ptr.dtype.element_ty))


@triton.jit
def _lt_kernel_m(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = tl.load(y_ptr + offs, mask=m)
    tl.store(o_ptr + offs, (x.to(tl.float32) < y).to(o_ptr.dtype.element_ty), mask=m)


@triton.jit
def _eq_kernel(x_ptr, y_ptr, o_ptr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    y = tl.load(y_ptr + offs)
    tl.store(o_ptr + offs, (x.to(tl.float32) == y.to(tl.float32)).to(o_ptr.dtype.element_ty))


@triton.jit
def _eq_kernel_m(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = tl.load(y_ptr + offs, mask=m)
    tl.store(o_ptr + offs, (x.to(tl.float32) == y.to(tl.float32)).to(o_ptr.dtype.element_ty), mask=m)


# wave166: the backend's plain tl.maximum/tl.minimum lower to fmax/fmin, so a
# NaN input was replaced by the bound.  Every aten clamp kernel keeps the NaN.
# propagate_nan=ALL is exact but slow on the hot scalar-bound kernels (a NaN
# 16.8M clamp: 6.2 -> 9.0 ms f32, 5.1 -> 8.3 f16, probe w166/7); there the
# cheaper `where(x != x, x, y)` fix costs 9%/17% and is just as exact, because
# a NaN *bound* never reaches a scalar kernel (_nan_scalar / _clamp_route).
# The tensor-bound kernels keep ALL: their bounds can be NaN elementwise and
# ALL handles that in the same instruction (f32 costs nothing, probe w166/6).
@triton.jit
def _pmax(x, y):
    return tl.maximum(x, y, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _pmin(x, y):
    return tl.minimum(x, y, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _nan_keep(x, y):
    return tl.where(x != x, x, y)


# wave167: an f16 compare can stay in f16.  f16 -> f32 is exact, so every
# comparison sees the same pair of real numbers and clamp/max/min return one of
# the input words -- no rounding happens on this path.  Dropping the converts
# is worth 1.5-1.7x on f16 (16.8M public entry vs the wave166 kernel: clamp_t3
# 10.6 -> 6.2 ms, maximum 8.1 -> 5.3, minimum 8.2 -> 5.3, clamp_min 7.4 ->
# 4.9, probe w167/4).  bf16 does *not* profit (native compares are lowered
# through a different path: 0.91x on maximum, 1.00x on clamp_t3) and f32 is
# unchanged, so NAT is set only for float16.  The f16 native form is bitwise
# identical to the wave166 f32 form on a 4M NaN/inf/-0 battery (probe w167/3).
@triton.jit
def _nan_max(x, y):
    r = tl.where(x != x, x, tl.where(y != y, y, tl.maximum(x, y)))
    return tl.where(x == y, y, r)  # ties take b (probe w161/10: n>=256 vectorised)


@triton.jit
def _nan_min(x, y):
    r = tl.where(x != x, x, tl.where(y != y, y, tl.minimum(x, y)))
    return tl.where(x == y, y, r)


@triton.jit
def _clamp3(x, lo, hi):
    """min(max(x, lo), hi) with aten's NaN rules for tensor bounds."""
    t = tl.where(x != x, x, tl.where(lo != lo, lo, tl.maximum(lo, x)))
    return tl.where(t != t, t, tl.where(hi != hi, hi, tl.minimum(hi, t)))


@triton.jit
def _clamp_kernel(x_ptr, o_ptr, lo, hi, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    xf = x.to(tl.float32)
    y = _nan_keep(xf, tl.minimum(hi, tl.maximum(lo, xf)))
    tl.store(o_ptr + offs, y.to(o_ptr.dtype.element_ty))


@triton.jit
def _clamp_kernel_m(x_ptr, o_ptr, lo, hi, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    xf = x.to(tl.float32)
    y = _nan_keep(xf, tl.minimum(hi, tl.maximum(lo, xf)))
    tl.store(o_ptr + offs, y.to(o_ptr.dtype.element_ty), mask=m)


@triton.jit
def _clamp_max_kernel(x_ptr, o_ptr, hi, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    xf = x.to(tl.float32)
    y = _nan_keep(xf, tl.minimum(hi, xf))
    tl.store(o_ptr + offs, y.to(o_ptr.dtype.element_ty))


@triton.jit
def _clamp_max_kernel_m(x_ptr, o_ptr, hi, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    xf = x.to(tl.float32)
    y = _nan_keep(xf, tl.minimum(hi, xf))
    tl.store(o_ptr + offs, y.to(o_ptr.dtype.element_ty), mask=m)


@triton.jit
def _clamp_min_kernel(x_ptr, o_ptr, lo, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    xf = x.to(tl.float32)
    y = _nan_keep(xf, tl.maximum(lo, xf))
    tl.store(o_ptr + offs, y.to(o_ptr.dtype.element_ty))


@triton.jit
def _clamp_min_kernel_m(x_ptr, o_ptr, lo, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    xf = x.to(tl.float32)
    y = _nan_keep(xf, tl.maximum(lo, xf))
    tl.store(o_ptr + offs, y.to(o_ptr.dtype.element_ty), mask=m)


@triton.jit
def _clamp_t3_kernel(x_ptr, lo_ptr, hi_ptr, o_ptr, BLOCK: tl.constexpr,
                     NAT: tl.constexpr = False):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    lo = tl.load(lo_ptr + offs)
    hi = tl.load(hi_ptr + offs)
    if NAT:
        tl.store(o_ptr + offs, _clamp3(x, lo, hi))
    else:
        y = tl.minimum(tl.maximum(lo.to(tl.float32), x.to(tl.float32),
                                  propagate_nan=tl.PropagateNan.ALL),
                       hi.to(tl.float32), propagate_nan=tl.PropagateNan.ALL)
        tl.store(o_ptr + offs, y.to(o_ptr.dtype.element_ty))


@triton.jit
def _clamp_t3_kernel_m(x_ptr, lo_ptr, hi_ptr, o_ptr, n, BLOCK: tl.constexpr,
                       NAT: tl.constexpr = False):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    lo = tl.load(lo_ptr + offs, mask=m)
    hi = tl.load(hi_ptr + offs, mask=m)
    if NAT:
        tl.store(o_ptr + offs, _clamp3(x, lo, hi), mask=m)
    else:
        y = tl.minimum(tl.maximum(lo.to(tl.float32), x.to(tl.float32),
                                  propagate_nan=tl.PropagateNan.ALL),
                       hi.to(tl.float32), propagate_nan=tl.PropagateNan.ALL)
        tl.store(o_ptr + offs, y.to(o_ptr.dtype.element_ty), mask=m)


@triton.jit
def _clamp_t2_min_kernel(x_ptr, lo_ptr, o_ptr, BLOCK: tl.constexpr,
                         NAT: tl.constexpr = False):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    lo = tl.load(lo_ptr + offs)
    if NAT:
        y = tl.maximum(lo, x, propagate_nan=tl.PropagateNan.ALL)
        tl.store(o_ptr + offs, y)
    else:
        y = _pmax(lo, x.to(tl.float32))
        tl.store(o_ptr + offs, y.to(o_ptr.dtype.element_ty))


@triton.jit
def _clamp_t2_min_kernel_m(x_ptr, lo_ptr, o_ptr, n, BLOCK: tl.constexpr,
                           NAT: tl.constexpr = False):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    lo = tl.load(lo_ptr + offs, mask=m)
    if NAT:
        y = tl.maximum(lo, x, propagate_nan=tl.PropagateNan.ALL)
        tl.store(o_ptr + offs, y, mask=m)
    else:
        y = _pmax(lo, x.to(tl.float32))
        tl.store(o_ptr + offs, y.to(o_ptr.dtype.element_ty), mask=m)


@triton.jit
def _clamp_t2_max_kernel(x_ptr, hi_ptr, o_ptr, BLOCK: tl.constexpr,
                         NAT: tl.constexpr = False):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    hi = tl.load(hi_ptr + offs)
    if NAT:
        y = tl.minimum(hi, x, propagate_nan=tl.PropagateNan.ALL)
        tl.store(o_ptr + offs, y)
    else:
        y = _pmin(hi, x.to(tl.float32))
        tl.store(o_ptr + offs, y.to(o_ptr.dtype.element_ty))


@triton.jit
def _clamp_t2_max_kernel_m(x_ptr, hi_ptr, o_ptr, n, BLOCK: tl.constexpr,
                           NAT: tl.constexpr = False):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    hi = tl.load(hi_ptr + offs, mask=m)
    if NAT:
        y = tl.minimum(hi, x, propagate_nan=tl.PropagateNan.ALL)
        tl.store(o_ptr + offs, y, mask=m)
    else:
        y = _pmin(hi, x.to(tl.float32))
        tl.store(o_ptr + offs, y.to(o_ptr.dtype.element_ty), mask=m)


@triton.jit
def _where_kernel(c_ptr, x_ptr, y_ptr, o_ptr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    c = tl.load(c_ptr + offs) != 0
    a = tl.load(x_ptr + offs)
    b = tl.load(y_ptr + offs)
    tl.store(o_ptr + offs, tl.where(c, a, b))


@triton.jit
def _where_kernel_m(c_ptr, x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    c = tl.load(c_ptr + offs, mask=m) != 0
    a = tl.load(x_ptr + offs, mask=m)
    b = tl.load(y_ptr + offs, mask=m)
    tl.store(o_ptr + offs, tl.where(c, a, b), mask=m)


def _launch2(kern, kern_m, A, B, out, nest=False, blk=None, **ck):
    blk = _BLOCK if blk is None else blk
    n = out.numel()
    grid = (triton.cdiv(n, blk),)
    if n % blk == 0:
        call = lambda: kern[grid](A, B, out, BLOCK=blk, **ck)
    else:
        call = lambda: kern_m[grid](A, B, out, n, BLOCK=blk, **ck)
    if nest:
        with nested_dispatch(n):
            call()
    else:
        call()
    return out


def _launch2a(kern, kern_m, A, B, out, alpha, blk=None):
    """_launch2's alpha-carrying twin (out= with alpha != 1)."""
    blk = _BLOCK if blk is None else blk
    n = out.numel()
    grid = (triton.cdiv(n, blk),)
    if n % blk == 0:
        kern[grid](A, B, out, alpha, BLOCK=blk)
    else:
        kern_m[grid](A, B, out, n, alpha, BLOCK=blk)
    return out


def _launch1(kern, kern_m, A, out, post=(), nest=False):
    n = out.numel()
    grid = (triton.cdiv(n, _BLOCK),)
    if n % _BLOCK == 0:
        call = lambda: kern[grid](A, out, *post, BLOCK=_BLOCK)
    else:
        call = lambda: kern_m[grid](A, out, *post, n, BLOCK=_BLOCK)
    if nest:
        with nested_dispatch(n):
            call()
    else:
        call()
    return out


def _launch_cmp2(kern, kern_m, A, B, out=None):
    """Bool-output comparison launch (campaign 1013pm wave2d).

    The spine backend does not vectorise a direct i1 store into the bool
    buffer, so the predicate is written as a byte via a uint8 view (see the
    module docstring).  Measured best with the DEFAULT launcher at
    BLOCK=32768; nested dispatch loses for byte stores.
    """
    if out is None:
        out = torch.empty_like(A, dtype=torch.bool)
    cell = out.view(torch.uint8)
    n = out.numel()
    grid = (triton.cdiv(n, _CMP_BLOCK),)
    if n % _CMP_BLOCK == 0:
        kern[grid](A, B, cell, BLOCK=_CMP_BLOCK)
    else:
        kern_m[grid](A, B, cell, n, BLOCK=_CMP_BLOCK)
    return out


def _launch_cmp1(kern, kern_m, A, v, out=None):
    """Scalar-comparison counterpart of _launch_cmp2."""
    if out is None:
        out = torch.empty_like(A, dtype=torch.bool)
    cell = out.view(torch.uint8)
    n = out.numel()
    grid = (triton.cdiv(n, _CMP_BLOCK),)
    if n % _CMP_BLOCK == 0:
        kern[grid](A, cell, v, BLOCK=_CMP_BLOCK)
    else:
        kern_m[grid](A, cell, v, n, BLOCK=_CMP_BLOCK)
    return out


# --- add / sub ---------------------------------------------------------------


def add(A, B, *, alpha=1):
    if _fast_enabled() and _scalar(alpha) and _sct_first(A, B):
        return _en.add(A.to(B.dtype).item(), B, alpha=alpha)
    if _fast_enabled() and _scalar(alpha) and _sct_fast(A, B):
        return _en.add(A, B.to(A.dtype).item(), alpha=alpha)
    if _fast_enabled() and alpha == 1 and _ok2_arith(A, B, alpha):
        return _launch2(_add_kernel, _add_kernel_m, A, B, torch.empty_like(A))
    if _fast_enabled() and _scalar(alpha) and alpha != 1 and _ok2_arith(A, B, alpha):
        return _launch2a(
            _add_alpha_kernel, _add_alpha_kernel_m, A, B, torch.empty_like(A), alpha
        )
    if _fast_enabled() and _scalar(alpha) and _bcast_pair(A, B):
        o = _as_bc_rep_try(A, B, 0, alpha=alpha)
        if o is None:
            o = _as_bc_try(A, B, 0, alpha=alpha)
        if o is not None:
            return o
    return _en.add(A, B, alpha=alpha)


def add_(A, B, *, alpha=1):
    if _fast_enabled() and _scalar(alpha) and _sct_fast(A, B):
        _en.add_(A, B.to(A.dtype).item(), alpha=alpha)
        return A
    if _fast_enabled() and _scalar(alpha) and _ok2_arith(A, B, alpha):
        if alpha == 1:
            _launch2(_add_kernel, _add_kernel_m, A, B, A)
        else:
            _launch2a(_add_alpha_kernel, _add_alpha_kernel_m, A, B, A, alpha)
        return A
    if _fast_enabled() and _scalar(alpha) and _bcast_pair(A, B):
        if (
            _as_bc_rep_try(A, B, 0, out=A, alpha=alpha) is not None
            or _as_bc_try(A, B, 0, out=A, alpha=alpha) is not None
        ):
            return A
    return _en.add_(A, B, alpha=alpha)


def sub(A, B, *, alpha=1):
    if _fast_enabled() and _scalar(alpha) and _sct_first(A, B):
        return _en.sub(A.to(B.dtype).item(), B, alpha=alpha)
    if _fast_enabled() and _scalar(alpha) and _sct_fast(A, B):
        return _en.sub(A, B.to(A.dtype).item(), alpha=alpha)
    if _fast_enabled() and alpha == 1 and _ok2_arith(A, B, alpha):
        return _launch2(_sub_kernel, _sub_kernel_m, A, B, torch.empty_like(A))
    if _fast_enabled() and _scalar(alpha) and alpha != 1 and _ok2_arith(A, B, alpha):
        return _launch2a(
            _sub_alpha_kernel, _sub_alpha_kernel_m, A, B, torch.empty_like(A), alpha
        )
    if _fast_enabled() and _scalar(alpha) and _bcast_pair(A, B):
        o = _as_bc_rep_try(A, B, 1, alpha=alpha)
        if o is None:
            o = _as_bc_try(A, B, 1, alpha=alpha)
        if o is not None:
            return o
    return _en.sub(A, B, alpha=alpha)


def sub_(A, B, *, alpha=1):
    if _fast_enabled() and _scalar(alpha) and _sct_fast(A, B):
        _en.sub_(A, B.to(A.dtype).item(), alpha=alpha)
        return A
    if _fast_enabled() and _scalar(alpha) and _ok2_arith(A, B, alpha):
        if alpha == 1:
            _launch2(_sub_kernel, _sub_kernel_m, A, B, A)
        else:
            _launch2a(_sub_alpha_kernel, _sub_alpha_kernel_m, A, B, A, alpha)
        return A
    if _fast_enabled() and _scalar(alpha) and _bcast_pair(A, B):
        if (
            _as_bc_rep_try(A, B, 1, out=A, alpha=alpha) is not None
            or _as_bc_try(A, B, 1, out=A, alpha=alpha) is not None
        ):
            return A
    return _en.sub_(A, B, alpha=alpha)


def subtract(A, B, *, alpha=1):
    if _fast_enabled() and _scalar(alpha) and _sct_first(A, B):
        return _en.subtract(A.to(B.dtype).item(), B, alpha=alpha)
    if _fast_enabled() and _scalar(alpha) and _sct_fast(A, B):
        return _en.subtract(A, B.to(A.dtype).item(), alpha=alpha)
    if _fast_enabled() and alpha == 1 and _ok2_arith(A, B, alpha):
        return _launch2(_sub_kernel, _sub_kernel_m, A, B, torch.empty_like(A))
    if _fast_enabled() and _scalar(alpha) and alpha != 1 and _ok2_arith(A, B, alpha):
        return _launch2a(
            _sub_alpha_kernel, _sub_alpha_kernel_m, A, B, torch.empty_like(A), alpha
        )
    if _fast_enabled() and _scalar(alpha) and _bcast_pair(A, B):
        o = _as_bc_rep_try(A, B, 1, alpha=alpha)
        if o is None:
            o = _as_bc_try(A, B, 1, alpha=alpha)
        if o is not None:
            return o
    return _en.subtract(A, B, alpha=alpha)


def subtract_(A, B, *, alpha=1):
    if _fast_enabled() and _scalar(alpha) and _sct_fast(A, B):
        _en.subtract_(A, B.to(A.dtype).item(), alpha=alpha)
        return A
    if _fast_enabled() and _scalar(alpha) and _ok2_arith(A, B, alpha):
        if alpha == 1:
            _launch2(_sub_kernel, _sub_kernel_m, A, B, A)
        else:
            _launch2a(_sub_alpha_kernel, _sub_alpha_kernel_m, A, B, A, alpha)
        return A
    if _fast_enabled() and _scalar(alpha) and _bcast_pair(A, B):
        if (
            _as_bc_rep_try(A, B, 1, out=A, alpha=alpha) is not None
            or _as_bc_try(A, B, 1, out=A, alpha=alpha) is not None
        ):
            return A
    return _en.subtract_(A, B, alpha=alpha)


# --- out= variants (wave154) -------------------------------------------------
# This build has no CPU kernel for aten::add.out / sub.out / subtract.out: the
# call lands on the composite TensorIterator path, which runs f16 at 1.9 GB/s
# against 19.6 for the direct kernel (f32 15.0 vs 22.2).  The gate mirrors
# _ok2 plus a writable contiguous out; anything else (mixed dtype, broadcast,
# strided out) is computed by the same generic add/sub used by the no-out entry
# and copied into out, so no dtype loses a working route.


def _ok_out(A, B, out, alpha) -> bool:
    return (
        _fast_enabled()
        and _scalar(alpha)
        and _ok2_arith(A, B, alpha)
        and isinstance(out, torch.Tensor)
        and out.dtype == A.dtype
        and out.shape == A.shape
        and out.is_contiguous()
    )


def add_out(A, B, *, alpha=1, out):
    if _ok_out(A, B, out, alpha):
        if alpha == 1:
            return _launch2(_add_kernel, _add_kernel_m, A, B, out)
        return _launch2a(_add_alpha_kernel, _add_alpha_kernel_m, A, B, out, alpha)
    if _fast_enabled() and _scalar(alpha) and _bcast_pair(A, B):
        if (
            _as_bc_rep_try(A, B, 0, out=out, alpha=alpha) is not None
            or _as_bc_try(A, B, 0, out=out, alpha=alpha) is not None
        ):
            return out
    # wave162: route through the module entry so a 0-dim first operand gets
    # the scalar path too, then copy (no new behaviour for the other shapes).
    out.copy_(add(A, B, alpha=alpha))
    return out


def sub_out(A, B, *, alpha=1, out):
    if _ok_out(A, B, out, alpha):
        if alpha == 1:
            return _launch2(_sub_kernel, _sub_kernel_m, A, B, out)
        return _launch2a(_sub_alpha_kernel, _sub_alpha_kernel_m, A, B, out, alpha)
    if _fast_enabled() and _scalar(alpha) and _bcast_pair(A, B):
        if (
            _as_bc_rep_try(A, B, 1, out=out, alpha=alpha) is not None
            or _as_bc_try(A, B, 1, out=out, alpha=alpha) is not None
        ):
            return out
    out.copy_(sub(A, B, alpha=alpha))
    return out


def subtract_out(A, B, *, alpha=1, out):
    if _ok_out(A, B, out, alpha):
        if alpha == 1:
            return _launch2(_sub_kernel, _sub_kernel_m, A, B, out)
        return _launch2a(_sub_alpha_kernel, _sub_alpha_kernel_m, A, B, out, alpha)
    if _fast_enabled() and _scalar(alpha) and _bcast_pair(A, B):
        if (
            _as_bc_rep_try(A, B, 1, out=out, alpha=alpha) is not None
            or _as_bc_try(A, B, 1, out=out, alpha=alpha) is not None
        ):
            return out
    out.copy_(subtract(A, B, alpha=alpha))
    return out


# --- comparisons (nested launcher path wins for these kernels) ---------------


def gt(A, B):
    if _fast_enabled():
        if _ok2(A, B):
            return _launch_cmp2(_gt_kernel, _gt_kernel_m, A, B)
        o = _cmp_bc_try(A, B, 4)
        if o is not None:
            return o
    return _en.gt(A, B)


def lt(A, B):
    if _fast_enabled():
        if _ok2(A, B):
            return _launch_cmp2(_lt_kernel, _lt_kernel_m, A, B)
        o = _cmp_bc_try(A, B, 2)
        if o is not None:
            return o
    return _en.lt(A, B)


def eq(A, B):
    if _fast_enabled():
        if _ok2(A, B):
            return _launch_cmp2(_eq_kernel, _eq_kernel_m, A, B)
        o = _cmp_bc_try(A, B, 0)
        if o is not None:
            return o
    return _en.eq(A, B)


# --- clamp family (scalar and tensor bounds) ---------------------------------


def _clamp_fast(A, lo, hi, out=None):
    """lo/hi scalar or None; at least one present."""
    o = out if out is not None else torch.empty_like(A)
    if hi is not None and lo is not None:
        _launch1(_clamp_kernel, _clamp_kernel_m, A, o, (lo, hi))
    elif hi is not None:
        _launch1(_clamp_max_kernel, _clamp_max_kernel_m, A, o, (hi,))
    else:
        _launch1(_clamp_min_kernel, _clamp_min_kernel_m, A, o, (lo,))
    return o


def _tensor_ok(A, t) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.shape == A.shape
        and t.dtype == A.dtype
        and t.is_contiguous()
    )


def _nat16(t) -> bool:
    """wave167: f16 compare stays in f16 -- exact (f16->f32 is lossless) and
    1.5-1.7x faster; bf16 native compares are slower, f32 unchanged."""
    return t.dtype == torch.float16


# native f16 wins at 16384 (probe w167/1: t3 6.60 at 16384 / 6.98 at 8192).
# bf16/f32 must keep 8192: their kernels carry three f32 vectors, and 16384
# doubles the register footprint (bf16 t3 at 16384 measured 34 ms vs 10.5 at
# 8192, probe w167/3).
_NAT_BLOCK = 1 << 14


def _blk_for(A):
    return _NAT_BLOCK if A.dtype == torch.float16 else _BLOCK


def _clamp_t3_fast(A, lo, hi, out=None):
    o = out if out is not None else torch.empty_like(A)
    blk = _blk_for(A)
    n = o.numel()
    grid = (triton.cdiv(n, blk),)
    if n % blk == 0:
        _clamp_t3_kernel[grid](A, lo, hi, o, BLOCK=blk, NAT=_nat16(A))
    else:
        _clamp_t3_kernel_m[grid](A, lo, hi, o, n, BLOCK=blk, NAT=_nat16(A))
    return o


def _clamp_t2_min_fast(A, lo, out=None):
    o = out if out is not None else torch.empty_like(A)
    blk = _blk_for(A)
    n = o.numel()
    grid = (triton.cdiv(n, blk),)
    if n % blk == 0:
        _clamp_t2_min_kernel[grid](A, lo, o, BLOCK=blk, NAT=_nat16(A))
    else:
        _clamp_t2_min_kernel_m[grid](A, lo, o, n, BLOCK=blk, NAT=_nat16(A))
    return o


def _clamp_t2_max_fast(A, hi, out=None):
    o = out if out is not None else torch.empty_like(A)
    blk = _blk_for(A)
    n = o.numel()
    grid = (triton.cdiv(n, blk),)
    if n % blk == 0:
        _clamp_t2_max_kernel[grid](A, hi, o, BLOCK=blk, NAT=_nat16(A))
    else:
        _clamp_t2_max_kernel_m[grid](A, hi, o, n, BLOCK=blk, NAT=_nat16(A))
    return o


def _clamp_route(A, mini, maxi, out=None):
    """Fast kernel for any supported (mini, maxi) combination.
    Returns the result tensor (or out) on success, None when no fast path
    applies (mixed scalar+tensor bounds, mismatched shapes/dtypes)."""
    if mini is None and maxi is None:
        return None
    if _nan_scalar(mini) or _nan_scalar(maxi):
        return None
    # wave169: a 0-dim tensor bound is a scalar bound (wrapped number).  The
    # scalar kernel answers it 2-4x faster than the broadcast nd path and is
    # bit-identical (see _sct_float).
    smini = mini if _scalar(mini) else _sct_float(mini)
    smaxi = maxi if _scalar(maxi) else _sct_float(maxi)
    if (mini is None or smini is not None) and (maxi is None or smaxi is not None):
        return _clamp_fast(A, smini, smaxi, out=out)
    if isinstance(mini, torch.Tensor) and _tensor_ok(A, mini):
        if maxi is None:
            return _clamp_t2_min_fast(A, mini, out=out)
        if isinstance(maxi, torch.Tensor) and _tensor_ok(A, maxi):
            return _clamp_t3_fast(A, mini, maxi, out=out)
    if mini is None and isinstance(maxi, torch.Tensor) and _tensor_ok(A, maxi):
        return _clamp_t2_max_fast(A, maxi, out=out)
    # wave164: tensor bounds that broadcast ((N,1), (1,N), channel dims)
    o = _clamp_bc_try(A, mini, maxi, out)
    if o is not None:
        return o
    return None


def clamp(A, mini=None, maxi=None):
    if _fast_enabled() and _ok1c(A):
        o = _clamp_route(A, mini, maxi)
        if o is not None:
            return o
    return _en.clamp(A, mini=mini, maxi=maxi)


def clamp_(A, mini=None, maxi=None):
    if _fast_enabled() and _ok1c(A):
        o = _clamp_route(A, mini, maxi, out=A)
        if o is not None:
            return A
    return _en.clamp_(A, mini=mini, maxi=maxi)


def clamp_max(A, max_value):
    if _fast_enabled() and _ok1c(A):
        mv = max_value if _scalar(max_value) else _sct_float(max_value)
        if mv is not None:
            if _nan_scalar(max_value):
                return _en.clamp_max(A, max_value)
            return _clamp_fast(A, None, mv)
        if isinstance(max_value, torch.Tensor) and _tensor_ok(A, max_value):
            return _clamp_t2_max_fast(A, max_value)
        o = _clamp_bc_try(A, None, max_value)
        if o is not None:
            return o
    return _en.clamp_max(A, max_value)


def clamp_max_(A, max_value):
    if _fast_enabled() and _ok1c(A):
        mv = max_value if _scalar(max_value) else _sct_float(max_value)
        if mv is not None:
            if _nan_scalar(max_value):
                return _en.clamp_max_(A, max_value)
            _clamp_fast(A, None, mv, out=A)
            return A
        if isinstance(max_value, torch.Tensor) and _tensor_ok(A, max_value):
            _clamp_t2_max_fast(A, max_value, out=A)
            return A
        o = _clamp_bc_try(A, None, max_value, out=A)
        if o is not None:
            return A
    return _en.clamp_max_(A, max_value)


def clamp_min(A, min_value):
    if _fast_enabled() and _ok1c(A):
        mv = min_value if _scalar(min_value) else _sct_float(min_value)
        if mv is not None:
            if _nan_scalar(min_value):
                return _c_clamp_min(A, min_value)
            return _clamp_fast(A, mv, None)
        if isinstance(min_value, torch.Tensor) and _tensor_ok(A, min_value):
            return _clamp_t2_min_fast(A, min_value)
        o = _clamp_bc_try(A, min_value, None)
        if o is not None:
            return o
    return _c_clamp_min(A, min_value)


def clamp_min_(A, min_value):
    if _fast_enabled() and _ok1c(A):
        mv = min_value if _scalar(min_value) else _sct_float(min_value)
        if mv is not None:
            if _nan_scalar(min_value):
                return _c_clamp_min_(A, min_value)
            _clamp_fast(A, mv, None, out=A)
            return A
        if isinstance(min_value, torch.Tensor) and _tensor_ok(A, min_value):
            _clamp_t2_min_fast(A, min_value, out=A)
            return A
        o = _clamp_bc_try(A, min_value, None, out=A)
        if o is not None:
            return A
    return _c_clamp_min_(A, min_value)


# --- clamp_tensor ------------------------------------------------------------


def clamp_tensor(A, mini=None, maxi=None):
    if _fast_enabled() and _ok1c(A):
        o = _clamp_route(A, mini, maxi)
        if o is not None:
            return o
    return _en.clamp_tensor(A, mini=mini, maxi=maxi)


def clamp_tensor_(A, mini=None, maxi=None):
    if _fast_enabled() and _ok1c(A):
        o = _clamp_route(A, mini, maxi, out=A)
        if o is not None:
            return A
    return _en.clamp_tensor_(A, mini=mini, maxi=maxi)


# --- clamp_min/max .Tensor overloads (wave169) -------------------------------


def clamp_min_tensor(A, min_value):
    """aten::clamp_min.Tensor.  Same routes as clamp(x, min=tensor); the
    Scalar generic entry rejects a tensor bound, so the fallback is the
    tensor-bound generic (pristine aten cost, correct)."""
    return clamp_tensor(A, mini=min_value)


def clamp_max_tensor(A, max_value):
    """aten::clamp_max.Tensor."""
    return clamp_tensor(A, maxi=max_value)


def clamp_min_tensor_(A, min_value):
    """aten::clamp_min_.Tensor."""
    return clamp_tensor_(A, mini=min_value)


def clamp_max_tensor_(A, max_value):
    """aten::clamp_max_.Tensor."""
    return clamp_tensor_(A, maxi=max_value)


# --- clamp family out= overloads (wave170) -----------------------------------
#
# torch.clamp / clamp_min / clamp_max with out= were never registered either:
# every aten::clamp.out / clamp.Tensor_out / clamp_min.out /
# clamp_min.Tensor_out / clamp_max.out / clamp_max.Tensor_out call ran pure
# aten.  probe w170/1 at 16.8M: f16 clamp(x, b, b, out=) 92-130 ms against
# 12.3 for the same call without out=; f16 clamp_min(tensor, out=) 44.9 vs 5.2;
# bf16 clamp(x, b, b, out=) 53.7 vs 16.9.  The fast route is the same
# _clamp_route that answers the non-out entries; only same-shape contiguous
# out buffers can take it (the direct-launch kernels store linearly).
# Everything else computes through the generic op and lands in out with aten's
# out= rules (_land_out).

_OUT_DTYPE_NAMES = {
    torch.float64: "Double",
    torch.float32: "Float",
    torch.float16: "Half",
    torch.bfloat16: "BFloat16",
    torch.int64: "Long",
    torch.int32: "Int",
    torch.int16: "Short",
    torch.int8: "Char",
    torch.uint8: "Byte",
    torch.bool: "Bool",
}


def _out_ok(A, out) -> bool:
    return (
        isinstance(out, torch.Tensor)
        and out.dtype == A.dtype
        and out.shape == A.shape
        and out.is_contiguous()
    )


def _land_out(res, out, expect):
    """aten's out= contract: out must carry the SELF dtype (clamp never
    promotes through out= -- a mixed-dtype tensor bound is promoted for the
    compute and rounded back on store, probe w170/10), a shape mismatch
    resizes out in place (aten does the same behind a deprecation warning),
    then the values land via copy_ so strided buffers are handled too."""
    if out is None:
        return res
    if out.dtype != expect:
        raise RuntimeError(
            "Found dtype %s but expected %s"
            % (
                _OUT_DTYPE_NAMES.get(out.dtype, str(out.dtype)),
                _OUT_DTYPE_NAMES.get(expect, str(expect)),
            )
        )
    if res.dtype != out.dtype:
        res = res.to(out.dtype)
    if out.shape != res.shape:
        out.resize_(res.shape)
    out.copy_(res)
    return out


def clamp_out(A, mini=None, maxi=None, *, out=None):
    if out is not None and _fast_enabled() and _ok1c(A) and _out_ok(A, out):
        o = _clamp_route(A, mini, maxi, out=out)
        if o is not None:
            return out
    return _land_out(_c_clamp(A, mini, maxi), out, A.dtype)


def clamp_tensor_out(A, mini=None, maxi=None, *, out=None):
    if out is not None and _fast_enabled() and _ok1c(A) and _out_ok(A, out):
        o = _clamp_route(A, mini, maxi, out=out)
        if o is not None:
            return out
    return _land_out(_c_clamp_tensor(A, mini, maxi), out, A.dtype)


def clamp_min_out(A, min_value, *, out=None):
    if out is not None and _fast_enabled() and _ok1c(A) and _out_ok(A, out):
        mv = min_value if _scalar(min_value) else _sct_float(min_value)
        if mv is not None and not _nan_scalar(min_value):
            _clamp_fast(A, mv, None, out=out)
            return out
        if isinstance(min_value, torch.Tensor) and _tensor_ok(A, min_value):
            _clamp_t2_min_fast(A, min_value, out=out)
            return out
        o = _clamp_bc_try(A, min_value, None, out=out)
        if o is not None:
            return out
    return _land_out(_c_clamp_min(A, min_value), out, A.dtype)


def clamp_max_out(A, max_value, *, out=None):
    if out is not None and _fast_enabled() and _ok1c(A) and _out_ok(A, out):
        mv = max_value if _scalar(max_value) else _sct_float(max_value)
        if mv is not None and not _nan_scalar(max_value):
            _clamp_fast(A, None, mv, out=out)
            return out
        if isinstance(max_value, torch.Tensor) and _tensor_ok(A, max_value):
            _clamp_t2_max_fast(A, max_value, out=out)
            return out
        o = _clamp_bc_try(A, None, max_value, out=out)
        if o is not None:
            return out
    return _land_out(_c_clamp_max(A, max_value), out, A.dtype)


def clamp_min_tensor_out(A, min_value, *, out=None):
    if out is not None and _fast_enabled() and _ok1c(A) and _out_ok(A, out):
        o = _clamp_route(A, min_value, None, out=out)
        if o is not None:
            return out
    return _land_out(_c_clamp_min_tensor(A, min_value), out, A.dtype)


def clamp_max_tensor_out(A, max_value, *, out=None):
    if out is not None and _fast_enabled() and _ok1c(A) and _out_ok(A, out):
        o = _clamp_route(A, None, max_value, out=out)
        if o is not None:
            return out
    return _land_out(_c_clamp_max_tensor(A, max_value), out, A.dtype)


# --- clip family (wave171) ---------------------------------------------------
# torch.clip is torch.clamp's alias and aten's clip/clamp are bit-identical
# (probe w171/2, 42 cases, zero differing bits).  The generic ops/clip entry
# answered the Scalar overload with its own pre-wave166 kernels: 16.8M
# two-sided clip ran 32-34 ms against 6.6-7.4 through clamp, and a NaN bound
# replaced every element instead of NaN-ing the tensor.  Point the Scalar
# overload at the clamp wrappers so it shares the direct kernels, NaN contract
# and gates.  The Tensor overload needs no registration: aten's composite
# clip.Tensor / clip_.Tensor decompose into aten::clamp.Tensor, which is already
# on the fast path (probe w171/1: f16 6.6 ms against 85.7 pure aten).
def clip(A, mini=None, maxi=None):
    if isinstance(mini, torch.Tensor) or isinstance(maxi, torch.Tensor):
        return clamp_tensor(A, mini, maxi)
    return clamp(A, mini, maxi)


def clip_(A, mini=None, maxi=None):
    if isinstance(mini, torch.Tensor) or isinstance(maxi, torch.Tensor):
        return clamp_tensor_(A, mini, maxi)
    return clamp_(A, mini, maxi)


# --- where_self --------------------------------------------------------------

# wave155: torch.bool maps to an i1 pointer in triton and the spine CPU
# backend cannot vectorize that load (llir remark: "PtrAnalysis: Failed to
# rewrite LoadOp"); 16.8M f16 where ran 37.6 ms (2.2 GB/s).  Viewing the
# condition as uint8 (same 1-byte storage, no copy) and comparing != 0 gives
# an i8 load: 7.3-8.0 ms, bit-identical.  BLOCK 32768 without the nested
# dispatch path is the best pair (nested is 25% slower here).
_WHERE_BLOCK = 32768


def _where_fast(condition, self_, other, out=None):
    o = out if out is not None else torch.empty_like(self_)
    n = o.numel()
    cu8 = condition.view(torch.uint8)
    grid = (triton.cdiv(n, _WHERE_BLOCK),)
    if n % _WHERE_BLOCK == 0:
        _where_kernel[grid](cu8, self_, other, o, BLOCK=_WHERE_BLOCK)
    else:
        _where_kernel_m[grid](cu8, self_, other, o, n, BLOCK=_WHERE_BLOCK)
    return o


def _where_ok(condition, self_, other, out) -> bool:
    return (
        isinstance(condition, torch.Tensor)
        and condition.dtype == torch.bool
        and isinstance(self_, torch.Tensor)
        and isinstance(other, torch.Tensor)
        and self_.dtype == other.dtype
        and self_.dtype in _FLT2
        and condition.shape == self_.shape == other.shape
        and condition.is_contiguous()
        and self_.is_contiguous()
        and other.is_contiguous()
        and (out is None or (out.is_contiguous() and out.dtype == self_.dtype and out.numel() == self_.numel()))
        and self_.numel() >= _MIN_N
    )


# wave156: broadcast where.  Shapes that do not match exactly fall through to
# the generic pointwise_dynamic where_inner, which costs 75-93 ms at 16.8M
# elements for (1,N)/(N,1) conditions (aten 9-41 ms) - the i1 condition load
# again plus per-element stride math.  This path reduces any 1-D/2-D broadcast
# to (rows, cols) with per-tensor row/col strides (0 allowed) and launches one
# program per (row, col-block), so all index math is scalar; the condition is a
# uint8 view (wave155 trick).  Unsupported patterns (e.g. (B,1,N) against
# (B,N,N)) return None and keep the generic path.
_WHERE_BC_BLOCK = 32768

# wave157: two leftovers from wave156, both in one kernel.
#
#   - A column-constant condition (c(N,1)) used to be expanded into a full byte
#     plane before the select, and that splat itself runs at ~1.5 GB/s (11 ms
#     at 16.8M elements), so the "fix" cost as much as the bug.  A bit-select
#     `out = b ^ ((a ^ b) & -c)` needs no predicate at all: the mask is an
#     integer splat (fast) instead of a predicate splat (slow), and it is
#     bit-exact including NaN payloads and -0.0.
#   - Rank-3/4 channel broadcasts ((B,1,H,W) against (B,H,W,C)) have no single
#     row stride, so `_bc2d_strides` gave up and the generic pointwise path
#     ran them at ~0.1 GB/s.
#
# Both fit one program = R rows x BLOCK columns with R*BLOCK near 32768, the
# size this backend streams best (wave153/155), and a row index that is split
# into up to three levels (i0, i1, i2) with per-tensor strides.
_WHERE_ND_BLOCK = 32768
_WHERE_ND_MIN_COLS = 16
# wave163: a column-constant condition with narrow rows (c(N,1) against an
# (N,16..32) output) gives the nd kernel one 16-32 lane block per row, which is
# 2-5x slower than aten (probe w163/6: 16384x32 2.36 ms against 0.39,
# 65536x16 5.42 against 0.96).  Below this size the row constant is cheap to
# expand into a byte plane, after which the flat where kernel applies.  At 64
# columns the nd kernel already runs 0.75 ms against aten 0.52 and the expand
# step does not pay for itself (probe w163/7).
_CB_EXPAND_COLS = 32
# f16: the nd kernel's int16 bit-select runs 2-3x slower than the f32 one
# (8192x64: 1.98 ms against 0.79, probe w163/9), so 64 columns still pay for
# the expansion (expand+flat 0.62).
_CB_EXPAND_COLS_F16 = 64
_CB_EXPAND_MAX = 1 << 21


def _expand_nr(rows):
    """Rows per program for the row-constant byte expansion.

    Target at least 256 programs so every thread keeps work in flight; one
    program per row is 5-8x slower on narrow rows (probe w163/7).
    """
    return max(1, min(64, triton.cdiv(rows, 256)))


# wave174: the expansion kernel spends most of its time on the two per-row
# masks and the row clamp, not on the byte stores.  With the column block
# equal to the row width and the row count divisible by R, all of that is
# unnecessary and the plane write gets 1.5-2.1x faster (probe w174/5:
# 16384x32 0.469 -> 0.311 ms, 65536x16 1.545 -> 0.732, 8192x64 f16
# 0.318 -> 0.257).  End to end the narrow-row where drops to 0.73/1.77/0.56 ms
# against 1.16/2.30/0.84.
_EXPAND_ROWS = (1024, 512, 256, 128, 64, 32, 16, 8)


def _expand_plan(rows, cols, blk):
    """(rows per program, mask-free) for the row-constant byte expansion.

    A mask-free program needs ``blk == cols`` (no partial column block) and a
    row count that divides.  R is taken near rows/64 so the grid still holds
    about 64 programs (16 or 64 programs measure the same, probe w174/5).
    """
    if blk == cols:
        target = max(8, min(1024, rows // 64))
        for r in _EXPAND_ROWS:
            if r <= target and rows % r == 0:
                return r, True
        for r in range(target, 7, -1):
            if rows % r == 0:
                return r, True
    return _expand_nr(rows), False


@triton.jit
def _ldw(ptr, m, FASTEDGE: tl.constexpr):
    if FASTEDGE:
        return tl.load(ptr)
    return tl.load(ptr, mask=m, other=0.0)


@triton.jit
def _stw(ptr, v, m, FASTEDGE: tl.constexpr):
    if FASTEDGE:
        tl.store(ptr, v)
    else:
        tl.store(ptr, v, mask=m)


@triton.jit
def _where_nd_kernel(c_ptr, x_ptr, y_ptr, o_ptr,
                     cs0, cs1, cs2, xs0, xs1, xs2, ys0, ys1, ys2,
                     n1, n2, ncol, nrows, R,
                     LEVELS: tl.constexpr, CB: tl.constexpr, XC: tl.constexpr,
                     YC: tl.constexpr, IS16: tl.constexpr, FASTEDGE: tl.constexpr,
                     BLOCK: tl.constexpr):
    # R is a runtime argument on purpose: a static unroll of the row loop is
    # 5-7x slower as soon as R passes ~16 (probe w157/5: cols=256 rows=65536,
    # static R128 68.9 ms vs runtime loop 11.0 ms), and it would recompile per
    # shape.  The row loop is where the program walks its R rows.
    #
    # FASTEDGE drops the per-lane mask when the column block is exact and R is
    # small (probe w157/6: 11.1 -> 8.8 ms at 4096x4096 f32); the out-of-range
    # rows then rewrite the last row with its own values, which is idempotent.
    r0 = tl.program_id(0) * R
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mcol = col < ncol
    for k in range(0, R):
        r = r0 + k
        ok = r < nrows
        rr = tl.minimum(r, nrows - 1)
        if LEVELS == 1:
            i0 = rr
            i1 = 0
            i2 = 0
        elif LEVELS == 2:
            i0 = rr // n1
            i1 = rr % n1
            i2 = 0
        else:
            q = n1 * n2
            i0 = rr // q
            rem = rr % q
            i1 = rem // n2
            i2 = rem % n2
        m = mcol & ok
        cbase = i0 * cs0 + i1 * cs1 + i2 * cs2
        xbase = i0 * xs0 + i1 * xs1 + i2 * xs2
        ybase = i0 * ys0 + i1 * ys1 + i2 * ys2
        if XC:
            a = tl.load(x_ptr + xbase)
        else:
            a = _ldw(x_ptr + xbase + col, m, FASTEDGE)
        if YC:
            b = tl.load(y_ptr + ybase)
        else:
            b = _ldw(y_ptr + ybase + col, m, FASTEDGE)
        if CB:
            # scalar predicate -> integer mask; select via xor/and
            cb = tl.load(c_ptr + cbase) != 0
            if IS16:
                mk = 0 - cb.to(tl.int16)
                ab = a.to(tl.int16, bitcast=True)
                bb = b.to(tl.int16, bitcast=True)
                v = (bb ^ ((ab ^ bb) & mk)).to(tl.float16, bitcast=True)
            else:
                mk = 0 - cb.to(tl.int32)
                ab = a.to(tl.int32, bitcast=True)
                bb = b.to(tl.int32, bitcast=True)
                v = (bb ^ ((ab ^ bb) & mk)).to(tl.float32, bitcast=True)
        else:
            cv = tl.load(c_ptr + cbase + col, mask=mcol, other=0) != 0
            v = tl.where(cv, a, b)
        _stw(o_ptr + rr * ncol + col, v, m, FASTEDGE)


@triton.jit
def _clamp_nd_kernel(x_ptr, lo_ptr, hi_ptr, o_ptr,
                     xs0, xs1, xs2, ls0, ls1, ls2, hs0, hs1, hs2,
                     n1, n2, ncol, nrows, R,
                     LEVELS: tl.constexpr, HAS_LO: tl.constexpr,
                     HAS_HI: tl.constexpr, XC: tl.constexpr, LC: tl.constexpr,
                     HC: tl.constexpr, IS16: tl.constexpr,
                     ISBF: tl.constexpr,
                     FASTEDGE: tl.constexpr, BLOCK: tl.constexpr):
    """wave164: broadcast clamp (tensor bounds with any broadcast pattern).

    Same row-block shape as _where_nd_kernel: one program walks R rows and a
    column block, the row index is split into up to three levels.  Bounds are
    selected with integer bit-select (a predicate select against a scalar
    splat runs at ~1.5 GB/s here).  Tie rules follow the aten CPU kernels on
    large tensors: clamp(min=lo) lets the bound win a +/-0 tie (clamp(-0.0,
    min=0.0) is +0.0), while clamp(max=hi) and the two-bound form keep the
    input bits; all three leave an x NaN untouched (comparisons are false), so
    its payload survives.  Bounds are never NaN here: _clamp_bc_try scans them
    (they are the small broadcast side) and sends a NaN bound to the generic
    path, whose propagate_nan kernels match aten -- an in-mask NaN test was 8x
    slower on this kernel (probe w166/8: 11.2 -> 87.5 ms at 4096x4096).
    """
    r0 = tl.program_id(0) * R
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mcol = col < ncol
    for k in range(0, R):
        r = r0 + k
        ok = r < nrows
        rr = tl.minimum(r, nrows - 1)
        if LEVELS == 1:
            i0 = rr
            i1 = 0
            i2 = 0
        elif LEVELS == 2:
            i0 = rr // n1
            i1 = rr % n1
            i2 = 0
        else:
            q = n1 * n2
            i0 = rr // q
            rem = rr % q
            i1 = rem // n2
            i2 = rem % n2
        m = mcol & ok
        xbase = i0 * xs0 + i1 * xs1 + i2 * xs2
        if XC:
            v = tl.load(x_ptr + xbase)
        else:
            v = _ldw(x_ptr + xbase + col, m, FASTEDGE)
        # wave168: bf16 takes the f32 bit-select path -- bf16 -> f32 is exact,
        # the selected word keeps its 16 high bits, and the store back to bf16
        # rounds nothing (the value is one of the inputs).
        if ISBF:
            v = v.to(tl.float32)
        if HAS_LO:
            lbase = i0 * ls0 + i1 * ls1 + i2 * ls2
            if LC:
                lo = tl.load(lo_ptr + lbase)
            else:
                lo = _ldw(lo_ptr + lbase + col, m, FASTEDGE)
            if ISBF:
                lo = lo.to(tl.float32)
            if IS16:
                ab = v.to(tl.int16, bitcast=True).to(tl.int32)
                lb = lo.to(tl.int16, bitcast=True).to(tl.int32)
                if HAS_HI:
                    mk = 0 - (v < lo).to(tl.int32)
                else:
                    mk = 0 - (v <= lo).to(tl.int32)
                v = (ab ^ ((ab ^ lb) & mk)).to(tl.int16).to(tl.float16, bitcast=True)
            else:
                ab = v.to(tl.int32, bitcast=True)
                lb = lo.to(tl.int32, bitcast=True)
                if HAS_HI:
                    mk = 0 - (v < lo).to(tl.int32)
                else:
                    mk = 0 - (v <= lo).to(tl.int32)
                v = (ab ^ ((ab ^ lb) & mk)).to(tl.float32, bitcast=True)
        if HAS_HI:
            hbase = i0 * hs0 + i1 * hs1 + i2 * hs2
            if HC:
                hi = tl.load(hi_ptr + hbase)
            else:
                hi = _ldw(hi_ptr + hbase + col, m, FASTEDGE)
            if ISBF:
                hi = hi.to(tl.float32)
            if IS16:
                ab = v.to(tl.int16, bitcast=True).to(tl.int32)
                hb = hi.to(tl.int16, bitcast=True).to(tl.int32)
                mk = 0 - (v > hi).to(tl.int32)
                v = (ab ^ ((ab ^ hb) & mk)).to(tl.int16).to(tl.float16, bitcast=True)
            else:
                ab = v.to(tl.int32, bitcast=True)
                hb = hi.to(tl.int32, bitcast=True)
                mk = 0 - (v > hi).to(tl.int32)
                v = (ab ^ ((ab ^ hb) & mk)).to(tl.float32, bitcast=True)
        _stw(o_ptr + rr * ncol + col, v, m, FASTEDGE)


class _SplitView:
    """A tensor's shape/stride after the innermost output dim is split."""

    __slots__ = ("shape", "_st")

    def __init__(self, shape, st):
        self.shape = shape
        self._st = st

    def stride(self):
        return self._st


# column widths tried for the rank-1 split, widest first (the fold's fast tile
# is 16384-32768 columns; the constraint is that the length divides)
_SPLIT_BLOCKS = (32768, 16384, 8192, 4096, 2048, 1024)


def _split_flat(shape, ts):
    """Split a rank-1 output into (rows, cols) so the fold has a column block.

    _bc_fold folds trailing dims, and a rank-1 output has only the one: when it
    is longer than the 4M column cap there is nothing to fold to, so every op
    fell back to pointwise_dynamic (gt 1-D against a 0-dim tensor 25.9 ms
    against aten 5.8, maximum 56.5 against 6.9, masked_fill with a full 1-D
    mask 113 against 24.4).  Splitting the dim keeps the kernel shape the same:
    rows walk the outer half with a row stride of ``cols`` (0 for a constant
    operand) and the column block is the inner half.  The length must divide
    evenly so the last row is not short; otherwise the plan is left alone and
    the generic path stays.
    """
    if len(shape) != 1 or shape[0] <= (1 << 22):
        return shape, ts
    n = shape[0]
    c = 0
    for cand in _SPLIT_BLOCKS:
        if n % cand == 0 and n // cand >= 2:
            c = cand
            break
    if not c:
        return shape, ts
    out = []
    for t in ts:
        sh = tuple(int(s) for s in t.shape)
        st = tuple(int(s) for s in t.stride())
        if len(sh) == 0:
            out.append(_SplitView((1, 1), (0, 0)))
        elif sh[-1] == n and st[-1] == 1:
            out.append(_SplitView((n // c, c), (c, 1)))
        elif sh[-1] == 1:
            out.append(_SplitView((1, 1), (0, 0)))
        else:
            return shape, ts
    return (n // c, c), out


def _bc_fold(out_shape, ts):
    """Fold the trailing out dims into one column block, per tensor.

    Returns (cols, rows, levels, [(s0, s1, s2, col_stride_kind)]) or None.
    A tensor takes part when, over the folded tail, it is either dense
    (column stride 1) or constant (column stride 0, i.e. every tail dim is 1
    in that tensor).  The fold keeps the column block as wide as possible so
    the kernel lands on the fast tile size.  A rank-1 output longer than the
    column cap is split first (wave161, _split_flat).
    """
    shape = tuple(int(s) for s in out_shape)
    shape, ts = _split_flat(shape, ts)
    r = len(shape)
    for k in range(r, 0, -1):
        cols = 1
        for s in shape[r - k:]:
            cols *= s
        if cols > (1 << 22):
            continue
        info = []
        ok = True
        for t in ts:
            sh = tuple(int(s) for s in t.shape)
            st = tuple(int(s) for s in t.stride())
            pad = r - len(sh)
            sh = (1,) * pad + sh
            st = (0,) * pad + st
            # a dim the tensor broadcasts must contribute nothing to the base:
            # its stored stride is meaningless (torch keeps the original one)
            st = tuple(st[e] if sh[e] == shape[e] else 0 for e in range(r))
            st3 = (st + (0, 0, 0))[:3]
            acc = 1
            dense = True
            for e in range(r - 1, r - k - 1, -1):
                if shape[e] == 1:
                    continue          # size-1 out dim: index is always 0
                if sh[e] != shape[e] or st[e] != acc:
                    dense = False
                    break
                acc *= shape[e]
            if dense:
                info.append(st3 + (1,))
                continue
            if all(sh[e] == 1 for e in range(r - k, r)):
                info.append(st3 + (0,))
                continue
            ok = False
            break
        if not ok:
            continue
        levels = r - k
        if levels > 3:
            continue
        rows = 1
        for s in shape[:levels]:
            rows *= s
        if rows < 1:
            continue
        return cols, rows, levels, info
    return None


def _where_nd_try(cu8, self_, other, out_shape, out):
    """wave157 path: column-constant condition and rank >= 3 broadcasts."""
    if os.environ.get("FLAGGEMS_SPACEMIT_WHERE_ND", "1") == "0":
        return None
    plan = _bc_fold(out_shape, (cu8, self_, other))
    if plan is None:
        return None
    cols, rows, levels, info = plan
    cb = info[0][3] == 0
    if levels < 2 and not cb:
        return None           # plain 2-D: keep the proven wave156 path
    if cols < _WHERE_ND_MIN_COLS:
        return None           # single-column-ish: generic path is not worse
    if rows * cols < _MIN_N:
        return None
    if out is None:
        o = torch.empty(out_shape, dtype=self_.dtype, device=self_.device)
    else:
        if (
            not out.is_contiguous()
            or out.dtype != self_.dtype
            or tuple(out.shape) != tuple(out_shape)
        ):
            return None
        o = out
    if (
        cb
        and levels == 1
        and cols <= (
            _CB_EXPAND_COLS_F16 if self_.dtype == torch.float16 else _CB_EXPAND_COLS
        )
        and rows * cols <= _CB_EXPAND_MAX
        and tuple(self_.shape) == tuple(out_shape)
        and tuple(other.shape) == tuple(out_shape)
        and self_.is_contiguous()
        and other.is_contiguous()
    ):
        # narrow rows: the nd kernel walks one 16-32 lane block per row and is
        # launch-bound; expanding the row-constant condition once (rows*cols
        # bytes, a vector byte store) lets the flat kernel take the whole plane
        # (probe w163/7: 16384x32 2.36 -> 1.15 ms, 65536x16 5.42 -> 2.34; f16
        # up to 64 columns, probe w163/9: 8192x64 1.98 -> 0.62).
        full = torch.empty(out_shape, dtype=torch.uint8, device=cu8.device)
        eblk = min(_WHERE_BC_BLOCK, 1 << max(0, (cols - 1).bit_length()))
        enr, exact = _expand_plan(rows, cols, eblk)
        _bcast_row_u8_kernel[(rows // enr if exact else triton.cdiv(rows, enr),
                              triton.cdiv(cols, eblk))](
            cu8, full, info[0][0], cols, rows, enr, BLOCK=eblk, EXACT=exact
        )
        return _where_fast(full.view(torch.bool), self_, other, o)
    blk = min(_WHERE_ND_BLOCK, 1 << max(0, (cols - 1).bit_length()))
    nr = max(1, min(_WHERE_ND_BLOCK // blk, 1024, triton.cdiv(rows, 16)))
    fastedge = cols == blk and nr <= 32
    grid = (triton.cdiv(rows, nr), triton.cdiv(cols, blk))
    cs, xs, ys = info
    _where_nd_kernel[grid](
        cu8, self_, other, o,
        cs[0], cs[1], cs[2], xs[0], xs[1], xs[2], ys[0], ys[1], ys[2],
        (int(out_shape[1]) if levels >= 2 else 1),
        (int(out_shape[2]) if levels >= 3 else 1),
        cols, rows, nr,
        LEVELS=levels, CB=cb, XC=(xs[3] == 0), YC=(ys[3] == 0),
        IS16=(self_.dtype == torch.float16), FASTEDGE=fastedge, BLOCK=blk,
    )
    return o


# wave164: clamp with tensor bounds that broadcast.  Before this the only
# tensor-bound fast paths required the bound to have exactly the input's
# shape and be contiguous (_clamp_t3_fast / _clamp_t2_*_fast); a (N,1) or
# (1,N) bound dropped to pointwise_dynamic, where the stride-0 addptr is
# rejected and every lane scalarises: 16.8M f32 clamp(x, min=(N,1),
# max=(N,1)) ran 72.4 ms against aten 16.4, min-only 53.1 against 7.5, and
# the (1,N) form 72.3 against 9.3 (probe w164/18).  The nd kernel above does
# the same fold with per-tensor row/col strides, so bounds cost one extra
# stream instead of a scalarised load.
_CLAMP_BC_MAX_N = 1 << 26
# interleaved A/B (probe w164/22): the nd kernel wins from 64 columns up
# (8192x64 3.05x, 4096x128 3.09x, 2048x256 3.51x, rank3 64x512x512 11.4x),
# but at 16-32 columns its one-row-block walk is launch-bound and loses to
# the generic path (16384x32 0.76x, 65536x16 0.65x), so those stay generic.
_CLAMP_BC_MIN_COLS = 64
# wave166: a NaN bound must make the whole element NaN (aten's tensor-bound
# clamp), and the nd kernel's compare-based bit-select cannot express that
# without an extra per-element test (8x slower, probe w166/8).  The bound is
# the broadcast side, so scanning it on the host is cheap; anything up to this
# many elements is scanned and a hit falls back to the generic pointwise path.
_CLAMP_BC_NAN_SCAN = 1 << 20


def _clamp_bc_try(A, mini, maxi, out=None):
    """Broadcast tensor bounds for clamp/clamp_min/clamp_max; None = no path."""
    if os.environ.get("FLAGGEMS_SPACEMIT_CLAMP_BC", "1") == "0":
        return None
    lo = mini if isinstance(mini, torch.Tensor) else None
    hi = maxi if isinstance(maxi, torch.Tensor) else None
    if mini is not None and lo is None:
        return None
    if maxi is not None and hi is None:
        return None
    if lo is None and hi is None:
        return None
    for t in (lo, hi):
        if t is not None and t.dtype != A.dtype:
            return None
    for t in (lo, hi):
        if (
            t is not None
            and t.dtype.is_floating_point
            and t.numel() <= _CLAMP_BC_NAN_SCAN
            and bool(torch.isnan(t).any())
        ):
            return None
    out_shape = A.shape
    for t in (lo, hi):
        if t is not None:
            out_shape = torch.broadcast_shapes(out_shape, t.shape)
    total = 1
    for s in out_shape:
        total *= int(s)
    if total < _MIN_N or total > _CLAMP_BC_MAX_N:
        return None
    plan = _bc_fold(out_shape, (A, lo if lo is not None else A,
                                hi if hi is not None else A))
    if plan is None:
        return None
    cols, rows, levels, info = plan
    if cols < _CLAMP_BC_MIN_COLS or rows * cols < _MIN_N:
        return None
    if out is None:
        o = torch.empty(out_shape, dtype=A.dtype, device=A.device)
    else:
        if (
            not out.is_contiguous()
            or out.dtype != A.dtype
            or tuple(out.shape) != tuple(out_shape)
        ):
            return None
        o = out
    blk = min(_WHERE_ND_BLOCK, 1 << max(0, (cols - 1).bit_length()))
    nr = max(1, min(_WHERE_ND_BLOCK // blk, 1024, triton.cdiv(rows, 16)))
    fastedge = cols == blk and nr <= 32
    xs, ls, hs = info
    _clamp_nd_kernel[(triton.cdiv(rows, nr), triton.cdiv(cols, blk))](
        A, lo if lo is not None else A, hi if hi is not None else A, o,
        xs[0], xs[1], xs[2], ls[0], ls[1], ls[2], hs[0], hs[1], hs[2],
        (int(out_shape[1]) if levels >= 2 else 1),
        (int(out_shape[2]) if levels >= 3 else 1),
        cols, rows, nr,
        LEVELS=levels, HAS_LO=(lo is not None), HAS_HI=(hi is not None),
        XC=(xs[3] == 0), LC=(ls[3] == 0), HC=(hs[3] == 0),
        IS16=(A.dtype == torch.float16), ISBF=(A.dtype == torch.bfloat16),
        FASTEDGE=fastedge, BLOCK=blk,
    )
    return o


@triton.jit
def _where_bc_kernel(c_ptr, x_ptr, y_ptr, o_ptr, cr, xr, yr, ncol,
                     CC: tl.constexpr, XC: tl.constexpr, YC: tl.constexpr,
                     BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = col < ncol
    # the column stride must be a constexpr: a runtime stride multiplies the
    # arange and this backend then loses the contiguous-load rewrite
    if CC:
        c = tl.load(c_ptr + row * cr + col, mask=m, other=0) != 0
    else:
        c = tl.load(c_ptr + row * cr) != 0
    if XC:
        a = tl.load(x_ptr + row * xr + col, mask=m, other=0.0)
    else:
        a = tl.load(x_ptr + row * xr)
    if YC:
        b = tl.load(y_ptr + row * yr + col, mask=m, other=0.0)
    else:
        b = tl.load(y_ptr + row * yr)
    tl.store(o_ptr + row * ncol + col, tl.where(c, a, b), mask=m)


@triton.jit
def _bcast_row_u8_kernel(src_ptr, dst_ptr, cr, ncol, nrows, R, BLOCK: tl.constexpr,
                         EXACT: tl.constexpr = False):
    # R rows per program.  One program per row costs a launch per row, and on
    # narrow rows that overhead dominates: the expand step alone measured
    # ~1.0 ms at 8192x64 with one row per program (probe w163/7), more than the
    # flat select it feeds.  The row loop keeps the byte stores vectorised.
    #
    # EXACT drops both masks and the row clamp; the caller guarantees
    # BLOCK == ncol and R | nrows (wave174, probe w174/5).
    r0 = tl.program_id(0) * R
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    if EXACT:
        for k in range(0, R):
            rr = r0 + k
            v = (tl.load(src_ptr + rr * cr) != 0).to(tl.uint8)
            tl.store(dst_ptr + rr * ncol + col, v)
    else:
        mcol = col < ncol
        for k in range(0, R):
            r = r0 + k
            ok = r < nrows
            rr = tl.minimum(r, nrows - 1)
            v = (tl.load(src_ptr + rr * cr) != 0).to(tl.uint8)
            tl.store(dst_ptr + rr * ncol + col, v, mask=mcol & ok)


def _bc2d_strides(t, out_shape, cols):
    """(row_stride, col_stride) of t viewed as (rows, cols), or None."""
    shape = tuple(t.shape)
    if shape == tuple(out_shape) and len(shape) == 2:
        # exact 2-D shape: any row stride is fine (expanded views have 0), but
        # the column stride must be 0 or 1 to keep the constexpr load paths
        s0, s1 = t.stride(0), t.stride(1)
        return (s0, s1) if s1 in (0, 1) else None
    if shape == tuple(out_shape) and t.is_contiguous():
        return cols, 1
    if t.numel() == 1:
        return 0, 0
    # trailing-dim broadcast: (..., 1) against (..., cols).  Slices like
    # x[:, :1] are not contiguous but their row stride is still stride(0).
    if shape[-1:] == (1,) and shape[:-1] == tuple(out_shape)[:-1]:
        if len(shape) == 2:
            return t.stride(0), 0
        if t.is_contiguous():
            return t.stride(-2), 0
        return None
    # leading-dim broadcast: (cols,) or (1, ..., cols)
    if shape[-1:] == (cols,):
        if len(shape) == 1:
            return (0, 1) if t.stride(0) == 1 else None
        if all(s == 1 for s in shape[:-1]) and t.is_contiguous():
            return 0, 1
    return None


def _where_bc(condition, self_, other, out):
    if not (isinstance(condition, torch.Tensor) and condition.dtype == torch.bool):
        return None
    if not (isinstance(self_, torch.Tensor) and isinstance(other, torch.Tensor)):
        return None
    if self_.dtype != other.dtype or self_.dtype not in _FLT2:
        return None
    out_shape = torch.broadcast_shapes(condition.shape, self_.shape, other.shape)
    if len(out_shape) == 0:
        return None
    cols = int(out_shape[-1])
    total = 1
    for s in out_shape:
        total *= int(s)
    if cols <= 0 or total < _MIN_N:
        return None
    rows = total // cols
    try:
        cu8 = condition.view(torch.uint8)
    except RuntimeError:
        return None
    # wave157: the folded/nd kernel takes the column-constant condition and
    # rank >= 3 cases first; it returns None for the plain 2-D shapes below.
    o = _where_nd_try(cu8, self_, other, out_shape, out)
    if o is not None:
        return o
    if rows > 65536:
        return None
    cs = _bc2d_strides(condition, out_shape, cols)
    xs = _bc2d_strides(self_, out_shape, cols)
    ys = _bc2d_strides(other, out_shape, cols)
    if cs is None or xs is None or ys is None:
        return None
    if out is None:
        o = torch.empty(out_shape, dtype=self_.dtype, device=self_.device)
    else:
        if (
            not out.is_contiguous()
            or out.dtype != self_.dtype
            or tuple(out.shape) != tuple(out_shape)
        ):
            return None
        o = out
    blk = min(_WHERE_BC_BLOCK, 1 << max(0, (cols - 1).bit_length()))
    grid = (rows, triton.cdiv(cols, blk))
    if cs[1] == 0:
        # Row-constant condition: a scalar-derived predicate select runs at
        # ~1.5 GB/s on this backend (probe w156/13: 53-58 ms at 16.8M no matter
        # how the scalar is splatted), while a vector predicate from memory is
        # fine.  Expand the byte once (16.8 MB write, ~2 ms) and use the
        # vector path.
        full = torch.empty((rows, cols), dtype=torch.uint8, device=condition.device)
        enr, exact = _expand_plan(rows, cols, blk)
        _bcast_row_u8_kernel[(rows // enr if exact else triton.cdiv(rows, enr),
                              triton.cdiv(cols, blk))](
            cu8, full, cs[0], cols, rows, enr, BLOCK=blk, EXACT=exact
        )
        cu8, cs = full, (cols, 1)
    _where_bc_kernel[grid](
        cu8, self_, other, o, cs[0], xs[0], ys[0], cols,
        CC=cs[1], XC=xs[1], YC=ys[1], BLOCK=blk,
    )
    return o


def where_self(condition, self_, other):
    if _fast_enabled():
        if _where_ok(condition, self_, other, None):
            return _where_fast(condition, self_, other)
        o = _where_bc(condition, self_, other, None)
        if o is not None:
            return o
    return _vw.where_self(condition, self_, other)


def where_self_out(condition, self_, other, out=None):
    if _fast_enabled():
        if out is not None and _where_ok(condition, self_, other, out):
            return _where_fast(condition, self_, other, out)
        if out is not None:
            o = _where_bc(condition, self_, other, out)
            if o is not None:
                return o
    return _vw.where_self_out(condition, self_, other, out=out)


def where_scalar_other(condition, self_, other):
    if _fast_enabled() and isinstance(self_, torch.Tensor) and isinstance(
        condition, torch.Tensor
    ):
        rt = torch.result_type(self_, other)
        if rt == self_.dtype and rt in _FLT2:
            s = torch.tensor(other, dtype=rt, device=self_.device)
            o = _where_bc(condition, self_, s, None)
            if o is not None:
                return o
    return _vw.where_scalar_other(condition, self_, other)


def where_scalar_self(condition, self_scalar, other):
    if _fast_enabled() and isinstance(other, torch.Tensor) and isinstance(
        condition, torch.Tensor
    ):
        rt = torch.result_type(self_scalar, other)
        if rt == other.dtype and rt in _FLT2:
            s = torch.tensor(self_scalar, dtype=rt, device=other.device)
            o = _where_bc(condition, s, other, None)
            if o is not None:
                return o
    return _vw.where_scalar_self(condition, self_scalar, other)


# =============================================================================
# wave2c (campaign 1013am): comparison / select family completion.
#
# - ge / le / ne tensor kernels (nested launcher path, mirrors gt/lt/eq);
# - maximum / minimum (default launcher path; explicit select reproduces
#   torch's NaN propagation and signed-zero tie behaviour — tl.maximum /
#   tl.minimum do not propagate NaN on this backend);
# - in-place comparison kernels for gt_tensor_/lt_/eq_/ge_/le_/ne_ and the
#   greater_equal_ / less_ / less_equal_ aliases (bool result cast into the
#   float operand, matching aten in-place *.Tensor semantics);
# - scalar-comparison kernels for gt/ge/lt/le/eq/ne scalars; the scalar is
#   pre-rounded to the tensor dtype host-side (torch scalar-typing parity;
#   fixes f16 scalar mismatches seen with raw f32 constants);
# - alias wiring: aten less_ / less_equal* / greater* / not_equal* reach the
#   same kernels through the flag_gems op table.
# =============================================================================

from flag_gems.ops.greater import (  # noqa: E402
    greater as _c_greater,
    greater_scalar as _c_greater_scalar,
    greater_out as _c_greater_out,
    greater_scalar_out as _c_greater_scalar_out,
)
from flag_gems.ops.greater_equal import (  # noqa: E402
    greater_equal_ as _c_greater_equal_,
)
from flag_gems.ops.maximum import maximum as _c_maximum  # noqa: E402
from flag_gems.ops.minimum import minimum as _c_minimum  # noqa: E402
from flag_gems.ops.not_equal import (  # noqa: E402
    not_equal as _c_not_equal,
    not_equal_scalar as _c_not_equal_scalar,
)


def _scalar_cast(A, B):
    """Round the scalar to the tensor dtype first (torch scalar typing: half
    tensors compare against a half-rounded scalar)."""
    return float(torch.tensor(B, dtype=A.dtype).item())


# --- ge / le / ne (tensor) ---------------------------------------------------


@triton.jit
def _ge_kernel(x_ptr, y_ptr, o_ptr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    y = tl.load(y_ptr + offs)
    tl.store(o_ptr + offs, (x.to(tl.float32) >= y).to(o_ptr.dtype.element_ty))


@triton.jit
def _ge_kernel_m(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = tl.load(y_ptr + offs, mask=m)
    tl.store(o_ptr + offs, (x.to(tl.float32) >= y).to(o_ptr.dtype.element_ty), mask=m)


@triton.jit
def _le_kernel(x_ptr, y_ptr, o_ptr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    y = tl.load(y_ptr + offs)
    tl.store(o_ptr + offs, (x.to(tl.float32) <= y).to(o_ptr.dtype.element_ty))


@triton.jit
def _le_kernel_m(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = tl.load(y_ptr + offs, mask=m)
    tl.store(o_ptr + offs, (x.to(tl.float32) <= y).to(o_ptr.dtype.element_ty), mask=m)


@triton.jit
def _ne_kernel(x_ptr, y_ptr, o_ptr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    y = tl.load(y_ptr + offs)
    tl.store(o_ptr + offs, (x.to(tl.float32) != y.to(tl.float32)).to(o_ptr.dtype.element_ty))


@triton.jit
def _ne_kernel_m(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = tl.load(y_ptr + offs, mask=m)
    tl.store(o_ptr + offs, (x.to(tl.float32) != y.to(tl.float32)).to(o_ptr.dtype.element_ty), mask=m)


def ge(A, B):
    if _fast_enabled():
        if _ok2(A, B):
            return _launch_cmp2(_ge_kernel, _ge_kernel_m, A, B)
        o = _cmp_bc_try(A, B, 5)
        if o is not None:
            return o
    return _en.ge(A, B)


def le(A, B):
    if _fast_enabled():
        if _ok2(A, B):
            return _launch_cmp2(_le_kernel, _le_kernel_m, A, B)
        o = _cmp_bc_try(A, B, 3)
        if o is not None:
            return o
    return _en.le(A, B)


def ne(A, B):
    if _fast_enabled():
        if _ok2(A, B):
            return _launch_cmp2(_ne_kernel, _ne_kernel_m, A, B)
        o = _cmp_bc_try(A, B, 1)
        if o is not None:
            return o
    return _en.ne(A, B)


# --- maximum / minimum (select-based, torch NaN / signed-zero parity) ---------


@triton.jit
def _maximum_kernel(x_ptr, y_ptr, o_ptr, BLOCK: tl.constexpr,
                    NAT: tl.constexpr = False):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    y = tl.load(y_ptr + offs)
    if NAT:
        tl.store(o_ptr + offs, _nan_max(x, y))
    else:
        tl.store(o_ptr + offs, _nan_max(x.to(tl.float32), y.to(tl.float32)))


@triton.jit
def _maximum_kernel_m(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr,
                      NAT: tl.constexpr = False):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = tl.load(y_ptr + offs, mask=m)
    if NAT:
        tl.store(o_ptr + offs, _nan_max(x, y), mask=m)
    else:
        tl.store(o_ptr + offs, _nan_max(x.to(tl.float32), y.to(tl.float32)), mask=m)


@triton.jit
def _minimum_kernel(x_ptr, y_ptr, o_ptr, BLOCK: tl.constexpr,
                    NAT: tl.constexpr = False):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    y = tl.load(y_ptr + offs)
    if NAT:
        tl.store(o_ptr + offs, _nan_min(x, y))
    else:
        tl.store(o_ptr + offs, _nan_min(x.to(tl.float32), y.to(tl.float32)))


@triton.jit
def _minimum_kernel_m(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr,
                      NAT: tl.constexpr = False):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = tl.load(y_ptr + offs, mask=m)
    if NAT:
        tl.store(o_ptr + offs, _nan_min(x, y), mask=m)
    else:
        tl.store(o_ptr + offs, _nan_min(x.to(tl.float32), y.to(tl.float32)), mask=m)


# wave3 (campaign 1014night): max/min narrow-in -- eq-form tie select + BLOCK 16384
# (probe33: 1.07-1.18x over the previous form; bits-exact incl +/-0 and NaN).
# wave159: a 256-element floor -- the plain kernel beats the generic
# pointwise_dynamic path at every size below the 65536 default (probe w159/11:
# n=1000 0.087 vs 0.310 ms, n=65536 0.127 vs 0.462) and is NaN/±0 exact.
_MM_BLOCK = 1 << 14
_MM_MIN_N = 256


def maximum(A, B):
    if _fast_enabled() and _ok2(A, B, dtypes=_FLT3, min_n=_MM_MIN_N):
        return _launch2(
            _maximum_kernel, _maximum_kernel_m, A, B, torch.empty_like(A),
            blk=_MM_BLOCK, NAT=_nat16(A),
        )
    if _fast_enabled():
        o = _mm_bc_try(A, B, 0)
        if o is not None:
            return o
    return _c_maximum(A, B)


def minimum(A, B):
    if _fast_enabled() and _ok2(A, B, dtypes=_FLT3, min_n=_MM_MIN_N):
        return _launch2(
            _minimum_kernel, _minimum_kernel_m, A, B, torch.empty_like(A),
            blk=_MM_BLOCK, NAT=_nat16(A),
        )
    if _fast_enabled():
        o = _mm_bc_try(A, B, 1)
        if o is not None:
            return o
    return _c_minimum(A, B)


# --- wave159: broadcast maximum / minimum ------------------------------------
# Same-shape pairs were already on _maximum_kernel / _minimum_kernel, but any
# broadcast pair fell to pointwise_dynamic, whose rank-4 i64 addptr is refused
# by PtrAnalysis: (2,8,1024,1024) vs (1,8,1,1024) f32 466 ms against aten 7.9.
# Reuse the wave157 fold: trailing dims become one column block (each operand
# dense or constant over that tail), the row index splits into <= 3 levels.
_MM_ND_BLOCK = 16384
_MM_ND_TOTAL = 65536
_MM_ND_MIN_COLS = 16
_MM_ND_GATE = 1 << 18


@triton.jit
def _mm_nd_kernel(a_ptr, b_ptr, o_ptr,
                  as0, as1, as2, bs0, bs1, bs2,
                  n1, n2, ncol, nrows, R,
                  LEVELS: tl.constexpr, AC: tl.constexpr, BC: tl.constexpr,
                  MODE: tl.constexpr, BSEL: tl.constexpr, FASTEDGE: tl.constexpr,
                  BLOCK: tl.constexpr):
    # Torch keeps the *second* operand's bits when both compare equal at any
    # size the fast paths cover (probe w161/10: maximum(+0,-0) -> -0 and
    # maximum(-0,+0) -> +0 for both f16 and f32 from n=256 up; the wave159
    # "first operand" reading came from a 4-element tensor, where aten uses a
    # different scalar loop), and returns a NaN operand's payload.  A select
    # whose value is a scalar (a column-constant operand) costs 20 ms a pass on
    # this backend (probe w159/5: 84 ms vs 8.5), so the fixups are integer
    # bit-selects: integer splat is cheap, predicate splat is not.
    r0 = tl.program_id(0) * R
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mcol = col < ncol
    for k in range(0, R):
        r = r0 + k
        ok = r < nrows
        rr = tl.minimum(r, nrows - 1)
        if LEVELS == 1:
            i0 = rr
            i1 = 0
            i2 = 0
        elif LEVELS == 2:
            i0 = rr // n1
            i1 = rr % n1
            i2 = 0
        else:
            q = n1 * n2
            i0 = rr // q
            rem = rr % q
            i1 = rem // n2
            i2 = rem % n2
        m = mcol & ok
        abase = i0 * as0 + i1 * as1 + i2 * as2
        bbase = i0 * bs0 + i1 * bs1 + i2 * bs2
        if AC:
            xa = tl.load(a_ptr + abase).to(tl.float32)
        else:
            xa = _ldw(a_ptr + abase + col, m, FASTEDGE).to(tl.float32)
        if BC:
            xb = tl.load(b_ptr + bbase).to(tl.float32)
        else:
            xb = _ldw(b_ptr + bbase + col, m, FASTEDGE).to(tl.float32)
        if BSEL:
            if MODE == 0:
                res = tl.maximum(xa, xb)
            else:
                res = tl.minimum(xa, xb)
            rb = res.to(tl.int32, bitcast=True)
            ab = xa.to(tl.int32, bitcast=True)
            bbi = xb.to(tl.int32, bitcast=True)
            keep_a = (xa != xa).to(tl.int32) * -1
            # tie: torch keeps b; both masks stay in int space (a bool-typed
            # scalar | vector forces a predicate splat at 1.5 GB/s, probe
            # w161/13: this line in bool form cost 9.6 -> 74.3 ms at 16.8M)
            keep_b = ((xb != xb).to(tl.int32) * -1) | ((xa == xb).to(tl.int32) * -1)
            rb = rb ^ ((rb ^ ab) & keep_a)
            rb = rb ^ ((rb ^ bbi) & keep_b)
            _stw(o_ptr + rr * ncol + col, rb.to(tl.float32, bitcast=True), m, FASTEDGE)
        else:
            if MODE == 0:
                res = tl.where(xa != xa, xa, tl.where(xb != xb, xb, tl.maximum(xa, xb)))
            else:
                res = tl.where(xa != xa, xa, tl.where(xb != xb, xb, tl.minimum(xa, xb)))
            res = tl.where(xa == xb, xb, res)
            _stw(o_ptr + rr * ncol + col, res, m, FASTEDGE)


def _mm_bc_try(A, B, mode):
    """Broadcast maximum/minimum; None when the shapes/strides do not fold."""
    if not isinstance(A, torch.Tensor) or not isinstance(B, torch.Tensor):
        return None
    if A.dtype != B.dtype or A.dtype not in _FLT3:
        return None
    try:
        shape = tuple(torch.broadcast_shapes(tuple(A.shape), tuple(B.shape)))
    except Exception:
        return None
    r = len(shape)
    if r < 1 or r > 6:
        return None
    n = 1
    for s in shape:
        n *= s
    if n < _MM_ND_GATE:
        return None
    plan = _bc_fold(shape, (A, B))
    if plan is None:
        return None
    cols, rows, levels, info = plan
    if cols < _MM_ND_MIN_COLS:
        return None
    o = torch.empty(shape, dtype=A.dtype)
    a_, b_ = info
    ascalar = a_[3] == 0
    bscalar = b_[3] == 0
    blk = min(_MM_ND_BLOCK, 1 << max(0, (cols - 1).bit_length()))
    nr = max(1, min(_MM_ND_TOTAL // blk, 64, triton.cdiv(rows, 16)))
    # the out-of-range rows rewrite the last row with its own values, so an
    # unmasked edge is idempotent at any rows-per-program (probe w159/10:
    # 4Dch f32 12.36 -> 7.67 ms, 65536x256 12.57 -> 7.78 ms)
    fastedge = cols == blk
    grid = (triton.cdiv(rows, nr), triton.cdiv(cols, blk))
    _mm_nd_kernel[grid](
        A, B, o,
        a_[0], a_[1], a_[2], b_[0], b_[1], b_[2],
        (int(shape[1]) if levels >= 2 else 1),
        (int(shape[2]) if levels >= 3 else 1),
        cols, rows, nr,
        LEVELS=levels, AC=ascalar, BC=bscalar, MODE=mode,
        BSEL=(ascalar or bscalar), FASTEDGE=fastedge, BLOCK=blk,
    )
    return o


# --- in-place comparisons (bool result cast into the float operand) ----------


def _launch_ip(kern, kern_m, A, B):
    n = A.numel()
    grid = (triton.cdiv(n, _BLOCK),)
    if n % _BLOCK == 0:
        kern[grid](A, B, BLOCK=_BLOCK)
    else:
        kern_m[grid](A, B, n, BLOCK=_BLOCK)
    return A


@triton.jit
def _gt_ip_kernel(x_ptr, y_ptr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    y = tl.load(y_ptr + offs)
    tl.store(x_ptr + offs, (x.to(tl.float32) > y).to(x_ptr.dtype.element_ty))


@triton.jit
def _gt_ip_kernel_m(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = tl.load(y_ptr + offs, mask=m)
    tl.store(x_ptr + offs, (x.to(tl.float32) > y).to(x_ptr.dtype.element_ty), mask=m)


@triton.jit
def _lt_ip_kernel(x_ptr, y_ptr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    y = tl.load(y_ptr + offs)
    tl.store(x_ptr + offs, (x.to(tl.float32) < y).to(x_ptr.dtype.element_ty))


@triton.jit
def _lt_ip_kernel_m(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = tl.load(y_ptr + offs, mask=m)
    tl.store(x_ptr + offs, (x.to(tl.float32) < y).to(x_ptr.dtype.element_ty), mask=m)


@triton.jit
def _eq_ip_kernel(x_ptr, y_ptr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    y = tl.load(y_ptr + offs)
    tl.store(x_ptr + offs, (x.to(tl.float32) == y.to(tl.float32)).to(x_ptr.dtype.element_ty))


@triton.jit
def _eq_ip_kernel_m(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = tl.load(y_ptr + offs, mask=m)
    tl.store(x_ptr + offs, (x.to(tl.float32) == y.to(tl.float32)).to(x_ptr.dtype.element_ty), mask=m)


@triton.jit
def _ge_ip_kernel(x_ptr, y_ptr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    y = tl.load(y_ptr + offs)
    tl.store(x_ptr + offs, (x.to(tl.float32) >= y).to(x_ptr.dtype.element_ty))


@triton.jit
def _ge_ip_kernel_m(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = tl.load(y_ptr + offs, mask=m)
    tl.store(x_ptr + offs, (x.to(tl.float32) >= y).to(x_ptr.dtype.element_ty), mask=m)


@triton.jit
def _le_ip_kernel(x_ptr, y_ptr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    y = tl.load(y_ptr + offs)
    tl.store(x_ptr + offs, (x.to(tl.float32) <= y).to(x_ptr.dtype.element_ty))


@triton.jit
def _le_ip_kernel_m(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = tl.load(y_ptr + offs, mask=m)
    tl.store(x_ptr + offs, (x.to(tl.float32) <= y).to(x_ptr.dtype.element_ty), mask=m)


@triton.jit
def _ne_ip_kernel(x_ptr, y_ptr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    y = tl.load(y_ptr + offs)
    tl.store(x_ptr + offs, (x.to(tl.float32) != y.to(tl.float32)).to(x_ptr.dtype.element_ty))


@triton.jit
def _ne_ip_kernel_m(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = tl.load(y_ptr + offs, mask=m)
    tl.store(x_ptr + offs, (x.to(tl.float32) != y.to(tl.float32)).to(x_ptr.dtype.element_ty), mask=m)


def gt_tensor_(A, B):
    if _fast_enabled() and _ok2(A, B):
        return _launch_ip(_gt_ip_kernel, _gt_ip_kernel_m, A, B)
    return _en.gt_tensor_(A, B)


def lt_(A, B):
    if _fast_enabled() and _ok2(A, B):
        return _launch_ip(_lt_ip_kernel, _lt_ip_kernel_m, A, B)
    return _en.lt_(A, B)


def eq_(A, B):
    if _fast_enabled() and _ok2(A, B):
        return _launch_ip(_eq_ip_kernel, _eq_ip_kernel_m, A, B)
    return _en.eq_(A, B)


def le_(A, B):
    if _fast_enabled() and _ok2(A, B):
        return _launch_ip(_le_ip_kernel, _le_ip_kernel_m, A, B)
    return _en.le_(A, B)


def ne_(A, B):
    if _fast_enabled() and _ok2(A, B):
        return _launch_ip(_ne_ip_kernel, _ne_ip_kernel_m, A, B)
    return _en.ne_(A, B)


def less_(A, B):
    if _fast_enabled() and _ok2(A, B):
        return _launch_ip(_lt_ip_kernel, _lt_ip_kernel_m, A, B)
    return _en.less_(A, B)


def greater_equal_(A, B):
    if _fast_enabled() and _ok2(A, B):
        return _launch_ip(_ge_ip_kernel, _ge_ip_kernel_m, A, B)
    return _c_greater_equal_(A, B)


def not_equal_(A, B):
    if _fast_enabled() and _ok2(A, B):
        return _launch_ip(_ne_ip_kernel, _ne_ip_kernel_m, A, B)
    return _en.not_equal_(A, B)


# --- scalar comparisons ------------------------------------------------------


@triton.jit
def _gt_scalar_kernel(x_ptr, o_ptr, v, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    tl.store(o_ptr + offs, (x.to(tl.float32) > v).to(o_ptr.dtype.element_ty))


@triton.jit
def _gt_scalar_kernel_m(x_ptr, o_ptr, v, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    tl.store(o_ptr + offs, (x.to(tl.float32) > v).to(o_ptr.dtype.element_ty), mask=m)


@triton.jit
def _ge_scalar_kernel(x_ptr, o_ptr, v, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    tl.store(o_ptr + offs, (x.to(tl.float32) >= v).to(o_ptr.dtype.element_ty))


@triton.jit
def _ge_scalar_kernel_m(x_ptr, o_ptr, v, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    tl.store(o_ptr + offs, (x.to(tl.float32) >= v).to(o_ptr.dtype.element_ty), mask=m)


@triton.jit
def _lt_scalar_kernel(x_ptr, o_ptr, v, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    tl.store(o_ptr + offs, (x.to(tl.float32) < v).to(o_ptr.dtype.element_ty))


@triton.jit
def _lt_scalar_kernel_m(x_ptr, o_ptr, v, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    tl.store(o_ptr + offs, (x.to(tl.float32) < v).to(o_ptr.dtype.element_ty), mask=m)


@triton.jit
def _le_scalar_kernel(x_ptr, o_ptr, v, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    tl.store(o_ptr + offs, (x.to(tl.float32) <= v).to(o_ptr.dtype.element_ty))


@triton.jit
def _le_scalar_kernel_m(x_ptr, o_ptr, v, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    tl.store(o_ptr + offs, (x.to(tl.float32) <= v).to(o_ptr.dtype.element_ty), mask=m)


@triton.jit
def _eq_scalar_kernel(x_ptr, o_ptr, v, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    tl.store(o_ptr + offs, (x.to(tl.float32) == v).to(o_ptr.dtype.element_ty))


@triton.jit
def _eq_scalar_kernel_m(x_ptr, o_ptr, v, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    tl.store(o_ptr + offs, (x.to(tl.float32) == v).to(o_ptr.dtype.element_ty), mask=m)


@triton.jit
def _ne_scalar_kernel(x_ptr, o_ptr, v, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    tl.store(o_ptr + offs, (x.to(tl.float32) != v).to(o_ptr.dtype.element_ty))


@triton.jit
def _ne_scalar_kernel_m(x_ptr, o_ptr, v, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    tl.store(o_ptr + offs, (x.to(tl.float32) != v).to(o_ptr.dtype.element_ty), mask=m)


def _sc_ok(A, B) -> bool:
    return _fast_enabled() and _ok1(A) and _scalar(B)


def gt_scalar(A, B):
    if _sc_ok(A, B):
        return _launch_cmp1(_gt_scalar_kernel, _gt_scalar_kernel_m, A, _scalar_cast(A, B))
    return _en.gt_scalar(A, B)


def ge_scalar(A, B):
    if _sc_ok(A, B):
        return _launch_cmp1(_ge_scalar_kernel, _ge_scalar_kernel_m, A, _scalar_cast(A, B))
    return _en.ge_scalar(A, B)


def lt_scalar(A, B):
    if _sc_ok(A, B):
        return _launch_cmp1(_lt_scalar_kernel, _lt_scalar_kernel_m, A, _scalar_cast(A, B))
    return _en.lt_scalar(A, B)


def le_scalar(A, B):
    if _sc_ok(A, B):
        return _launch_cmp1(_le_scalar_kernel, _le_scalar_kernel_m, A, _scalar_cast(A, B))
    return _en.le_scalar(A, B)


def eq_scalar(A, B):
    if _sc_ok(A, B):
        return _launch_cmp1(_eq_scalar_kernel, _eq_scalar_kernel_m, A, _scalar_cast(A, B))
    return _en.eq_scalar(A, B)


def ne_scalar(A, B):
    if _sc_ok(A, B):
        return _launch_cmp1(_ne_scalar_kernel, _ne_scalar_kernel_m, A, _scalar_cast(A, B))
    return _en.ne_scalar(A, B)


# --- aliases: greater* / less_equal* / not_equal* ride the same kernels -------


def greater(A, B):
    if _fast_enabled():
        if _ok2(A, B):
            return _launch_cmp2(_gt_kernel, _gt_kernel_m, A, B)
        o = _cmp_bc_try(A, B, 4)
        if o is not None:
            return o
    return _c_greater(A, B)


def greater_out(A, B, *, out=None):
    if out is None:
        return greater(A, B)
    if (
        _fast_enabled()
        and _ok2(A, B)
        and isinstance(out, torch.Tensor)
        and out.dtype == torch.bool
        and out.is_contiguous()
        and out.shape == A.shape
    ):
        _launch_cmp2(_gt_kernel, _gt_kernel_m, A, B, out)
        return out
    return _c_greater_out(A, B, out=out)


def greater_scalar(A, B):
    if _sc_ok(A, B):
        return _launch_cmp1(_gt_scalar_kernel, _gt_scalar_kernel_m, A, _scalar_cast(A, B))
    return _c_greater_scalar(A, B)


def greater_scalar_out(A, B, *, out=None):
    if out is None:
        return greater_scalar(A, B)
    if (
        _fast_enabled()
        and _ok1(A)
        and _scalar(B)
        and isinstance(out, torch.Tensor)
        and out.dtype == torch.bool
        and out.is_contiguous()
        and out.shape == A.shape
    ):
        _launch_cmp1(_gt_scalar_kernel, _gt_scalar_kernel_m, A, _scalar_cast(A, B), out)
        return out
    return _c_greater_scalar_out(A, B, out=out)


def less_equal(A, B):
    if _fast_enabled():
        if _ok2(A, B):
            return _launch_cmp2(_le_kernel, _le_kernel_m, A, B)
        o = _cmp_bc_try(A, B, 3)
        if o is not None:
            return o
    return _en.less_equal(A, B)


def less_equal_scalar(A, B):
    if _sc_ok(A, B):
        return _launch_cmp1(_le_scalar_kernel, _le_scalar_kernel_m, A, _scalar_cast(A, B))
    return _en.less_equal_scalar(A, B)


def less_equal_(A, B):
    if _fast_enabled() and _ok2(A, B):
        return _launch_ip(_le_ip_kernel, _le_ip_kernel_m, A, B)
    return _en.less_equal_(A, B)


def not_equal(A, B):
    if _fast_enabled():
        if _ok2(A, B):
            return _launch_cmp2(_ne_kernel, _ne_kernel_m, A, B)
        o = _cmp_bc_try(A, B, 1)
        if o is not None:
            return o
    return _c_not_equal(A, B)


def not_equal_scalar(A, B):
    if _sc_ok(A, B):
        return _launch_cmp1(_ne_scalar_kernel, _ne_scalar_kernel_m, A, _scalar_cast(A, B))
    return _c_not_equal_scalar(A, B)


# --- wave158: broadcast comparisons ------------------------------------------
# Same-shape comparisons were already on _launch_cmp2, but any broadcast pair
# fell to the generic pointwise_dynamic kernel, whose rank-4 i64 addptr is
# refused by PtrAnalysis and runs per lane: lt (2,8,1024,1024) f32 112.1 ms
# against aten 7.8.  The fold below is the wave157 where recipe reused for a
# predicate: trailing dims fold into one column block (each operand dense or
# constant over that tail), the row index splits into <= 3 levels, one program
# = R rows x BLOCK columns, predicate stored as a byte through the uint8 view
# of the bool output.
_CMP_ND_BLOCK = 16384
_CMP_ND_TOTAL = 65536
_CMP_ND_MIN_COLS = 16
_CMP_ND_GATE = 1 << 18

_CMP_MODE = {
    "_eq_kernel": 0,
    "_ne_kernel": 1,
    "_lt_kernel": 2,
    "_le_kernel": 3,
    "_gt_kernel": 4,
    "_ge_kernel": 5,
}


@triton.jit
def _cmp_nd_kernel(a_ptr, b_ptr, o_ptr,
                   as0, as1, as2, bs0, bs1, bs2,
                   n1, n2, ncol, nrows, R,
                   LEVELS: tl.constexpr, AC: tl.constexpr, BC: tl.constexpr,
                   MODE: tl.constexpr, FASTEDGE: tl.constexpr,
                   BLOCK: tl.constexpr):
    r0 = tl.program_id(0) * R
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mcol = col < ncol
    for k in range(0, R):
        r = r0 + k
        ok = r < nrows
        rr = tl.minimum(r, nrows - 1)
        if LEVELS == 1:
            i0 = rr
            i1 = 0
            i2 = 0
        elif LEVELS == 2:
            i0 = rr // n1
            i1 = rr % n1
            i2 = 0
        else:
            q = n1 * n2
            i0 = rr // q
            rem = rr % q
            i1 = rem // n2
            i2 = rem % n2
        m = mcol & ok
        abase = i0 * as0 + i1 * as1 + i2 * as2
        bbase = i0 * bs0 + i1 * bs1 + i2 * bs2
        if AC:
            xa = tl.load(a_ptr + abase)
        else:
            xa = _ldw(a_ptr + abase + col, m, FASTEDGE)
        if BC:
            xb = tl.load(b_ptr + bbase)
        else:
            xb = _ldw(b_ptr + bbase + col, m, FASTEDGE)
        if MODE == 0:
            c = xa == xb
        elif MODE == 1:
            c = xa != xb
        elif MODE == 2:
            c = xa < xb
        elif MODE == 3:
            c = xa <= xb
        elif MODE == 4:
            c = xa > xb
        else:
            c = xa >= xb
        _stw(o_ptr + rr * ncol + col, c.to(tl.uint8), m, FASTEDGE)


def _cmp_bc_try(A, B, mode, out=None):
    """Broadcast comparison; None when the shapes/strides do not fold."""
    if not isinstance(A, torch.Tensor) or not isinstance(B, torch.Tensor):
        return None
    if A.dtype != B.dtype or A.dtype not in _FLT2:
        return None
    try:
        shape = tuple(torch.broadcast_shapes(tuple(A.shape), tuple(B.shape)))
    except Exception:
        return None
    if len(shape) < 1 or len(shape) > 6:
        return None
    n = 1
    for s in shape:
        n *= s
    if n < _CMP_ND_GATE:
        return None
    if out is None:
        o = torch.empty(shape, dtype=torch.bool)
    else:
        if not out.is_contiguous() or out.dtype != torch.bool:
            return None
        if tuple(out.shape) != shape:
            return None
        o = out
    plan = _bc_fold(shape, (A, B))
    if plan is None:
        return None
    cols, rows, levels, info = plan
    if cols < _CMP_ND_MIN_COLS:
        return None
    cell = o.view(torch.uint8)
    blk = min(_CMP_ND_BLOCK, 1 << max(0, (cols - 1).bit_length()))
    nr = max(1, min(_CMP_ND_TOTAL // blk, 64, triton.cdiv(rows, 16)))
    fastedge = cols == blk and nr <= 32
    grid = (triton.cdiv(rows, nr), triton.cdiv(cols, blk))
    as_, bs = info
    _cmp_nd_kernel[grid](
        A, B, cell,
        as_[0], as_[1], as_[2], bs[0], bs[1], bs[2],
        (int(shape[1]) if levels >= 2 else 1),
        (int(shape[2]) if levels >= 3 else 1),
        cols, rows, nr,
        LEVELS=levels, AC=(as_[3] == 0), BC=(bs[3] == 0), MODE=mode,
        FASTEDGE=fastedge, BLOCK=blk,
    )
    return o


# --- wave221: broadcast add/sub ----------------------------------------------
# Same-shape add/sub run on the flat kernels, but any broadcast pair fell to
# pointwise_dynamic: (4096,4096)+(1,4096) took 57 ms against 5.1 for the
# same-shape flat add, and a 4-D residual add (2,32,1024,64)+(1,32,1,64) took
# 30 ms at 4.2M.  wave158/159 already fold a broadcast tail into one column
# block for comparisons and max/min; the same fold carries add/sub, with the
# arithmetic kept in the element dtype (one rounding, bitwise equal to aten).
_AS_ND_BLOCK = 16384
_AS_ND_TOTAL = 65536
_AS_ND_MIN_COLS = 16
_AS_ND_GATE = 1 << 18


@triton.jit
def _as_nd_kernel(a_ptr, b_ptr, o_ptr, alpha,
                  as0, as1, as2, bs0, bs1, bs2,
                  n1, n2, ncol, nrows, R,
                  LEVELS: tl.constexpr, AC: tl.constexpr, BC: tl.constexpr,
                  MODE: tl.constexpr, A1: tl.constexpr,
                  FASTEDGE: tl.constexpr,
                  BLOCK: tl.constexpr):
    r0 = tl.program_id(0) * R
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mcol = col < ncol
    for k in range(0, R):
        r = r0 + k
        ok = r < nrows
        rr = tl.minimum(r, nrows - 1)
        if LEVELS == 1:
            i0 = rr
            i1 = 0
            i2 = 0
        elif LEVELS == 2:
            i0 = rr // n1
            i1 = rr % n1
            i2 = 0
        else:
            q = n1 * n2
            i0 = rr // q
            rem = rr % q
            i1 = rem // n2
            i2 = rem % n2
        m = mcol & ok
        abase = i0 * as0 + i1 * as1 + i2 * as2
        bbase = i0 * bs0 + i1 * bs1 + i2 * bs2
        if AC:
            xa = tl.load(a_ptr + abase)
        else:
            xa = _ldw(a_ptr + abase + col, m, FASTEDGE)
        if BC:
            xb = tl.load(b_ptr + bbase)
        else:
            xb = _ldw(b_ptr + bbase + col, m, FASTEDGE)
        if A1:
            if MODE == 0:
                res = xa + xb
            else:
                res = xa - xb
        else:
            # f32 alpha, one rounding -- the arithmetic the generic
            # elemwise_nested path uses (probe w223/16: 0 words differ at
            # f16/bf16 alpha 1.7), so the fast path changes no numbers
            if MODE == 0:
                res = xa + xb * alpha
            else:
                res = xa - xb * alpha
        _stw(o_ptr + rr * ncol + col, res, m, FASTEDGE)


def _as_bc_try(A, B, mode, out=None, alpha=1.0):
    """Broadcast add/sub (mode 0 add, 1 sub); None when shapes do not fold.

    ``alpha`` is folded into the kernel as ``x +/- y * alpha`` (wave223) with
    the f32 multiply and one rounding -- exactly the arithmetic the generic
    elemwise_nested path used, so the fast route changes no numbers.  All three
    float dtypes qualify.
    """
    if not isinstance(A, torch.Tensor) or not isinstance(B, torch.Tensor):
        return None
    if A.dtype != B.dtype or A.dtype not in _FLT3:
        return None
    # The broadcast output is at least as large as either operand, so this
    # cheap floor check keeps small pairs off the shape/stride work below
    # (65K add: 0.55 -> 0.48 ms once skipped, probe w221/2).
    if max(A.numel(), B.numel()) < _AS_ND_GATE:
        return None
    try:
        shape = tuple(torch.broadcast_shapes(tuple(A.shape), tuple(B.shape)))
    except Exception:
        return None
    if len(shape) < 1 or len(shape) > 6:
        return None
    n = 1
    for s in shape:
        n *= s
    if n < _AS_ND_GATE:
        return None
    if out is None:
        o = torch.empty(shape, dtype=A.dtype)
    else:
        if (
            not isinstance(out, torch.Tensor)
            or not out.is_contiguous()
            or out.dtype != A.dtype
            or tuple(out.shape) != tuple(shape)
        ):
            return None
        o = out
    plan = _bc_fold(shape, (A, B))
    if plan is None:
        return None
    cols, rows, levels, info = plan
    if cols < _AS_ND_MIN_COLS:
        return None
    if A.dtype == torch.float32 and alpha != 1:
        # aten's f32 alpha tail contracts per thread chunk; stay on shapes where
        # our unfoldable column block and the chunk grain divide cleanly
        if cols % 16 or n % 1024:
            return None
    a_, b_ = info
    blk = min(_AS_ND_BLOCK, 1 << max(0, (cols - 1).bit_length()))
    want = max(1, min(_AS_ND_TOTAL // blk, 64, triton.cdiv(rows, 16)))
    # Exact row coverage only: the wave159 clamp trick (out-of-range rows rewrite
    # the last row) is not safe here because ``out`` may alias ``A`` -- probe
    # w221/5, rows 3000 with 16 rows/program and an unmasked edge corrupted the
    # last row on the in-place form (masked path and a separate out are clean).
    # Shrinking nr to a divisor of rows keeps every program's rows in range.
    nr = want
    while nr > 1 and rows % nr:
        nr -= 1
    # A full column block needs no mask; a block count that divides cols exactly
    # is also mask-free (res4d: cols 65536 = 4 x 16384; masked 16-bit loads run
    # at 0.9 GB/s against 20 unmasked, probe w221/3).
    fastedge = cols % blk == 0
    grid = (triton.cdiv(rows, nr), triton.cdiv(cols, blk))
    _as_nd_kernel[grid](
        A, B, o, float(alpha),
        a_[0], a_[1], a_[2], b_[0], b_[1], b_[2],
        (int(shape[1]) if levels >= 2 else 1),
        (int(shape[2]) if levels >= 3 else 1),
        cols, rows, nr,
        LEVELS=levels, AC=(a_[3] == 0), BC=(b_[3] == 0), MODE=mode,
        A1=(alpha == 1), FASTEDGE=fastedge, BLOCK=blk,
    )
    return o


# --- wave222: periodic-operand add/sub for narrow trailing dims ---------------
# wave221's fold stops at the deepest tail it can fold, so the residual add
# (2,32,1024,64)+(1,32,1,64) folds to 64 columns -- and a 64-lane 16-bit row is
# 128 bytes, where the backend falls back to its scalar path (28.5 ms at 4.2M
# against 1.5 for the same-shape flat kernel).  The mul lesson (mul.py, wave219)
# carries over: every in-kernel way to widen a 64-lane periodic operand costs
# more than the narrow row itself, so the operand is materialised once -- SPAN
# copies of one slab's row vector -- and the arithmetic runs on a dense
# SPAN*C-lane block.  Unlike mul's rep path this takes any number of broadcast
# dims; all it needs is that the dims where the small operand is constant form
# a suffix of the row dims, so each program walks RUN adjacent rows of one
# outer combination against a single row vector.
_AS_REP_LAST = (16, 32, 64)
_AS_REP_BLOCK = 256
_AS_REP_GROUPS = 2


@triton.jit
def _as_rep_build_kernel(b_ptr, r_ptr,
                         C: tl.constexpr, SPAN: tl.constexpr,
                         M1: tl.constexpr, M2: tl.constexpr,
                         BS0: tl.constexpr, BS1: tl.constexpr,
                         BS2: tl.constexpr):
    """Write SPAN copies of one slab's row vector into the periodic buffer.

    Slab ``s`` enumerates the dims the small operand varies over in row-major
    order; M1/M2 are the sizes of its second and third such dims (1 when
    absent) and BS* their element strides.
    """
    s = tl.program_id(0)
    q = M1 * M2
    j0 = s // q
    rem = s % q
    j1 = rem // M2
    j2 = rem % M2
    bbase = j0 * BS0 + j1 * BS1 + j2 * BS2
    c = tl.arange(0, C)
    v = tl.load(b_ptr + bbase + c)
    base = s * (SPAN * C)
    for i in tl.static_range(SPAN):
        tl.store(r_ptr + base + i * C + c, v)


@triton.jit
def _as_rep_kernel(a_ptr, r_ptr, o_ptr, RUN, alpha,
                   C: tl.constexpr, SPAN: tl.constexpr, RPP: tl.constexpr,
                   N0: tl.constexpr, N1: tl.constexpr, N2: tl.constexpr,
                   V0: tl.constexpr, V1: tl.constexpr, V2: tl.constexpr,
                   O0: tl.constexpr, O1: tl.constexpr, O2: tl.constexpr,
                   MODE: tl.constexpr, SMALL_FIRST: tl.constexpr,
                   A1: tl.constexpr):
    """Dense SPAN*C-lane add/sub against the periodic buffer.

    grid = (outer combinations, row groups per run).  A program owns RUN
    adjacent rows of one outer combination; the periodic operand for those
    rows is one contiguous SPAN*C block of the buffer, loaded once, so the
    inner loop is a flat contiguous load / arithmetic / store; a group whose
    row count is not a multiple of SPAN closes with one masked block.  ``alpha``
    scales the second torch argument (B) wherever it enters the expression, in
    f32 with a single rounding -- the generic path's arithmetic.
    """
    oidx = tl.program_id(0)
    grp = tl.program_id(1)
    i2 = oidx % N2
    q = oidx // N2
    i1 = q % N1
    i0 = q // N1
    obase = i0 * O0 + i1 * O1 + i2 * O2
    s = 0
    if V0:
        s = s * N0 + i0
    if V1:
        s = s * N1 + i1
    if V2:
        s = s * N2 + i2
    BLOCK: tl.constexpr = SPAN * C
    c = tl.arange(0, BLOCK)
    rep = tl.load(r_ptr + s * BLOCK + c)
    r0 = grp * RPP
    n = tl.minimum(RUN - r0, RPP)
    base = obase + r0 * C
    full = (n // SPAN) * SPAN
    for i in range(0, full, SPAN):
        va = tl.load(a_ptr + base + i * C + c)
        if SMALL_FIRST:
            if MODE == 1:
                if A1:
                    res = rep - va
                else:
                    res = rep - va * alpha
            else:
                if A1:
                    res = va + rep
                else:
                    res = va * alpha + rep
        else:
            if MODE == 1:
                if A1:
                    res = va - rep
                else:
                    res = va - rep * alpha
            else:
                if A1:
                    res = va + rep
                else:
                    res = va + rep * alpha
        tl.store(o_ptr + base + i * C + c, res)
    if full < n:
        # wave225: the run no longer has to tile the block.  The last block of
        # a group carries n - full rows, 1 .. SPAN-1 of them real; the rows
        # past them belong to the next slab (a different row vector) or past
        # the tensor, so load and store are masked by row index.  The mask is
        # ``c < rows_left * C`` -- the offset-vs-scalar shape the backend's
        # mask analysis understands, so the block is not scalarised.  ``rep``
        # is still the same slab-wide vector, so the arithmetic is unchanged.
        m = c < (n - full) * C
        off = base + full * C + c
        va = tl.load(a_ptr + off, mask=m, other=0.0)
        if SMALL_FIRST:
            if MODE == 1:
                if A1:
                    res = rep - va
                else:
                    res = rep - va * alpha
            else:
                if A1:
                    res = va + rep
                else:
                    res = va * alpha + rep
        else:
            if MODE == 1:
                if A1:
                    res = va - rep
                else:
                    res = va - rep * alpha
            else:
                if A1:
                    res = va + rep
                else:
                    res = va + rep * alpha
        tl.store(o_ptr + off, res, mask=m)


def _as_bc_rep_try(A, B, mode, out=None, alpha=1.0):
    """Narrow periodic-operand add/sub (mode 0 add, 1 sub); None when the pair
    does not fit the periodic buffer.

    Accepted only when one operand is the dense output itself, the other is
    dense in its own right with the last dim equal to the output's, and the
    dims where the small operand is size 1 form a suffix of the row dims.
    ``alpha`` is applied to whichever operand plays ``y`` in ``x +/- y * alpha``
    -- in the build kernel when that is the small one, in the hot loop when it
    is the dense one -- always with alpha rounded to the element dtype and the
    product rounded before the add, as aten does.
    """
    if not isinstance(A, torch.Tensor) or not isinstance(B, torch.Tensor):
        return None
    if A.dtype != B.dtype or A.dtype not in _FLT3:
        return None
    if os.environ.get("FLAGGEMS_SPACEMIT_AS_BC_REP", "1") == "0":
        return None
    # Same floor as the fold path: the scratch build and the second launch
    # only pay off once there is real work (probe w222/1).
    if max(A.numel(), B.numel()) < _AS_ND_GATE:
        return None
    try:
        shape = tuple(
            int(s) for s in torch.broadcast_shapes(tuple(A.shape), tuple(B.shape))
        )
    except Exception:
        return None
    r = len(shape)
    if r < 2 or r > 6:
        return None
    if tuple(A.shape) == tuple(B.shape):
        return None
    C = shape[-1]
    if C not in _AS_REP_LAST or C * A.element_size() > 256:
        return None
    if tuple(A.shape) == shape and A.is_contiguous():
        dense, small = A, B
    elif tuple(B.shape) == shape and B.is_contiguous():
        dense, small = B, A
    else:
        return None
    if not small.is_contiguous():
        return None
    n = 1
    for s in shape:
        n *= s
    # A 256-byte row (f32 at 64 columns) already runs at bandwidth on the fold
    # path; there the scratch build and the extra launch only pay off above
    # 2M elements ((4096,64)+(1,64) f32 0.40 -> 0.47, probe w222/2).
    floor = 1 << 21 if C * A.element_size() > 128 else _AS_ND_GATE
    if n < floor or n >= 2**31:
        return None
    if A.dtype == torch.float32 and alpha != 1 and n % 1024:
        return None
    pad = r - small.dim()
    if pad < 0:
        return None
    sh = (1,) * pad + tuple(int(s) for s in small.shape)
    if sh[-1] != C:
        return None
    for e in range(r):
        if sh[e] not in (1, shape[e]):
            return None
    # all dims the small operand is constant in must come after the last dim
    # it varies in: only then are those rows adjacent in the output
    p = 0
    for e in range(r - 2, -1, -1):
        if sh[e] != 1:
            p = e + 1
            break
    if p > 3:
        return None
    run = 1
    for e in range(p, r - 1):
        run *= shape[e]
    span = max(1, _AS_REP_BLOCK // C)
    # The hot loop masks its last partial block (wave225), so the block no
    # longer has to divide the run: 1023 rows at 64 columns used to halve all
    # the way down to SPAN=1 -- a 64-lane block at 8.4 ms against 1.5 for the
    # 256-lane one.  Keep the widest block and narrow only when the run is too
    # short to fill it a few times.
    while span > 1 and run < 4 * span:
        span //= 2
    if run < 4 * span:
        return None
    slabs = 1
    vsizes = []
    vstr = []
    for e in range(p):
        if sh[e] != 1:
            slabs *= shape[e]
            vsizes.append(shape[e])
            vstr.append(int(small.stride()[e - pad]))
    while len(vsizes) < 3:
        vsizes.append(1)
        vstr.append(0)
    if max(vstr) >= 2**31:
        return None
    # keep the buffer at or under a quarter of the output (mul's rule)
    if slabs * span * C * 4 > n:
        return None
    if out is None:
        o = torch.empty(shape, dtype=A.dtype)
    else:
        if (
            not isinstance(out, torch.Tensor)
            or not out.is_contiguous()
            or out.dtype != A.dtype
            or tuple(out.shape) != shape
        ):
            return None
        o = out
    # element strides of the first three output dims (out is dense)
    tail = [1] * (r + 1)
    for e in range(r - 1, -1, -1):
        tail[e] = tail[e + 1] * shape[e]
    ost = [tail[e + 1] if e + 1 <= r else 0 for e in range(3)]
    if max(ost) >= 2**31:
        return None
    rep = torch.empty(slabs * span * C, dtype=A.dtype, device=A.device)
    _as_rep_build_kernel[(slabs,)](
        small, rep,
        C=C, SPAN=span, M1=vsizes[1], M2=vsizes[2],
        BS0=vstr[0], BS1=vstr[1], BS2=vstr[2], num_warps=1,
    )
    rpp = -(-run // _AS_REP_GROUPS)
    rpp = -(-rpp // span) * span
    grid = (n // (run * C), -(-run // rpp))
    _as_rep_kernel[grid](
        dense, rep, o, run, float(alpha),
        C=C, SPAN=span, RPP=rpp,
        N0=(shape[0] if p >= 1 else 1),
        N1=(shape[1] if p >= 2 else 1),
        N2=(shape[2] if p >= 3 else 1),
        V0=(p >= 1 and sh[0] != 1),
        V1=(p >= 2 and sh[1] != 1),
        V2=(p >= 3 and sh[2] != 1),
        O0=ost[0], O1=ost[1], O2=ost[2],
        MODE=mode, SMALL_FIRST=(small is A), A1=(alpha == 1),
        num_warps=1,
    )
    return o
