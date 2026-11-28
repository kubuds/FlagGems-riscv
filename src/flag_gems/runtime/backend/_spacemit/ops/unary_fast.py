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

"""Direct-kernel unary fast paths for K3 (campaign 1012night, wave2).

The nested-dispatch wrappers (elemwise_nested.py) parallelize the common
tile-512 ``pointwise_dynamic`` kernels (~2.6-3.2 ms / 4M f32).  A direct
BLOCK=8192 mask-free kernel on the *default* launcher path reaches the
memory-bound floor for the cheap ops and still wins for the others:

probe19 (1012night, f32, ms; gain = current-stack / direct):
  op        @1M (gain)   @2048^2 (gain)  @512x4096 (gain)
  abs       0.443 (1.96) 1.615 (1.64)    0.799 (1.83)
  neg       0.451 (1.96) 1.674 (1.58)    0.808 (1.84)
  relu      0.539 (1.71) 2.020 (1.34)    0.995 (1.56)
  square    0.456 (1.92) 1.639 (1.65)    0.800 (1.81)
  trunc     0.549 (1.64) 2.143 (1.35)    1.006 (1.53)
  sign      0.675 (2.29) 2.558 (3.48)    1.236 (3.03)
  elu(nst)  1.094 (4.12) 4.316 (4.01)    2.117 (4.20)
All rows bitwise-identical to the current stack (diff=0).  sqrt/exp/
reciprocal measured *slower* as raw kernels (libdevice-bound: keep nested
pointwise); ceil/floor marginal, not wired.

elu uses the *nested* launcher path inside its fast path (its exp is
compute-bound; nested 4.0x vs default 2.4x); the others stay on the default
path (nested is slower for memory-bound kernels).

Kill switches: FLAGGEMS_SPACEMIT_UNARY_FAST=0 (this module only) or
FLAGGEMS_SPACEMIT_NESTED=0 (global campaign "pure official" mode).  Fallback
(cache-ineligible shapes / small n / other dtypes) = the elemwise_nested
wrapper, i.e. exactly the previous shipped behaviour.
"""

import os

import torch
import triton
import triton.language as tl

from flag_gems.runtime.backend._spacemit.ops import elemwise_nested as _en
from flag_gems.runtime.backend._spacemit.ops._dispatch import nested_dispatch
from flag_gems.runtime.backend._spacemit.ops.fastmath import exp_fast1
from flag_gems.ops.exp import exp_out as _c_exp_out
from flag_gems.ops.sign import sign as _common_sign, sign_out as _common_sign_out
from flag_gems.utils import tl_extra_shim

_BLOCK = 8192
_MIN_N = 1 << 16

_FLT2 = (torch.float32, torch.float16)
_FLT2I = (torch.float32, torch.float16, torch.int32)


def _fast_enabled() -> bool:
    return (
        os.environ.get("FLAGGEMS_SPACEMIT_UNARY_FAST", "1") != "0"
        and os.environ.get("FLAGGEMS_SPACEMIT_NESTED", "1") != "0"
    )


def _ok(x, out=None, dtypes=_FLT2) -> bool:
    if not isinstance(x, torch.Tensor):
        return False
    if x.dtype not in dtypes or x.is_complex():
        return False
    if not x.is_contiguous():
        return False
    if out is not None and (
        not isinstance(out, torch.Tensor)
        or not out.is_contiguous()
        or out.dtype != x.dtype
        or out.numel() != x.numel()
    ):
        return False
    return x.numel() >= _MIN_N


# --- kernels (nomask + masked tail) -----------------------------------------


@triton.jit
def _abs_kernel(x_ptr, o_ptr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(o_ptr + offs, tl.abs(tl.load(x_ptr + offs)))


@triton.jit
def _abs_kernel_m(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(o_ptr + offs, tl.abs(tl.load(x_ptr + offs, mask=m)), mask=m)


@triton.jit
def _neg_kernel(x_ptr, o_ptr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(o_ptr + offs, -tl.load(x_ptr + offs))


@triton.jit
def _neg_kernel_m(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(o_ptr + offs, -tl.load(x_ptr + offs, mask=m), mask=m)


@triton.jit
def _relu_kernel(x_ptr, o_ptr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    tl.store(o_ptr + offs, tl.where(x > 0, x, 0))


@triton.jit
def _relu_kernel_m(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    tl.store(o_ptr + offs, tl.where(x > 0, x, 0), mask=m)


@triton.jit
def _square_kernel(x_ptr, o_ptr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    tl.store(o_ptr + offs, x * x)


@triton.jit
def _square_kernel_m(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    tl.store(o_ptr + offs, x * x, mask=m)


@triton.jit
def _trunc_kernel(x_ptr, o_ptr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    y = tl_extra_shim.trunc(x.to(tl.float32)).to(x.dtype)
    tl.store(o_ptr + offs, y)


@triton.jit
def _trunc_kernel_m(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = tl_extra_shim.trunc(x.to(tl.float32)).to(x.dtype)
    tl.store(o_ptr + offs, y, mask=m)


@triton.jit
def _sign_kernel(x_ptr, o_ptr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    pos = (x > 0).to(x.dtype)
    neg = (x < 0).to(x.dtype)
    tl.store(o_ptr + offs, pos - neg)


@triton.jit
def _sign_kernel_m(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    pos = (x > 0).to(x.dtype)
    neg = (x < 0).to(x.dtype)
    tl.store(o_ptr + offs, pos - neg, mask=m)


@triton.jit
def _expm1_fast(z):
    """exp(z) - 1 through exp_fast1, with the series at |z| < 1e-3.

    exp_fast1(z) - 1 loses relative accuracy near 0 (the 1 + f*q(f) form
    cancels at 1e-8: torch elu(-1e-8) = -1e-8 but the plain form returns 0).
    z + z^2/2 + z^3/6 is within 4e-14 there.
    """
    v = exp_fast1(z, 4) - 1.0
    return tl.where(tl.abs(z) < 1.0e-3, z + z * z * (0.5 + z * (1.0 / 6.0)), v)


@triton.jit
def _elu_apply(x32, alpha, scale, input_scale, POLY: tl.constexpr):
    # POLY=1: exp_fast1 + expm1 series (wave156); POLY=0: the original libm exp
    # path, kept for in-process A/B through FLAGGEMS_SPACEMIT_ELU_FAST.
    if POLY:
        neg = scale * alpha * _expm1_fast(x32 * input_scale)
    else:
        neg = scale * alpha * (tl.exp(x32 * input_scale) - 1.0)
    # x32 < 0 (not x > 0) so both signed zeros take the identity branch and
    # -0.0 is preserved like torch
    return tl.where(x32 < 0.0, neg, scale * x32)


@triton.jit
def _elu_kernel(x_ptr, o_ptr, POLY: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    y = _elu_apply(x.to(tl.float32), 1.0, 1.0, 1.0, POLY)
    tl.store(o_ptr + offs, y.to(o_ptr.dtype.element_ty))


@triton.jit
def _elu_kernel_m(x_ptr, o_ptr, n, POLY: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = _elu_apply(x.to(tl.float32), 1.0, 1.0, 1.0, POLY)
    tl.store(o_ptr + offs, y.to(o_ptr.dtype.element_ty), mask=m)


@triton.jit
def _elu_kernel_a(x_ptr, o_ptr, alpha, scale, input_scale, POLY: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    y = _elu_apply(x.to(tl.float32), alpha, scale, input_scale, POLY)
    tl.store(o_ptr + offs, y.to(o_ptr.dtype.element_ty))


@triton.jit
def _elu_kernel_am(x_ptr, o_ptr, n, alpha, scale, input_scale, POLY: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = _elu_apply(x.to(tl.float32), alpha, scale, input_scale, POLY)
    tl.store(o_ptr + offs, y.to(o_ptr.dtype.element_ty), mask=m)


def _launch(kern, kern_m, x, out, nest=False):
    n = x.numel()
    grid = (triton.cdiv(n, _BLOCK),)
    if n % _BLOCK == 0:
        call = lambda: kern[grid](x, out, BLOCK=_BLOCK)
    else:
        call = lambda: kern_m[grid](x, out, n, BLOCK=_BLOCK)
    if nest:
        with nested_dispatch(n):
            call()
    else:
        call()
    return out


# --- abs / absolute ----------------------------------------------------------


def abs(A):
    if _fast_enabled() and _ok(A, dtypes=_FLT2I):
        return _launch(_abs_kernel, _abs_kernel_m, A, torch.empty_like(A))
    return _en.abs(A)


def abs_(A):
    if _fast_enabled() and _ok(A, dtypes=_FLT2I):
        _launch(_abs_kernel, _abs_kernel_m, A, A)
        return A
    return _en.abs_(A)


def absolute(A):
    if _fast_enabled() and _ok(A, dtypes=_FLT2I):
        return _launch(_abs_kernel, _abs_kernel_m, A, torch.empty_like(A))
    return _en.absolute(A)


def absolute_(A):
    if _fast_enabled() and _ok(A, dtypes=_FLT2I):
        _launch(_abs_kernel, _abs_kernel_m, A, A)
        return A
    return _en.absolute_(A)


# --- neg / negative ----------------------------------------------------------


def neg(A):
    if _fast_enabled() and _ok(A, dtypes=_FLT2I):
        return _launch(_neg_kernel, _neg_kernel_m, A, torch.empty_like(A))
    return _en.neg(A)


def neg_(A):
    if _fast_enabled() and _ok(A, dtypes=_FLT2I):
        _launch(_neg_kernel, _neg_kernel_m, A, A)
        return A
    return _en.neg_(A)


def negative(A):
    if _fast_enabled() and _ok(A, dtypes=_FLT2I):
        return _launch(_neg_kernel, _neg_kernel_m, A, torch.empty_like(A))
    return _en.negative(A)


def negative_(A):
    if _fast_enabled() and _ok(A, dtypes=_FLT2I):
        _launch(_neg_kernel, _neg_kernel_m, A, A)
        return A
    return _en.negative_(A)


# --- relu --------------------------------------------------------------------


def relu(A):
    if _fast_enabled() and _ok(A):
        return _launch(_relu_kernel, _relu_kernel_m, A, torch.empty_like(A))
    return _en.relu(A)


def relu_(A):
    if _fast_enabled() and _ok(A):
        _launch(_relu_kernel, _relu_kernel_m, A, A)
        return A
    return _en.relu_(A)


# --- square ------------------------------------------------------------------


def square(A):
    if _fast_enabled() and _ok(A, dtypes=_FLT2I):
        return _launch(_square_kernel, _square_kernel_m, A, torch.empty_like(A))
    return _en.square(A)


def square_(A):
    if _fast_enabled() and _ok(A, dtypes=_FLT2I):
        _launch(_square_kernel, _square_kernel_m, A, A)
        return A
    return _en.square_(A)


def square_out(A, *, out=None):
    if out is None:
        return square(A)
    if _fast_enabled() and _ok(A, out=out, dtypes=_FLT2I):
        return _launch(_square_kernel, _square_kernel_m, A, out)
    return _en.square_out(A, out=out)


# --- trunc -------------------------------------------------------------------


def trunc(A):
    if _fast_enabled() and _ok(A):
        return _launch(_trunc_kernel, _trunc_kernel_m, A, torch.empty_like(A))
    return _en.trunc(A)


def trunc_(A):
    if _fast_enabled() and _ok(A):
        _launch(_trunc_kernel, _trunc_kernel_m, A, A)
        return A
    return _en.trunc_(A)


# --- sign --------------------------------------------------------------------


def sign(A):
    if _fast_enabled() and _ok(A, dtypes=_FLT2I):
        return _launch(_sign_kernel, _sign_kernel_m, A, torch.empty_like(A))
    return _common_sign(A)


def sign_out(A, *, out):
    if _fast_enabled() and _ok(A, out=out, dtypes=_FLT2I):
        return _launch(_sign_kernel, _sign_kernel_m, A, out)
    return _common_sign_out(A, out=out)


def _elu_poly_enabled() -> bool:
    return os.environ.get("FLAGGEMS_SPACEMIT_ELU_FAST", "1") != "0"


def _launch_elu(x, out, alpha, scale, input_scale):
    n = x.numel()
    poly = _elu_poly_enabled()
    # wave156: the poly kernels want BLOCK 65536 like the wave155 sigmoid/tanh
    # (8192 leaves elu at 16.9 ms vs 13 ms at 16.8M f32); the libm fallback
    # keeps the module's 8192.
    blk = 65536 if poly else _BLOCK
    grid = (triton.cdiv(n, blk),)
    simple = alpha == 1.0 and scale == 1.0 and input_scale == 1.0
    with nested_dispatch(n):
        if simple:
            if n % blk == 0:
                _elu_kernel[(n // blk,)](x, out, POLY=poly, BLOCK=blk)
            else:
                _elu_kernel_m[grid](x, out, n, POLY=poly, BLOCK=blk)
        else:
            if n % blk == 0:
                _elu_kernel_a[(n // blk,)](
                    x, out, alpha, scale, input_scale, POLY=poly, BLOCK=blk
                )
            else:
                _elu_kernel_am[grid](
                    x, out, n, alpha, scale, input_scale, POLY=poly, BLOCK=blk
                )
    return out


# --- elu ---------------------------------------------------------------------


def elu(A, alpha=1.0, scale=1.0, input_scale=1.0):
    simple = alpha == 1.0 and scale == 1.0 and input_scale == 1.0
    if _fast_enabled() and _ok(A) and (simple or _elu_poly_enabled()):
        return _launch_elu(A, torch.empty_like(A), alpha, scale, input_scale)
    return _en.elu(A, alpha=alpha, scale=scale, input_scale=input_scale)


def elu_(A, alpha=1.0, scale=1.0, input_scale=1.0):
    simple = alpha == 1.0 and scale == 1.0 and input_scale == 1.0
    if _fast_enabled() and _ok(A) and (simple or _elu_poly_enabled()):
        return _launch_elu(A, A, alpha, scale, input_scale)
    return _en.elu_(A, alpha=alpha, scale=scale, input_scale=input_scale)


# =============================================================================
# wave155: exp / sqrt direct kernels (f16 primary, f32 where the fit allows).
#
# tl.exp / tl.sqrt lower to scalar libm calls in this backend; on 16.8M f16
# elements exp measured 21.9 ms (3.1 GB/s) and sqrt 19.2 ms, while the memory
# floor for a 2-array f16 kernel is ~4.5 ms.  These kernels convert once,
# evaluate a polynomial in f32 and round once on the store:
#   exp   fastmath.exp_fast1 degree 4: p = 1 + f*q(f), max relative 2.1e-7,
#         exactly 1.0 at x=0.  The through-1 form is what makes it usable for
#         f32 too (the older degree-6 plain fit is 1.5e-5); f32 pays a
#         subnormal-range approximation below exp(-87) (result pinned at
#         2^-126, abs error < 1.2e-38) and an explicit overflow select at 88.72.
#   sqrt  f16: reciprocal-sqrt bit seed + 3 Newton steps, then x*r (within
#         1 f16 ulp; 0.036% of elements differ by exactly 1 ulp, same
#         precedent as the shipped log f16 poly).  f32: tl.sqrt, bit-exact.
# All kernels need the nested dispatch path (non-nested is 3x slower).
# -----------------------------------------------------------------------------

_TC_BLOCK = 65536
_EXP_DEG = 4


def _exp32_enabled() -> bool:
    return os.environ.get("FLAGGEMS_SPACEMIT_EXP32", "1") != "0"


def _ok_exp(A, out=None) -> bool:
    if not isinstance(A, torch.Tensor):
        return False
    if A.dtype not in _FLT2 or A.is_complex():
        return False
    if A.dtype == torch.float32 and not _exp32_enabled():
        return False
    if not A.is_contiguous():
        return False
    if out is not None and (
        not isinstance(out, torch.Tensor)
        or not out.is_contiguous()
        or out.dtype != A.dtype
        or out.numel() != A.numel()
    ):
        return False
    return A.numel() >= _MIN_N


def _ok_sqrt(A, out=None) -> bool:
    if not isinstance(A, torch.Tensor):
        return False
    if A.dtype not in _FLT2 or A.is_complex():
        return False
    if not A.is_contiguous():
        return False
    if out is not None and (
        not isinstance(out, torch.Tensor)
        or not out.is_contiguous()
        or out.dtype != A.dtype
        or out.numel() != A.numel()
    ):
        return False
    return A.numel() >= _MIN_N


@triton.jit
def _exp_kernel(x_ptr, o_ptr, DEG: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    y = exp_fast1(x, DEG)
    y = tl.where(x > 88.72, float("inf"), y)
    y = tl.where(x == float("inf"), float("inf"), y)
    y = tl.where(x == float("-inf"), 0.0, y)
    tl.store(o_ptr + offs, y.to(o_ptr.dtype.element_ty))


@triton.jit
def _exp_kernel_m(x_ptr, o_ptr, n, DEG: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m).to(tl.float32)
    y = exp_fast1(x, DEG)
    y = tl.where(x > 88.72, float("inf"), y)
    y = tl.where(x == float("inf"), float("inf"), y)
    y = tl.where(x == float("-inf"), 0.0, y)
    tl.store(o_ptr + offs, y.to(o_ptr.dtype.element_ty), mask=m)


@triton.jit
def _sqrt_kernel(x_ptr, o_ptr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    if o_ptr.dtype.element_ty == tl.float16:
        xi = x.to(tl.int32, bitcast=True)
        r = (0x5F3759DF - (xi >> 1)).to(tl.float32, bitcast=True)
        h = 0.5 * x
        r = r * (1.5 - h * r * r)
        r = r * (1.5 - h * r * r)
        r = r * (1.5 - h * r * r)
        y = x * r
        # x<=0: -0 keeps its sign, negatives/NaN give NaN; +inf stays +inf
        y = tl.where(x > 0.0, y, tl.where(x == 0.0, x, float("nan")))
        y = tl.where(x == float("inf"), float("inf"), y)
    else:
        y = tl.sqrt(x)
    tl.store(o_ptr + offs, y.to(o_ptr.dtype.element_ty))


@triton.jit
def _sqrt_kernel_m(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m).to(tl.float32)
    if o_ptr.dtype.element_ty == tl.float16:
        xi = x.to(tl.int32, bitcast=True)
        r = (0x5F3759DF - (xi >> 1)).to(tl.float32, bitcast=True)
        h = 0.5 * x
        r = r * (1.5 - h * r * r)
        r = r * (1.5 - h * r * r)
        r = r * (1.5 - h * r * r)
        y = x * r
        y = tl.where(x > 0.0, y, tl.where(x == 0.0, x, float("nan")))
        y = tl.where(x == float("inf"), float("inf"), y)
    else:
        y = tl.sqrt(x)
    tl.store(o_ptr + offs, y.to(o_ptr.dtype.element_ty), mask=m)


def _launch_tc(kern, kern_m, x, out, **kw):
    n = x.numel()
    grid = (triton.cdiv(n, _TC_BLOCK),)
    with nested_dispatch(n):
        if n % _TC_BLOCK == 0:
            kern[grid](x, out, BLOCK=_TC_BLOCK, **kw)
        else:
            kern_m[grid](x, out, n, BLOCK=_TC_BLOCK, **kw)
    return out


def exp(A):
    if _fast_enabled() and _ok_exp(A):
        return _launch_tc(
            _exp_kernel, _exp_kernel_m, A, torch.empty_like(A), DEG=_EXP_DEG
        )
    return _en.exp(A)


def exp_(A):
    if _fast_enabled() and _ok_exp(A):
        _launch_tc(_exp_kernel, _exp_kernel_m, A, A, DEG=_EXP_DEG)
        return A
    return _en.exp_(A)


def exp_out(A, *, out=None):
    if out is None:
        return exp(A)
    if _fast_enabled() and _ok_exp(A, out=out):
        return _launch_tc(
            _exp_kernel, _exp_kernel_m, A, out, DEG=_EXP_DEG
        )
    return _c_exp_out(A, out=out)


def sqrt(A):
    if _fast_enabled() and _ok_sqrt(A):
        return _launch_tc(_sqrt_kernel, _sqrt_kernel_m, A, torch.empty_like(A))
    return _en.sqrt(A)


def sqrt_(A):
    if _fast_enabled() and _ok_sqrt(A):
        _launch_tc(_sqrt_kernel, _sqrt_kernel_m, A, A)
        return A
    return _en.sqrt_(A)
