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

import logging
import os

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, tl_extra_shim
from flag_gems.utils.pointwise_dynamic import pointwise_dynamic

from flag_gems.runtime.backend._spacemit.ops._dispatch import nested_dispatch
from flag_gems.runtime.backend._spacemit.ops.fastmath import (
    erfc_abs,
    erf_fast,
    exp_fast1,
    tanh_fast,
)

logger = logging.getLogger(__name__)


def _poly_enabled() -> bool:
    return os.environ.get("FLAGGEMS_SPACEMIT_GELU_FAST", "1") != "0"


def _bwd_enabled() -> bool:
    return os.environ.get("FLAGGEMS_SPACEMIT_GELU_BWD_FAST", "1") != "0"

erf = tl_extra_shim.erf
exp = tl_extra_shim.exp
pow = tl_extra_shim.pow
tanh = tl_extra_shim.tanh
geluTanh = tl_extra_shim.gelu_tanh
geluNone = tl_extra_shim.gelu_none

# Direct-kernel fast path for floating dtypes (campaign 1011night). Wrapper costs
# an extra ~1.8-6.9 ms per call (none: 1M 7.51 -> 5.70 ms, 2048x2048 29.06 ->
# 22.16 ms; tanh: 1M 5.61 -> 3.69 ms, 2048x2048 21.48 -> 14.68 ms) because its
# generated kernel lowers worse. Same formulas as the wrapper (maxdiff ~2-5e-07
# vs torch, equal to the wrapper's own rounding).
# campaign 1012am: mask-free variants (+4.5% none / +6.0% tanh f32; +2.8% f16,
# bit-identical) + nested dispatch (2.7x).
_BLOCK = 8192


@libentry()
@triton.jit
def gelu_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m, other=0.0)
    x32 = x.to(tl.float32)
    y = 0.5 * x32 * (1.0 + erf(x32 * 0.7071067811))
    tl.store(y_ptr + offs, y.to(y_ptr.type.element_ty), mask=m)


@libentry()
@triton.jit
def gelu_kernel_nomask(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    x32 = x.to(tl.float32)
    y = 0.5 * x32 * (1.0 + erf(x32 * 0.7071067811))
    tl.store(y_ptr + offs, y.to(y_ptr.type.element_ty))


@libentry()
@triton.jit
def gelu_tanh_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m, other=0.0)
    x32 = x.to(tl.float32)
    y = 0.5 * x32 * (1.0 + tanh(0.79788456 * x32 * (1.0 + 0.044715 * x32 * x32)))
    tl.store(y_ptr + offs, y.to(y_ptr.type.element_ty), mask=m)


@libentry()
@triton.jit
def gelu_tanh_kernel_nomask(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    x32 = x.to(tl.float32)
    y = 0.5 * x32 * (1.0 + tanh(0.79788456 * x32 * (1.0 + 0.044715 * x32 * x32)))
    tl.store(y_ptr + offs, y.to(y_ptr.type.element_ty))


# wave156: polynomial kernels.  Both gelu modes lowered the transcendental to a
# scalar libm call: 16.8M f16 measured 37.2 ms (none, erf) and 28.6 ms (tanh),
# f32 31.6 / 23.9.  These reuse fastmath.erfc_abs (A&S 7.1.26, ~2e-7 relative;
# using erfc directly keeps negative x accurate instead of 1 + erf cancelling
# to 2.7e-3 at x = -3) and fastmath.tanh_fast, both on an f32 carrier.
# BLOCK 65536 matches the wave155 sigmoid/tanh kernels; the nested launcher is
# already applied by _launch_direct.  Kill switch: FLAGGEMS_SPACEMIT_GELU_FAST=0
# falls back to the libm kernels above (the previous shipped behaviour).
_BLOCK_POLY = 65536


@libentry()
@triton.jit
def gelu_kernel_poly(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    # 1 + erf(a) = 2 - erfc(a) for a >= 0, and = erfc(|a|) for a < 0
    a = x * 0.7071067811865476
    q = erfc_abs(a)
    y = tl.where(a < 0.0, 0.5 * x * q, 0.5 * x * (2.0 - q))
    tl.store(y_ptr + offs, y.to(y_ptr.type.element_ty), mask=m)


@libentry()
@triton.jit
def gelu_kernel_poly_nomask(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    a = x * 0.7071067811865476
    q = erfc_abs(a)
    y = tl.where(a < 0.0, 0.5 * x * q, 0.5 * x * (2.0 - q))
    tl.store(y_ptr + offs, y.to(y_ptr.type.element_ty))


@libentry()
@triton.jit
def gelu_tanh_kernel_poly(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    u = 0.79788456 * x * (1.0 + 0.044715 * x * x)
    y = 0.5 * x * (1.0 + tanh_fast(u))
    tl.store(y_ptr + offs, y.to(y_ptr.type.element_ty), mask=m)


@libentry()
@triton.jit
def gelu_tanh_kernel_poly_nomask(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    u = 0.79788456 * x * (1.0 + 0.044715 * x * x)
    y = 0.5 * x * (1.0 + tanh_fast(u))
    tl.store(y_ptr + offs, y.to(y_ptr.type.element_ty))


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")])
@triton.jit
def gelu_none(x):
    # scale: tl.constexpr = 0.7071067811  # 1 / math.sqrt(2)
    # output = 0.5 * x * (1 + erf(x * scale))
    output = geluNone(x.to(tl.float32))
    return output


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")])
@triton.jit
def gelu_tanh(x):
    output = (
        # 0.5 * x * (1 + tanh(x * 0.79788456 * (1 + 0.044715 * pow(x.to(tl.float32), 2))))
        geluTanh(x.to(tl.float32))
    )
    return output


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def gelu_backward_none(x, dy):
    scale1: tl.constexpr = 0.7071067811  # 1 / math.sqrt(2)
    scale2: tl.constexpr = 0.3989422803  # 1 / math.sqrt(2 * math.pi)
    x_fp32 = x.to(tl.float32)
    dydx = (
        scale2 * x_fp32 * exp(-pow(scale1 * x_fp32, 2))
        + 0.5 * erf(scale1 * x_fp32)
        + 0.5
    )
    dx = dydx * dy
    return dx


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def gelu_backward_tanh(x, dy):
    x_fp32 = x.to(tl.float32)
    # 0.79788456 = math.sqrt(2 / math.pi)
    tanh_out = tanh(0.79788456 * x_fp32 * (1 + 0.044715 * pow(x_fp32, 2)))
    dydx = 0.5 * x_fp32 * (
        (1 - pow(tanh_out, 2)) * (0.79788456 + 0.1070322243 * pow(x_fp32, 2))
    ) + 0.5 * (1 + tanh_out)
    dx = dydx * dy
    return dx


def _direct_ok(t):
    return (
        t.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and t.is_contiguous()
    )


# wave156b: backward direct kernels.  The generic path above lowers erf/exp/tanh
# to scalar libm calls: 16.8M f32 gelu_backward 56.2 ms (f16 65.8), tanh mode
# 30.9 (33.9).  Same formulas on the f32 carrier with erf_fast / exp_fast1 /
# tanh_fast, BLOCK 65536 and the nested launcher.  Kill switch:
# FLAGGEMS_SPACEMIT_GELU_BWD_FAST=0 keeps the generic backward.
_BLOCK_BWD = 65536


@libentry()
@triton.jit
def gelu_bwd_none_kernel(x_ptr, dy_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + offs, mask=m, other=0.0).to(tl.float32)
    a = 0.7071067811865476 * x
    dydx = 0.3989422804014327 * x * exp_fast1(-(a * a), 4) + 0.5 * erf_fast(a) + 0.5
    tl.store(o_ptr + offs, (dydx * dy).to(o_ptr.type.element_ty), mask=m)


@libentry()
@triton.jit
def gelu_bwd_none_kernel_nomask(x_ptr, dy_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    dy = tl.load(dy_ptr + offs).to(tl.float32)
    a = 0.7071067811865476 * x
    dydx = 0.3989422804014327 * x * exp_fast1(-(a * a), 4) + 0.5 * erf_fast(a) + 0.5
    tl.store(o_ptr + offs, (dydx * dy).to(o_ptr.type.element_ty))


@libentry()
@triton.jit
def gelu_bwd_tanh_kernel(x_ptr, dy_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + offs, mask=m, other=0.0).to(tl.float32)
    t = tanh_fast(0.79788456 * x * (1.0 + 0.044715 * x * x))
    dydx = 0.5 * x * ((1.0 - t * t) * (0.79788456 + 0.1070322243 * x * x)) + 0.5 * (
        1.0 + t
    )
    tl.store(o_ptr + offs, (dydx * dy).to(o_ptr.type.element_ty), mask=m)


@libentry()
@triton.jit
def gelu_bwd_tanh_kernel_nomask(x_ptr, dy_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    dy = tl.load(dy_ptr + offs).to(tl.float32)
    t = tanh_fast(0.79788456 * x * (1.0 + 0.044715 * x * x))
    dydx = 0.5 * x * ((1.0 - t * t) * (0.79788456 + 0.1070322243 * x * x)) + 0.5 * (
        1.0 + t
    )
    tl.store(o_ptr + offs, (dydx * dy).to(o_ptr.type.element_ty))


def _launch_bwd(x, dy, approximate):
    n = x.numel()
    out = torch.empty_like(x)
    if n == 0:
        return out
    if approximate == "tanh":
        kern = gelu_bwd_tanh_kernel
        kern_nm = gelu_bwd_tanh_kernel_nomask
    else:
        kern = gelu_bwd_none_kernel
        kern_nm = gelu_bwd_none_kernel_nomask
    with torch_device_fn.device(x.device):
        with nested_dispatch(n):
            if n % _BLOCK_BWD == 0:
                kern_nm[(n // _BLOCK_BWD,)](x, dy, out, n, BLOCK=_BLOCK_BWD)
            else:
                kern[(triton.cdiv(n, _BLOCK_BWD),)](x, dy, out, n, BLOCK=_BLOCK_BWD)
    return out


def _launch_direct(x, out, approximate):
    n = x.numel()
    if n == 0:
        return out
    poly = _poly_enabled()
    block = _BLOCK_POLY if poly else _BLOCK
    if approximate == "tanh":
        kern = gelu_tanh_kernel_poly if poly else gelu_tanh_kernel
        kern_nm = gelu_tanh_kernel_poly_nomask if poly else gelu_tanh_kernel_nomask
    else:
        kern = gelu_kernel_poly if poly else gelu_kernel
        kern_nm = gelu_kernel_poly_nomask if poly else gelu_kernel_nomask
    with torch_device_fn.device(x.device):
        with nested_dispatch(n):
            if n % block == 0:
                kern_nm[(n // block,)](x, out, n, BLOCK=block)
            else:
                kern[(triton.cdiv(n, block),)](x, out, n, BLOCK=block)
    return out


def gelu(A, *, approximate="none"):
    logger.debug("GEMS_SPACEMIT GELU")
    if _direct_ok(A):
        out = torch.empty_like(A)
        return _launch_direct(A, out, approximate)
    if approximate == "tanh":
        out = gelu_tanh(A)
    else:
        out = gelu_none(A)
    return out


def gelu_backward(grad_output, self, *, approximate="none"):
    logger.debug("GEMS_SPACEMIT GELU_BACKWARD")
    if (
        _bwd_enabled()
        and isinstance(self, torch.Tensor)
        and isinstance(grad_output, torch.Tensor)
        and self.dtype == grad_output.dtype
        and self.shape == grad_output.shape
        and _direct_ok(self)
        and _direct_ok(grad_output)
    ):
        return _launch_bwd(self, grad_output, approximate)
    with nested_dispatch(grad_output.numel()):
        if approximate == "tanh":
            in_grad = gelu_backward_tanh(self, grad_output)
        else:
            in_grad = gelu_backward_none(self, grad_output)
    return in_grad


def gelu_(A, *, approximate="none"):
    logger.debug("GEMS_SPACEMIT GELU_")
    if _direct_ok(A):
        return _launch_direct(A, A, approximate)
    if approximate == "tanh":
        out = gelu_tanh(A, out0=A)
    else:
        out = gelu_none(A, out0=A)
    return out
