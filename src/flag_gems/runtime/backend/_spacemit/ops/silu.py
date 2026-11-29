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
from flag_gems.runtime.backend._spacemit.ops.fastmath import exp_fast1

logger = logging.getLogger(__name__)


def _poly_enabled() -> bool:
    return os.environ.get("FLAGGEMS_SPACEMIT_SILU_FAST", "1") != "0"


def _bwd_enabled() -> bool:
    return os.environ.get("FLAGGEMS_SPACEMIT_SILU_BWD_FAST", "1") != "0"

div_rn = tl_extra_shim.div_rn
_silu = tl_extra_shim.silu
exp = tl_extra_shim.exp

# Direct-kernel fast path for floating dtypes (campaign 1011night): wrapper costs
# an extra ~1.9-6.6 ms per call (1M: 5.16 -> 3.31 ms; 2048x2048: 19.62 -> 13.04 ms).
# Same numerics as the wrapper (maxdiff 4.77e-07 vs torch, same as wrapper's).
# campaign 1012am: mask-free variant (+7.9% f32, +2.5% f16 interleaved A/B,
# bit-identical) + nested dispatch (2.2x).
_BLOCK = 8192


@libentry()
@triton.jit
def silu_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m, other=0.0)
    x32 = x.to(tl.float32)
    y = x32 / (1.0 + exp(-x32))
    tl.store(y_ptr + offs, y.to(y_ptr.type.element_ty), mask=m)


@libentry()
@triton.jit
def silu_kernel_nomask(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    x32 = x.to(tl.float32)
    y = x32 / (1.0 + exp(-x32))
    tl.store(y_ptr + offs, y.to(y_ptr.type.element_ty))


# wave156: silu = x * sigmoid(x) through exp_fast1 deg4 + a 3-Newton
# reciprocal.  The libm exp path costs 22.4 ms (f16) / 21.6 ms (f32) at 16.8M
# elements; this matches the wave155 sigmoid poly kernel and should land near
# 10 / 13 ms.  x == +-inf keeps torch's nan (x * 0), x == 0 gives exact 0.
_BLOCK_POLY = 65536


@libentry()
@triton.jit
def silu_kernel_poly(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    e = exp_fast1(-x, 4)
    d = 1.0 + e
    # clamp above as well: d >= 2^127 makes the bit-seed negative -> NaN
    dc = tl.where(d < 1.0e-38, 1.0e-38, d)
    dc = tl.where(dc > 1.0e38, 1.0e38, dc)
    r = (0x7EF311C3 - dc.to(tl.int32, bitcast=True)).to(tl.float32, bitcast=True)
    # residual Newton (see fastmath.tanh_fast): textbook r*(2-d*r) stalls one
    # ulp below 1.0 at d == 1, which would make silu(30) = 29.999998
    r = r - r * (dc * r - 1.0)
    r = r - r * (dc * r - 1.0)
    r = r - r * (dc * r - 1.0)
    y = x * r
    # torch silu underflows to -0.0 once exp(-x) overflows (x <= -88.8) and is
    # nan at -inf (inf * 0); x * 0.0 keeps the IEEE -0 sign that the d-clamp
    # (r ~ 1e-38) would otherwise lose
    y = tl.where(x <= -88.8, x * 0.0, y)
    y = tl.where(x == float("-inf"), float("nan"), y)
    tl.store(y_ptr + offs, y.to(y_ptr.type.element_ty), mask=m)


@libentry()
@triton.jit
def silu_kernel_poly_nomask(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    e = exp_fast1(-x, 4)
    d = 1.0 + e
    dc = tl.where(d < 1.0e-38, 1.0e-38, d)
    dc = tl.where(dc > 1.0e38, 1.0e38, dc)
    r = (0x7EF311C3 - dc.to(tl.int32, bitcast=True)).to(tl.float32, bitcast=True)
    r = r - r * (dc * r - 1.0)
    r = r - r * (dc * r - 1.0)
    r = r - r * (dc * r - 1.0)
    y = x * r
    y = tl.where(x <= -88.8, x * 0.0, y)
    y = tl.where(x == float("-inf"), float("nan"), y)
    tl.store(y_ptr + offs, y.to(y_ptr.type.element_ty))


# wave156b: backward direct kernel.  The generic silu_backward_pw costs 26.4 ms
# (f32) / 38.5 ms (f16) at 16.8M elements (div_rn + libm exp).  sigma through
# exp_fast1 + residual Newton reciprocal (1.8e-7), same formula otherwise.
_BLOCK_BWD = 65536


@libentry()
@triton.jit
def silu_bwd_kernel(x_ptr, dy_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + offs, mask=m, other=0.0).to(tl.float32)
    d = 1.0 + exp_fast1(-x, 4)
    dc = tl.where(d < 1.0e-38, 1.0e-38, d)
    dc = tl.where(dc > 1.0e38, 1.0e38, dc)
    s = (0x7EF311C3 - dc.to(tl.int32, bitcast=True)).to(tl.float32, bitcast=True)
    s = s - s * (dc * s - 1.0)
    s = s - s * (dc * s - 1.0)
    s = s - s * (dc * s - 1.0)
    dx = dy * s * (1.0 + x * (1.0 - s))
    tl.store(o_ptr + offs, dx.to(o_ptr.type.element_ty), mask=m)


@libentry()
@triton.jit
def silu_bwd_kernel_nomask(x_ptr, dy_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    dy = tl.load(dy_ptr + offs).to(tl.float32)
    d = 1.0 + exp_fast1(-x, 4)
    dc = tl.where(d < 1.0e-38, 1.0e-38, d)
    dc = tl.where(dc > 1.0e38, 1.0e38, dc)
    s = (0x7EF311C3 - dc.to(tl.int32, bitcast=True)).to(tl.float32, bitcast=True)
    s = s - s * (dc * s - 1.0)
    s = s - s * (dc * s - 1.0)
    s = s - s * (dc * s - 1.0)
    dx = dy * s * (1.0 + x * (1.0 - s))
    tl.store(o_ptr + offs, dx.to(o_ptr.type.element_ty))


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")])
@triton.jit
def silu_forward(x):
    x_fp32 = x.to(tl.float32)
    # y = tl.fdiv(x_fp32, (1.0 + tl.exp(-x_fp32)))
    y = _silu(x_fp32)
    return y


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")])
@triton.jit
def silu_backward_pw(x, dy):
    dy_fp32 = dy.to(tl.float32)
    x_fp32 = x.to(tl.float32)
    sigma = div_rn(1.0, 1.0 + tl.exp(-x_fp32))
    dx = dy_fp32 * sigma * (1.0 + x_fp32 * (1.0 - sigma))
    return dx


def silu_backward(grad_output, self):
    # aten::silu_backward(grad_output, self); nested dispatch lock-in for the
    # generic wrapper kernels (measured 6.6 -> 1.9 ms at 1M, +72%).
    logger.debug("GEMS_SPACEMIT SILU_BACKWARD")
    if (
        _bwd_enabled()
        and _direct_ok(grad_output)
        and _direct_ok(self)
        and grad_output.shape == self.shape
        and grad_output.dtype == self.dtype
    ):
        n = self.numel()
        out = torch.empty_like(self)
        if n:
            with torch_device_fn.device(self.device):
                with nested_dispatch(n):
                    if n % _BLOCK_BWD == 0:
                        silu_bwd_kernel_nomask[(n // _BLOCK_BWD,)](
                            self, grad_output, out, n, BLOCK=_BLOCK_BWD
                        )
                    else:
                        silu_bwd_kernel[(triton.cdiv(n, _BLOCK_BWD),)](
                            self, grad_output, out, n, BLOCK=_BLOCK_BWD
                        )
        return out
    if _direct_ok(grad_output) and _direct_ok(self):
        with nested_dispatch(grad_output.numel()):
            return silu_backward_pw(self, grad_output)
    return silu_backward_pw(self, grad_output)


def _direct_ok(t):
    return (
        t.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and t.is_contiguous()
    )


def _launch_direct(x, out):
    n = x.numel()
    if n == 0:
        return out
    poly = _poly_enabled()
    block = _BLOCK_POLY if poly else _BLOCK
    kern = silu_kernel_poly if poly else silu_kernel
    kern_nm = silu_kernel_poly_nomask if poly else silu_kernel_nomask
    with torch_device_fn.device(x.device):
        with nested_dispatch(n):
            if n % block == 0:
                kern_nm[(n // block,)](x, out, n, BLOCK=block)
            else:
                kern[(triton.cdiv(n, block),)](x, out, n, BLOCK=block)
    return out


class Silu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A):
        logger.debug("GEMS_SPACEMIT SILU_FORWARD")
        out = silu_forward(A)
        ctx.save_for_backward(A)
        return out

    @staticmethod
    def backward(ctx, out_grad):
        logger.debug("GEMS_SPACEMIT SILU_BACKWARD")
        (inp,) = ctx.saved_tensors
        in_grad = silu_backward(out_grad, inp)
        return in_grad


def silu(A):
    if _direct_ok(A) and not A.requires_grad:
        out = torch.empty_like(A)
        return _launch_direct(A, out)
    return Silu.apply(A)


class InplaceSilu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A):
        logger.debug("GEMS_SPACEMIT SILU_FORWARD")
        ctx.save_for_backward(A.clone())
        ctx.mark_dirty(A)
        out = silu_forward(A, out0=A)
        return out

    @staticmethod
    def backward(ctx, out_grad):
        logger.debug("GEMS_SPACEMIT SILU_BACKWARD")
        (inp,) = ctx.saved_tensors
        in_grad = silu_backward(out_grad, inp)
        return in_grad


def silu_(A):
    if _direct_ok(A) and not A.requires_grad:
        return _launch_direct(A, A)
    InplaceSilu.apply(A)
    return A
