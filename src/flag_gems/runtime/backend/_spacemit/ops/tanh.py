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
_tanh = tl_extra_shim.tanh


def _fast16_enabled() -> bool:
    return os.environ.get("FLAGGEMS_SPACEMIT_TRANSCEND16", "1") != "0"


def _fast32_enabled() -> bool:
    return os.environ.get("FLAGGEMS_SPACEMIT_TRANSCEND32", "1") != "0"

# Direct-kernel fast path for floating dtypes (campaign 1011am). The generic
# pointwise wrapper costs ~1.9 ms extra per call on K3 (1M: 5.39 -> 3.48 ms;
# 2048x2048: 20.95 -> 13.93 ms); same lowering-quality issue as sigmoid/silu.
# Numerically equivalent (maxdiff 5.96e-08 vs torch on fp32 randn).
# campaign 1011pm: mask-free variants used when n divides BLOCK exactly.
# Mask handling is expensive on this backend's reductions/arithmetic kernels:
# tanh_backward at 2048^2 measured 3.85 ms masked vs 2.47 ms mask-free (1.5x;
# now faster than native torch's 3.72 ms).
_BLOCK = 8192


@libentry()
@triton.jit
def tanh_kernel_direct(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m, other=0.0)
    y = _tanh(x.to(tl.float32))
    tl.store(y_ptr + offs, y.to(y_ptr.type.element_ty), mask=m)


@libentry()
@triton.jit
def tanh_kernel_direct_nomask(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    y = _tanh(x.to(tl.float32))
    tl.store(y_ptr + offs, y.to(y_ptr.type.element_ty))


# wave155: tanh(x) = 1 - 2/(exp(2x)+1) with exp_fast1 (deg4, exact 1.0 at 0)
# and a 3-Newton reciprocal (1.8e-7; 2 Newton's 6.7e-6 leaves tanh(0) at
# 6.5e-6 and misses the f32 rtol).  The libm tanh path cost f16 23.9 ms and
# f32 22.4 ms at 16.8M elements; this measures ~10 / ~12 ms.  Near 0 the 1-2r
# subtraction amplifies the exp relative error by 1/tanh: 2.1e-7/|tanh| for
# f32, still under atol 1e-4; for f16 the bound is 0.6 ulp.  exp(2*0) is
# exactly 1.0, so tanh(0) is exactly 0.  The upper d clamp keeps the bit-seed
# positive (d >= 2^127 would bitcast negative -> NaN) and sets tanh(+inf)=1.
_BLOCK16 = 65536


@libentry()
@triton.jit
def tanh_kernel_poly(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    e = exp_fast1(2.0 * x, 4)
    d = 1.0 + e
    # clamp above as well: d >= 2^127 makes the bit-seed negative -> NaN
    dc = tl.where(d < 1.0e-38, 1.0e-38, d)
    dc = tl.where(dc > 1.0e38, 1.0e38, dc)
    r = (0x7EF311C3 - dc.to(tl.int32, bitcast=True)).to(tl.float32, bitcast=True)
    r = r * (2.0 - dc * r)
    r = r * (2.0 - dc * r)
    r = r * (2.0 - dc * r)
    y = 1.0 - 2.0 * r
    y = tl.where(x == float("inf"), 1.0, y)
    # |x| < 1e-3: tanh(x) = x to 3e-10, removes the 1-2r cancellation noise
    # (the Newton reciprocal lands r one f32 ulp below 0.5 -> y = 6e-8 at x=0)
    y = tl.where(tl.abs(x) < 1.0e-3, x, y)
    tl.store(y_ptr + offs, y.to(y_ptr.type.element_ty), mask=m)


@libentry()
@triton.jit
def tanh_kernel_poly_nomask(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    e = exp_fast1(2.0 * x, 4)
    d = 1.0 + e
    # clamp above as well: d >= 2^127 makes the bit-seed negative -> NaN
    dc = tl.where(d < 1.0e-38, 1.0e-38, d)
    dc = tl.where(dc > 1.0e38, 1.0e38, dc)
    r = (0x7EF311C3 - dc.to(tl.int32, bitcast=True)).to(tl.float32, bitcast=True)
    r = r * (2.0 - dc * r)
    r = r * (2.0 - dc * r)
    r = r * (2.0 - dc * r)
    y = 1.0 - 2.0 * r
    y = tl.where(x == float("inf"), 1.0, y)
    # |x| < 1e-3: tanh(x) = x to 3e-10, removes the 1-2r cancellation noise
    # (the Newton reciprocal lands r one f32 ulp below 0.5 -> y = 6e-8 at x=0)
    y = tl.where(tl.abs(x) < 1.0e-3, x, y)
    tl.store(y_ptr + offs, y.to(y_ptr.type.element_ty))


@libentry()
@triton.jit
def tanh_backward_kernel_direct(y_ptr, dy_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    y = tl.load(y_ptr + offs, mask=m, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + offs, mask=m, other=0.0).to(tl.float32)
    o = dy * (1.0 - y * y)
    tl.store(out_ptr + offs, o.to(out_ptr.type.element_ty), mask=m)


@libentry()
@triton.jit
def tanh_backward_kernel_direct_nomask(y_ptr, dy_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    y = tl.load(y_ptr + offs).to(tl.float32)
    dy = tl.load(dy_ptr + offs).to(tl.float32)
    o = dy * (1.0 - y * y)
    tl.store(out_ptr + offs, o.to(out_ptr.type.element_ty))


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def tanh_forward(x):
    return _tanh(x.to(tl.float32))


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def tanh_backward_generic(y, dy):
    y32 = y.to(tl.float32)
    return dy.to(tl.float32) * (1.0 - y32 * y32)


def _direct_ok(t):
    return (
        t.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and t.is_contiguous()
    )


def _launch_direct(x, out):
    n = x.numel()
    if n == 0:
        return out
    if (x.dtype == torch.float16 and _fast16_enabled()) or (
        x.dtype == torch.float32 and _fast32_enabled()
    ):
        k_nm, k_m, blk = tanh_kernel_poly_nomask, tanh_kernel_poly, _BLOCK16
    else:
        k_nm, k_m, blk = tanh_kernel_direct_nomask, tanh_kernel_direct, _BLOCK
    with torch_device_fn.device(x.device):
        with nested_dispatch(n):
            if n % blk == 0:
                k_nm[(n // blk,)](x, out, n, BLOCK=blk)
            else:
                k_m[(triton.cdiv(n, blk),)](x, out, n, BLOCK=blk)
    return out


def tanh(self):
    logger.debug("GEMS_SPACEMIT TANH")
    if _direct_ok(self):
        out = torch.empty_like(self)
        return _launch_direct(self, out)
    return tanh_forward(self)


def tanh_backward(grad_output, output):
    logger.debug("GEMS_SPACEMIT TANH_BACKWARD")
    if (
        _direct_ok(grad_output)
        and _direct_ok(output)
        and grad_output.shape == output.shape
        and grad_output.numel() > 0
    ):
        out = torch.empty_like(grad_output)
        n = grad_output.numel()
        with torch_device_fn.device(grad_output.device):
            with nested_dispatch(n):
                if n % _BLOCK == 0:
                    tanh_backward_kernel_direct_nomask[(n // _BLOCK,)](
                        output, grad_output, out, n, BLOCK=_BLOCK
                    )
                else:
                    tanh_backward_kernel_direct[(triton.cdiv(n, _BLOCK),)](
                        output, grad_output, out, n, BLOCK=_BLOCK
                    )
        return out
    return tanh_backward_generic(output, grad_output)


def tanh_(A):
    logger.debug("GEMS_SPACEMIT TANH_")
    if _direct_ok(A):
        return _launch_direct(A, A)
    return tanh_forward(A, out0=A)
