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
exp = tl_extra_shim.exp


def _fast16_enabled() -> bool:
    return os.environ.get("FLAGGEMS_SPACEMIT_TRANSCEND16", "1") != "0"


def _fast32_enabled() -> bool:
    return os.environ.get("FLAGGEMS_SPACEMIT_TRANSCEND32", "1") != "0"

# Direct-kernel fast path for floating dtypes (campaign 1011night). The generic
# pointwise wrapper costs an extra 1.9-6.6 ms per call on K3 (1M: 5.15 -> 3.26 ms;
# 2048x2048: 19.62 -> 13.06 ms) because its generated kernel lowers worse.
# Numerically equivalent to the wrapper (same formula; maxdiff 1.19e-07 vs torch).
# campaign 1012am: mask-free variant for n % BLOCK == 0 (+7.8% f32, +3.6% f16
# interleaved A/B, bit-identical) + nested dispatch (2.3x).
_BLOCK = 8192


@libentry()
@triton.jit
def sigmoid_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m, other=0.0)
    y = 1.0 / (1.0 + exp(-x.to(tl.float32)))
    tl.store(y_ptr + offs, y.to(y_ptr.type.element_ty), mask=m)


@libentry()
@triton.jit
def sigmoid_kernel_nomask(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    y = 1.0 / (1.0 + exp(-x.to(tl.float32)))
    tl.store(y_ptr + offs, y.to(y_ptr.type.element_ty))


# wave155: poly-exp kernel for f16 and f32.
#
# exp_fast1 deg4 (2.1e-7 relative, exact 1.0 at 0) + 3-Newton reciprocal
# (1.8e-7; 2 Newton's 6.7e-6 is within f16 tolerance but leaves sigmoid near
# 0/1 off by ~6e-5 and misses the f32 1.3e-6 rtol).  The libm exp path cost
# 20.0 ms (f16) / 20.7 ms (f32) at 16.8M elements; this measures ~9 / ~12 ms.
# BLOCK 65536 and nested dispatch both matter (non-nested is 3x slower).  The
# exp_fast1 exponent clamp keeps d finite, and the upper d clamp keeps the
# reciprocal bit-seed positive (d >= 2^127 would bitcast negative -> NaN);
# exp(0) is exactly 1.0, so sigmoid(0) is exactly 0.5 and sigmoid(-inf)=0.
_BLOCK16 = 65536


@libentry()
@triton.jit
def sigmoid_kernel_poly(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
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
    r = r * (2.0 - dc * r)
    r = r * (2.0 - dc * r)
    r = r * (2.0 - dc * r)
    tl.store(y_ptr + offs, tl.where(x == float("-inf"), 0.0, r).to(y_ptr.type.element_ty), mask=m)


@libentry()
@triton.jit
def sigmoid_kernel_poly_nomask(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    e = exp_fast1(-x, 4)
    d = 1.0 + e
    # clamp above as well: d >= 2^127 makes the bit-seed negative -> NaN
    dc = tl.where(d < 1.0e-38, 1.0e-38, d)
    dc = tl.where(dc > 1.0e38, 1.0e38, dc)
    r = (0x7EF311C3 - dc.to(tl.int32, bitcast=True)).to(tl.float32, bitcast=True)
    r = r * (2.0 - dc * r)
    r = r * (2.0 - dc * r)
    r = r * (2.0 - dc * r)
    tl.store(y_ptr + offs, tl.where(x == float("-inf"), 0.0, r).to(y_ptr.type.element_ty))


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def sigmoid_forward(x):
    # log2e: tl.constexpr = math.log2(math.e)
    # triton 3.0.0 disallow calling non-jitted function inside jitted function, even if it is in
    # the rhs of an assignment to a constexpr, so we use numeric literal instead to work around this.
    return 1 / (1 + exp(-x.to(tl.float32)))


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def sigmoid_backward_kernel(dy, y):
    y_f32 = y.to(tl.float32)
    dy_f32 = dy.to(tl.float32)
    return dy_f32 * (1.0 - y_f32) * y_f32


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
        k_nm, k_m, blk = sigmoid_kernel_poly_nomask, sigmoid_kernel_poly, _BLOCK16
    else:
        k_nm, k_m, blk = sigmoid_kernel_nomask, sigmoid_kernel, _BLOCK
    with torch_device_fn.device(x.device):
        with nested_dispatch(n):
            if n % blk == 0:
                k_nm[(n // blk,)](x, out, n, BLOCK=blk)
            else:
                k_m[(triton.cdiv(n, blk),)](x, out, n, BLOCK=blk)
    return out


def sigmoid(self):
    logger.debug("GEMS_SPACEMIT SIGMOID")
    if _direct_ok(self):
        out = torch.empty_like(self)
        return _launch_direct(self, out)
    output = sigmoid_forward(self)
    return output


def sigmoid_backward(grad_output, output):
    logger.debug("GEMS_SPACEMIT SIGMOID_BACKWARD")
    with nested_dispatch(grad_output.numel()):
        grad_input = sigmoid_backward_kernel(grad_output, output)
    return grad_input


def sigmoid_(A):
    logger.debug("GEMS_SPACEMIT SIGMOID_")
    if _direct_ok(A):
        return _launch_direct(A, A)
    out = sigmoid_forward(A, out0=A)
    return out
