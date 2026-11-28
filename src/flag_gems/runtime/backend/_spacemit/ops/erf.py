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

"""wave156: direct-kernel erf for the _spacemit backend.

The generic path is a tile-512 pointwise_dynamic kernel whose tl.math.erf
lowers to a scalar libm call: 16.8M elements measured 115.7 ms (f16, 0.58 GB/s)
and 101.9 ms (f32, 1.32 GB/s), i.e. only 1.5-2.6x the pure memory floor below
it is compute.  fastmath.erf_fast (Abramowitz-Stegun 7.1.26 on an f32 carrier,
~3e-7 absolute) removes the libm call; this kernel adds the direct BLOCK=65536
launch with the nested dispatch path.  Dtype gate and fallback match the other
_spacemit unary fast paths: f16/bf16/f32 contiguous -> direct kernel, anything
else -> the generic pointwise implementation (the previous behaviour).

Kill switch: FLAGGEMS_SPACEMIT_ERF_FAST=0 falls back to the generic path.
"""

import logging
import os

import torch
import triton
import triton.language as tl

from flag_gems.ops.erf import erf as _c_erf, erf_ as _c_erf_
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from flag_gems.runtime.backend._spacemit.ops._dispatch import nested_dispatch
from flag_gems.runtime.backend._spacemit.ops.fastmath import erf_fast

logger = logging.getLogger(__name__)

_BLOCK = 65536


def _fast_enabled() -> bool:
    return os.environ.get("FLAGGEMS_SPACEMIT_ERF_FAST", "1") != "0"


def _direct_ok(t):
    return (
        t.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and t.is_contiguous()
    )


@libentry()
@triton.jit
def erf_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(y_ptr + offs, erf_fast(x).to(y_ptr.type.element_ty), mask=m)


@libentry()
@triton.jit
def erf_kernel_nomask(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    tl.store(y_ptr + offs, erf_fast(x).to(y_ptr.type.element_ty))


def _launch_direct(x, out):
    n = x.numel()
    if n == 0:
        return out
    with torch_device_fn.device(x.device):
        with nested_dispatch(n):
            if n % _BLOCK == 0:
                erf_kernel_nomask[(n // _BLOCK,)](x, out, n, BLOCK=_BLOCK)
            else:
                erf_kernel[(triton.cdiv(n, _BLOCK),)](x, out, n, BLOCK=_BLOCK)
    return out


def erf(A):
    logger.debug("GEMS_SPACEMIT ERF")
    if _fast_enabled() and _direct_ok(A):
        return _launch_direct(A, torch.empty_like(A))
    return _c_erf(A)


def erf_(A):
    logger.debug("GEMS_SPACEMIT ERF_")
    if _fast_enabled() and _direct_ok(A):
        return _launch_direct(A, A)
    return _c_erf_(A)
