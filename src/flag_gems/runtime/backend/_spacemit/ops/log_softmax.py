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

"""vendor log_softmax: last-dim row fast path (wave17); everything else generic.

wave27: f16/bf16 join the fast path (they used to fall through to the generic
kernel: 26 ms vs 2.5 ms at 1024^2), and the output gets the multi-GB
MADV_HUGEPAGE hint softmax already had.  `half_to_float` is honoured by
allocating an f32 output; the kernels cast on store either way.

wave137 (correctness): the generic fused non-inner kernel is not trustworthy
for 16-bit inputs on spine-triton.  (64,12,7) bf16 dim=1 came back with inf in
7 of 8 runs (81-162 cells) through `log_softmax_out`, while the same launch
made from a standalone copy of the kernel body is exact - the compiled variant
goes bad depending on what else was compiled in the process.  A 5-rep battery
then showed 12 of 216 cells outside tolerance with inf / 4.82e+33 / 8.28e-01,
all of them in this op or in the generic backward.  So for float16/bfloat16
the fused non-inner kernel is no longer used: those dtypes take the composed
formulation (max, exp, sum, log on top of the vendor elementwise kernels),
which measured within one 16-bit ULP of the fp64 reference in every run.

Kill switches: FLAGGEMS_SPACEMIT_LOGSOFTMAX_FAST=0 (last-dim row kernel),
FLAGGEMS_SPACEMIT_LOGSOFTMAX_COMPOSED16=0 (go back to the fused kernel for
16-bit; only for reproducing the bug).
"""

import os

import torch

from flag_gems.ops.log_softmax import log_softmax as _generic_log_softmax
from flag_gems.ops.log_softmax import (
    log_softmax_backward as _generic_log_softmax_backward,
)
from flag_gems.ops.log_softmax import (
    log_softmax_backward_out as _generic_log_softmax_backward_out,
)
from flag_gems.ops.log_softmax import log_softmax_non_inner_composed
from flag_gems.ops.log_softmax import log_softmax_out as _generic_log_softmax_out

from .logsoftmax_fast import logsm_fast_enabled, logsm_launch
from .memhint import hugepage_hint
from .softmax_bwd_stream import sbs_lsm_backward as _sbs_lsm_backward
from .softmax_bwd_stream import sbs_lsm_forward as _sbs_lsm_forward

_FAST_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_DTYPE16 = (torch.float16, torch.bfloat16)


def composed16_enabled() -> bool:
    """wave137: 16-bit goes through the composed walk (see the module docstring)."""
    return os.environ.get("FLAGGEMS_SPACEMIT_LOGSOFTMAX_COMPOSED16", "1") != "0"


def _use_composed(x, dim) -> bool:
    """wave137: which log_softmax calls skip the generic fused kernels.

    16-bit: always (the fused non-inner kernel came back with inf; see the
    module docstring).  f32: rows narrower than 64 columns (the row kernel
    declines those, so the call lands on the generic inner kernel, which also
    produced a 5.1e-01 error once at (200,2560,3) dim=2) and every non-last
    dim (the generic non-inner kernel is the one that misbehaved; non-last
    log_softmax is rare, so the three-pass walk is the cheap insurance).
    """
    if not composed16_enabled() or x.numel() == 0 or x.ndim < 2:
        return False
    if x.dtype in _DTYPE16:
        return True
    if x.dtype != torch.float32:
        return False
    d = dim % x.ndim
    if d != x.ndim - 1:
        return True
    return x.shape[-1] < 64


def _composed_into(inp, dim, out):
    """max/exp/sum/log walk in f32, copied into `out` with one cast."""
    out.copy_(log_softmax_non_inner_composed(inp, dim % inp.ndim))
    return out


def log_softmax(self, dim, half_to_float=False):
    if (
        logsm_fast_enabled()
        and self.is_contiguous()
        and self.ndim >= 2
        and self.numel() > 0
        and self.dtype in _FAST_DTYPES
    ):
        d = dim % self.ndim
        if d == self.ndim - 1:
            N = self.shape[-1]
            M = self.numel() // N
            dtype = torch.float32 if half_to_float else self.dtype
            out = torch.empty_like(self, dtype=dtype)
            hugepage_hint(out)
            if logsm_launch(self, out, M, N):
                return out
    if _use_composed(self, dim):
        out = torch.empty_like(
            self, dtype=torch.float32 if half_to_float else self.dtype
        )
        hugepage_hint(out)
        # wave138: the composed walk is 268-444 ms on these shapes; the 1-D
        # stream does the same arithmetic in three passes.
        sbs = _sbs_lsm_forward(self, out, dim)
        if sbs is not None:
            return sbs
        return _composed_into(self, dim, out)
    return _generic_log_softmax(self, dim, half_to_float)


def log_softmax_out(self, dim, half_to_float=False, *, out):
    if (
        logsm_fast_enabled()
        and self.is_contiguous()
        and self.ndim >= 2
        and self.numel() > 0
        and self.dtype in _FAST_DTYPES
        and out.dtype == (torch.float32 if half_to_float else self.dtype)
        and out.is_contiguous()
        and len(out.shape) == len(self.shape)
    ):
        d = dim % self.ndim
        if d == self.ndim - 1 and out.shape[-1] == self.shape[-1]:
            N = self.shape[-1]
            M = self.numel() // N
            hugepage_hint(out)
            if logsm_launch(self, out, M, N):
                return out
    if _use_composed(self, dim):
        hugepage_hint(out)
        sbs = _sbs_lsm_forward(self, out, dim)
        if sbs is not None:
            return sbs
        return _composed_into(self, dim, out)
    return _generic_log_softmax_out(self, dim, half_to_float, out=out)


def log_softmax_backward_out(grad_output, output, dim, input_dtype, *, out):
    """wave137: dx = g - exp(y) * sum(g) for 16-bit; the fused generic kernel is
    not reliable there (see the module docstring).  wave138: the same formula as
    a 1-D two-pass stream when the dim is not the last one."""
    sbs = _sbs_lsm_backward(grad_output, output, dim, input_dtype, grad_input=out)
    if sbs is not None:
        return sbs
    if _use_composed(output, dim):
        g = grad_output.float()
        s = torch.sum(g, dim=dim, keepdim=True)
        out.copy_(g - torch.exp(output.float()) * s)
        return out
    return _generic_log_softmax_backward_out(
        grad_output, output, dim, input_dtype, out=out
    )


def log_softmax_backward(grad_output, output, dim, input_dtype):
    if _use_composed(output, dim):
        out = torch.empty_like(output, dtype=input_dtype)
        return log_softmax_backward_out(grad_output, output, dim, input_dtype, out=out)
    return _generic_log_softmax_backward(grad_output, output, dim, input_dtype)
