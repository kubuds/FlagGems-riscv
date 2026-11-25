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
"""wave138: non-inner softmax/log_softmax backward as a 1-D row stream.

wave137 moved 16-bit non-inner backward onto the composed walk because the
fused generic kernel returns garbage there (inf/nan at (64,12,7) bf16, and a
5.1e-01 error for f32 in a long process).  The composed walk is correct but
pays for six f32 temporaries and a strided torch reduction: 202.8 ms at
(4,2048,512) bf16 dim=1 against 11.2 ms for the fused kernel it replaced.

This module keeps the composed semantics and drops the temporaries.  One
program per (inner block, outer index); inside the program the reduction axis
is walked twice as a 1-D stream - first accumulating the per-inner-column
statistic, then applying it - so the operands are read twice and dx is written
once, all in f32 registers.  There is no SB buffer and no second launch.

Measured at the public entry (same process, interleaved A/B, min of 5, ms,
old -> stream): softmax backward (4,2048,512) bf16 dim=1 204.0 -> 2.37 (86x),
f16 202.6 -> 2.84, (8,4096,256) bf16 405.8 -> 9.66 (42x), (2,1024,1024) f16
dim=1 105.6 -> 1.77 (60x), dim=0 108.8 -> 4.85 (22x), (8,16,32,32) bf16 dim=2
14.65 -> 2.24 (6.6x), (64,12,7) bf16 4.72 -> 1.22 (3.9x); log_softmax backward
(4,2048,512) bf16 221.7 -> 3.23 (68.6x), (2,1024,1024) f16 117.3 -> 1.48
(79x), (8,4096,256) f16 442.1 -> 10.29 (43x), (64,12,7) bf16 4.70 -> 1.11.
Both are now faster than the fused generic kernel they replace, not just
correct (softmax backward at (4,2048,512) bf16: 11.2 ms fused, 2.37 here).

f32 is taken by the log_softmax walk only.  There the walk replaces the
composed path (49.9 -> 5.07 ms at (4,2048,512), 9.8x), while the fused f32
softmax backward already sits at the stream's own price - 5.4 vs 5.2 ms at
(4,2048,512) and 9.6 vs 11.3 ms at (8,4096,256), a 0.84x loss - so the f32
softmax backward stays on the fused kernel.

The stream needs the inner axis to be wide enough to fill a lane block; at
inner=3 the walk is 1/43 of the useful width and measured 65.9 ms against 4.6
for the composed walk (the sm3 route owns that shape anyway).  Gate: contiguous,
ndim >= 2, dim != last, n_cols >= 2, and inner >= 32 or the tensor small enough
that the composed walk's per-call overhead dominates.

Block ladder (all measured on both dtypes): 128 lanes everywhere, 1024 only
when the inner axis is >= 16384.  128 beat 256 on every inner=512 cell
(log_softmax backward 3.17 vs 5.82) and on the 1M-wide dim=0 cells it loses to
1024 (3.95 vs 2.85); the one cell that prefers 256 - softmax backward at
(8,4096,256), 8.02 vs 9.97 - is the price of one rule instead of two.

Kill switch: FLAGGEMS_SPACEMIT_SBS=0.
"""

import os

import torch
import triton
import triton.language as tl

from ._dispatch import nested_dispatch
from .fastmath import exp_fast, exp_flag

_KILL = "FLAGGEMS_SPACEMIT_SBS"
_DTYPE16 = (torch.float16, torch.bfloat16)
_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_SMALL_NUMEL = 1 << 16   # below this the composed walk pays pure overhead
_MIN_INNER = 32          # narrower inner axes stay on the composed walk
_WIDE_INNER = 16384      # from here up the lane block pays for itself
_BLK_WIDE = 1024
_BLK = 128


@triton.jit
def _sbs_bwd(D, O, G, NC, INNER, BLOCK: tl.constexpr):
    """softmax backward: dx = y * (g - sum_k y*g), walked as a 1-D row stream.

    Two loops over the reduction axis in one program: the first accumulates
    s[inner] in f32 registers, the second applies it.  `off` is the only
    pointer offset and it never carries a div/mod, so both loads and the store
    stay vectorised.
    """
    pb = tl.program_id(0)
    po = tl.program_id(1)
    lanes = tl.arange(0, BLOCK)
    off = pb * BLOCK + lanes
    mk = off < INNER
    base = po * NC * INNER
    acc = tl.zeros([BLOCK], tl.float32)
    for k in range(0, NC):
        i = base + k * INNER + off
        o = tl.load(O + i, mask=mk, other=0.0).to(tl.float32)
        g = tl.load(G + i, mask=mk, other=0.0).to(tl.float32)
        acc += o * g
    for k in range(0, NC):
        i = base + k * INNER + off
        o = tl.load(O + i, mask=mk, other=0.0).to(tl.float32)
        g = tl.load(G + i, mask=mk, other=0.0).to(tl.float32)
        tl.store(D + i, (o * (g - acc)).to(D.dtype.element_ty), mask=mk)


@triton.jit
def _sbs_bwd_lsm(D, O, G, NC, INNER, FAST: tl.constexpr, BLOCK: tl.constexpr):
    """log_softmax backward: dx = g - exp(y) * sum_k g, same walk.

    The statistic only needs g, so the first loop reads half the bytes.  exp is
    ~1.45 ns/element through libm; exp_fast is used for the 16-bit outputs
    (1.5e-5 relative is 50x under a f16 ULP) and libm exp for f32.
    """
    pb = tl.program_id(0)
    po = tl.program_id(1)
    lanes = tl.arange(0, BLOCK)
    off = pb * BLOCK + lanes
    mk = off < INNER
    base = po * NC * INNER
    acc = tl.zeros([BLOCK], tl.float32)
    for k in range(0, NC):
        i = base + k * INNER + off
        acc += tl.load(G + i, mask=mk, other=0.0).to(tl.float32)
    for k in range(0, NC):
        i = base + k * INNER + off
        o = tl.load(O + i, mask=mk, other=0.0).to(tl.float32)
        g = tl.load(G + i, mask=mk, other=0.0).to(tl.float32)
        tl.store(D + i, (g - exp_fast(o, FAST) * acc).to(D.dtype.element_ty),
                 mask=mk)


def sbs_enabled() -> bool:
    return os.environ.get(_KILL, "1") != "0"


def _sbs_geom(shape, dim):
    d = dim % len(shape)
    n_cols = shape[d]
    inner = 1
    for s in shape[d + 1:]:
        inner *= s
    outer = 1
    for s in shape[:d]:
        outer *= s
    return outer, n_cols, inner, d


def _sbs_block(inner):
    return _BLK_WIDE if inner >= _WIDE_INNER else _BLK


def _sbs_common_ok(grad_output, output, dim, input_dtype, dtypes=_DTYPE16) -> bool:
    if not sbs_enabled():
        return False
    if output.ndim < 2 or not output.is_contiguous():
        return False
    if output.dtype not in dtypes or input_dtype != output.dtype:
        return False
    if grad_output.shape != output.shape or grad_output.dtype != output.dtype:
        return False
    if not grad_output.is_contiguous():
        return False
    outer, n_cols, inner, d = _sbs_geom(output.shape, dim)
    if n_cols < 2 or d == output.ndim - 1:
        return False
    if inner < _MIN_INNER and output.numel() > _SMALL_NUMEL:
        return False
    return True


def _sbs_args(grad_input, output, input_dtype):
    if grad_input is None:
        return torch.empty_like(output, dtype=input_dtype)
    if (
        not isinstance(grad_input, torch.Tensor)
        or grad_input.shape != output.shape
        or grad_input.dtype != input_dtype
        or not grad_input.is_contiguous()
    ):
        return None
    return grad_input


def _sbs_run(kernel, grad_output, output, dim, input_dtype, grad_input, fast=None):
    dx = _sbs_args(grad_input, output, input_dtype)
    if dx is None:
        return None
    outer, n_cols, inner, _ = _sbs_geom(output.shape, dim)
    blk = _sbs_block(inner)
    grid = (triton.cdiv(inner, blk), outer)
    with nested_dispatch(output.numel()):
        if fast is None:
            kernel[grid](dx, output, grad_output, n_cols, inner, BLOCK=blk)
        else:
            kernel[grid](dx, output, grad_output, n_cols, inner, FAST=fast,
                         BLOCK=blk)
    return dx


def sbs_backward(grad_output, output, dim, input_dtype, grad_input=None):
    """Return dx for softmax over a non-last dim, or None (gate declined)."""
    if not _sbs_common_ok(grad_output, output, dim, input_dtype):
        return None
    return _sbs_run(_sbs_bwd, grad_output, output, dim, input_dtype, grad_input)


def sbs_lsm_backward(grad_output, output, dim, input_dtype, grad_input=None):
    """Return dx for log_softmax over a non-last dim, or None (gate declined).

    f32 is taken here and not on the softmax backward: the composed walk it
    replaces is 49-96 ms on these shapes, while the fused softmax backward is
    already at the stream's own price (5.4 vs 5.2 ms, and 9.6 vs 11.3 at
    (8,4096,256) f32, i.e. a 0.84x loss).
    """
    if not _sbs_common_ok(grad_output, output, dim, input_dtype, _DTYPES):
        return None
    fast = exp_flag() if output.dtype in _DTYPE16 else 0
    return _sbs_run(_sbs_bwd_lsm, grad_output, output, dim, input_dtype,
                    grad_input, fast=fast)
