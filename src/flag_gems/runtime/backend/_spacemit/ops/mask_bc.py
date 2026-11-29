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

"""Broadcast masked_fill fast path for K3 (wave158).

The generic ``pointwise_dynamic`` kernel indexes every operand with a rank-4
i64 expression as soon as the mask is broadcast; PtrAnalysis refuses the
addptr and the whole body runs per lane.  Measured at 16.8M elements
(ms, aten / generic / this path): (2,8,1024,1024) f16 20.9 / 498.8 / 4.8,
f32 25.2 / 517.1 / 7.6, mask (4096,1) 14.7 / 236.0 / 5.9, 2-D same shape
25.2 / 113.1 / 7.5.

The recipe is wave157's: fold the trailing output dims into one column block
(every operand dense or constant over that tail), split the remaining row
index into at most three levels, one program = R rows x BLOCK columns with all
index math scalar.  The mask is read through a uint8 view (wave155: torch.bool
is an i1 pointer here and the load never vectorises).  A mask that is constant
across the whole column block becomes a bit-select ``x ^ ((x ^ v) & -m)``
instead of a predicate splat.

Kill switch: FLAGGEMS_SPACEMIT_MASK_BC=0.
"""

import os

import torch
import triton
import triton.language as tl

from .binary_fast import _bc_fold, _ldw, _stw

_BLOCK = 16384
_TOTAL = 65536
_MIN_COLS = 16
# below ~0.5M elements the generic kernel's lower launch count wins: 256x256
# aten 0.200 vs 0.263, 512x256 0.236 vs 0.273, 512x512 0.275 vs 0.319, but
# 1024x512 0.558 vs 0.472 and 1024x1024 1.804 vs 0.612.
_GATE_N = 1 << 19


def _enabled() -> bool:
    return (
        os.environ.get("FLAGGEMS_SPACEMIT_MASK_BC", "1") != "0"
        and os.environ.get("FLAGGEMS_SPACEMIT_BINARY_FAST", "1") != "0"
    )


@triton.jit
def _mfill_nd_kernel(m_ptr, x_ptr, o_ptr,
                     ms0, ms1, ms2, xs0, xs1, xs2,
                     n1, n2, ncol, nrows, R, v,
                     LEVELS: tl.constexpr, MC: tl.constexpr,
                     IS16: tl.constexpr, FASTEDGE: tl.constexpr,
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
        mbase = i0 * ms0 + i1 * ms1 + i2 * ms2
        xbase = i0 * xs0 + i1 * xs1 + i2 * xs2
        x = _ldw(x_ptr + xbase + col, m, FASTEDGE)
        if MC:
            # row-constant mask: integer splat select, bit-exact
            mv = tl.load(m_ptr + mbase) != 0
            if IS16:
                mk = 0 - mv.to(tl.int16)
                vv = v.to(tl.float16)
                xb = x.to(tl.int16, bitcast=True)
                vb = vv.to(tl.int16, bitcast=True)
                out = (xb ^ ((xb ^ vb) & mk)).to(tl.float16, bitcast=True)
            else:
                mk = 0 - mv.to(tl.int32)
                xb = x.to(tl.int32, bitcast=True)
                vb = v.to(tl.int32, bitcast=True)
                out = (xb ^ ((xb ^ vb) & mk)).to(tl.float32, bitcast=True)
        else:
            mv = tl.load(m_ptr + mbase + col, mask=mcol, other=0) != 0
            if IS16:
                out = tl.where(mv, v.to(tl.float16), x)
            else:
                out = tl.where(mv, v, x)
        _stw(o_ptr + rr * ncol + col, out, m, FASTEDGE)


def _mfill_try(inp, mask, value, out=None):
    if not _enabled():
        return None
    if inp.dtype not in (torch.float32, torch.float16):
        return None
    if mask.dtype != torch.bool:
        return None
    if inp.ndim < 1 or inp.ndim > 6:
        return None
    if inp.numel() < _GATE_N:
        return None
    # An incompatible mask must raise exactly like torch does, and _bc_fold
    # would read a mismatched size-1 dim as a broadcast: validate first.
    try:
        if tuple(torch.broadcast_shapes(tuple(mask.shape), tuple(inp.shape))) != tuple(
            inp.shape
        ):
            return None
    except Exception:
        return None
    try:
        mu8 = mask.view(torch.uint8)
    except Exception:
        return None
    plan = _bc_fold(tuple(inp.shape), (mu8, inp))
    if plan is None:
        return None
    cols, rows, levels, info = plan
    if cols < _MIN_COLS:
        return None
    mc = info[0][3] == 0
    if out is None:
        o = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)
    else:
        if (
            not out.is_contiguous()
            or out.dtype != inp.dtype
            or tuple(out.shape) != tuple(inp.shape)
        ):
            return None
        o = out
    blk = min(_BLOCK, 1 << max(0, (cols - 1).bit_length()))
    nr = max(1, min(_TOTAL // blk, 64, triton.cdiv(rows, 16)))
    fastedge = cols == blk and nr <= 32
    grid = (triton.cdiv(rows, nr), triton.cdiv(cols, blk))
    ms, xs = info
    _mfill_nd_kernel[grid](
        mu8, inp, o,
        ms[0], ms[1], ms[2], xs[0], xs[1], xs[2],
        (int(inp.shape[1]) if levels >= 2 else 1),
        (int(inp.shape[2]) if levels >= 3 else 1),
        cols, rows, nr, float(value),
        LEVELS=levels, MC=mc, IS16=(inp.dtype == torch.float16),
        FASTEDGE=fastedge, BLOCK=blk,
    )
    return o


def masked_fill(inp, mask, value):
    if torch.is_tensor(value):
        value = value.item()
    o = _mfill_try(inp, mask, value)
    if o is not None:
        return o
    from flag_gems.ops.masked_fill import masked_fill as _generic

    return _generic(inp, mask, value)


def masked_fill_(inp, mask, value):
    if torch.is_tensor(value):
        value = value.item()
    o = _mfill_try(inp, mask, value, out=inp)
    if o is not None:
        return o
    from flag_gems.ops.masked_fill import masked_fill_ as _generic

    return _generic(inp, mask, value)
