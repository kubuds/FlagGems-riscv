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

"""wave165: broadcast addcmul / addcdiv / lerp on the spacemit backend.

All three entries (plus their out=/in-place forms) build a rank-2/3/4 i64
addptr in pointwise_dynamic as soon as an operand broadcasts; spine-opt's
PtrAnalysis refuses that addptr and every lane scalarises.  Measured on
16.8M f32 (probe w165/1, same process): addcmul (4096,1) 305.2 ms against
aten 6.0, addcdiv 302.1 against 18.8, lerp tensor-weight 349.2 against 63.7;
lerp with a scalar weight 59.6 against 44.1.  The nd fold from wave157/164
gives one dense stream per operand, so the same kernel shape serves all four
entries: one program walks R rows and a BLOCK-wide column block, and each
operand is either dense or constant over the folded tail.

Precision rules (probe w165/2-6, /15-20): the reference is always computed
outside use_gems.  aten CPU computes all four entries in float for f16 inputs
and casts once at the end -- the f32-intermediate form is word-for-word
identical to aten on 1M-element batteries, while f16 arithmetic differs by up
to 7.8e-03.  Two forms deviate by one ulp: f32 addcmul whose two non-output
operands are both constant over the folded columns (aten's vector path fuses
(alpha*t1)*t2+x into one fma there, 4003/4003 sampled elements), and the lerp
tail/head at some tensor sizes (aten's own path also switches with size:
(1024,1024) is the plain form, (256,512) the fused one).  Triton's
tl.math.fma is lowered to fmul+fadd by this backend (probe w165/6, LLIR; a
kernel using it is word-identical to the plain form, probe w165/19), so that
last bit is not reproducible here.  The kernel emits the plain rounded form,
which is what aten itself does for every other layout and what the old
generic path produced, so fidelity does not regress: <=1 ulp on those forms,
word-for-word elsewhere (170-case battery: 135 bit-exact, 35 within one ulp,
0 BAD).
"""

import os

import torch
import triton
import triton.language as tl

from flag_gems.runtime.backend._spacemit.ops.binary_fast import (
    _MIN_N,
    _WHERE_ND_BLOCK,
    _bc_fold,
    _ldw,
    _stw,
)

_TERNARY_MIN_COLS = 32


@triton.jit
def _ternary_nd_kernel(x_ptr, a_ptr, b_ptr, o_ptr,
                       xs0, xs1, xs2, as0, as1, as2, bs0, bs1, bs2,
                       n1, n2, ncol, nrows, R, value,
                       LEVELS: tl.constexpr, XC: tl.constexpr, AC: tl.constexpr,
                       BC: tl.constexpr, MODE: tl.constexpr, HEAD: tl.constexpr,
                       IS16: tl.constexpr, FASTEDGE: tl.constexpr,
                       BLOCK: tl.constexpr):
    """One program walks R rows x BLOCK columns of the broadcast output.

    MODE 0 addcmul (x + value*a*b), 1 addcdiv (x + value*a/b),
    2 lerp with a tensor weight (x=input, a=end, b=weight), 3 lerp with a
    scalar value (a=end, b unused, HEAD selects x + w*(e-x) against
    e - (e-x)*(1-w)).  All arithmetic is done in f32 and rounded once on
    store; that is exactly what aten's CPU kernels do for f16 inputs.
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
            xv = tl.load(x_ptr + xbase)
        else:
            xv = _ldw(x_ptr + xbase + col, m, FASTEDGE)
        abase = i0 * as0 + i1 * as1 + i2 * as2
        if AC:
            av = tl.load(a_ptr + abase)
        else:
            av = _ldw(a_ptr + abase + col, m, FASTEDGE)
        xf = xv.to(tl.float32)
        af = av.to(tl.float32)
        if MODE == 3:
            if HEAD:
                v = xf + value * (af - xf)
            else:
                v = af - (af - xf) * (1.0 - value)
        else:
            bbase = i0 * bs0 + i1 * bs1 + i2 * bs2
            if BC:
                bv = tl.load(b_ptr + bbase)
            else:
                bv = _ldw(b_ptr + bbase + col, m, FASTEDGE)
            bf = bv.to(tl.float32)
            if MODE == 0:
                v = xf + (value * af) * bf
            elif MODE == 1:
                v = xf + value * af / bf
            else:
                # A vector tl.where runs at ~1.5 GB/s on this backend (the
                # same finding as wave164's clamp bounds), so the two lerp
                # branches are selected with an integer bit mask instead.
                ha = xf + bf * (af - xf)
                ta = af - (af - xf) * (1.0 - bf)
                mk = 0 - (tl.abs(bf) < 0.5).to(tl.int32)
                hb = ha.to(tl.int32, bitcast=True)
                tb = ta.to(tl.int32, bitcast=True)
                # mk is all-ones when |w| < 0.5 and the mask selects its
                # second operand, so the head bits go second (a NaN weight
                # keeps the tail, as aten's false comparison does).
                v = (tb ^ ((tb ^ hb) & mk)).to(tl.float32, bitcast=True)
        if IS16:
            v = v.to(tl.float16)
        _stw(o_ptr + rr * ncol + col, v, m, FASTEDGE)


def _enabled() -> bool:
    return os.environ.get("FLAGGEMS_SPACEMIT_TERNARY_BC", "1") != "0"


def _f32(v):
    """Round a Python float to f32, matching aten's Scalar->opmath_t cast."""
    import struct
    return struct.unpack("f", struct.pack("f", float(v)))[0]


def _ternary_try(x, a, b, mode, value, out=None):
    """Fold a broadcast ternary op; None means no fast path."""
    if not _enabled():
        return None
    if not (
        isinstance(x, torch.Tensor)
        and isinstance(a, torch.Tensor)
        and x.dtype in (torch.float32, torch.float16)
        and a.dtype == x.dtype
    ):
        return None
    ts = [x, a]
    if mode != 3:
        if not isinstance(b, torch.Tensor) or b.dtype != x.dtype:
            return None
        ts.append(b)
    try:
        shape = tuple(torch.broadcast_shapes(*[tuple(t.shape) for t in ts]))
    except Exception:
        return None
    if len(shape) < 1 or len(shape) > 6:
        return None
    total = 1
    for s in shape:
        total *= int(s)
    if total < _MIN_N:
        return None
    plan = _bc_fold(shape, ts)
    if plan is None:
        return None
    cols, rows, levels, info = plan
    if cols < _TERNARY_MIN_COLS or rows * cols < _MIN_N:
        return None
    if out is None:
        o = torch.empty(shape, dtype=x.dtype, device=x.device)
    else:
        if (
            not out.is_contiguous()
            or out.dtype != x.dtype
            or tuple(out.shape) != shape
        ):
            return None
        o = out
    xs, as_ = info[0], info[1]
    bs = info[2] if mode != 3 else as_
    blk = min(_WHERE_ND_BLOCK, 1 << max(0, (cols - 1).bit_length()))
    nr = max(1, min(_WHERE_ND_BLOCK // blk, 1024, triton.cdiv(rows, 16)))
    fastedge = cols == blk and nr <= 32
    grid = (triton.cdiv(rows, nr), triton.cdiv(cols, blk))
    _ternary_nd_kernel[grid](
        x, a, (b if mode != 3 else a), o,
        xs[0], xs[1], xs[2], as_[0], as_[1], as_[2], bs[0], bs[1], bs[2],
        (int(shape[1]) if levels >= 2 else 1),
        (int(shape[2]) if levels >= 3 else 1),
        cols, rows, nr, value,
        LEVELS=levels, XC=(xs[3] == 0), AC=(as_[3] == 0), BC=(bs[3] == 0),
        MODE=mode, HEAD=(mode == 3 and abs(value) < 0.5),
        IS16=(x.dtype == torch.float16), FASTEDGE=fastedge, BLOCK=blk,
    )
    return o


# --- addcmul -----------------------------------------------------------------

def addcmul(inp, tensor1, tensor2, *, value=1.0):
    r = _ternary_try(inp, tensor1, tensor2, 0, _f32(value))
    if r is not None:
        return r
    from flag_gems.ops.addcmul import addcmul as _orig
    return _orig(inp, tensor1, tensor2, value=value)


def addcmul_out(inp, tensor1, tensor2, *, value=1.0, out):
    r = _ternary_try(inp, tensor1, tensor2, 0, _f32(value), out)
    if r is not None:
        return r
    from flag_gems.ops.addcmul import addcmul_out as _orig
    return _orig(inp, tensor1, tensor2, value=value, out=out)


def addcmul_(inp, tensor1, tensor2, *, value=1.0):
    r = _ternary_try(inp, tensor1, tensor2, 0, _f32(value), inp)
    if r is not None:
        return inp
    from flag_gems.ops.addcmul import addcmul_ as _orig
    return _orig(inp, tensor1, tensor2, value=value)


# --- addcdiv -----------------------------------------------------------------

def addcdiv(inp, tensor1, tensor2, *, value=1.0):
    r = _ternary_try(inp, tensor1, tensor2, 1, _f32(value))
    if r is not None:
        return r
    from flag_gems.ops.addcdiv import addcdiv as _orig
    return _orig(inp, tensor1, tensor2, value=value)


def addcdiv_out(inp, tensor1, tensor2, *, value=1.0, out):
    r = _ternary_try(inp, tensor1, tensor2, 1, _f32(value), out)
    if r is not None:
        return r
    from flag_gems.ops.addcdiv import addcdiv_out as _orig
    return _orig(inp, tensor1, tensor2, value=value, out=out)


def addcdiv_(inp, tensor1, tensor2, *, value=1.0):
    r = _ternary_try(inp, tensor1, tensor2, 1, _f32(value), inp)
    if r is not None:
        return inp
    from flag_gems.ops.addcdiv import addcdiv_ as _orig
    return _orig(inp, tensor1, tensor2, value=value)


# --- lerp --------------------------------------------------------------------

def lerp_tensor(input, end, weight):
    r = _ternary_try(input, end, weight, 2, 0.0)
    if r is not None:
        return r
    from flag_gems.ops.lerp import lerp_tensor as _orig
    return _orig(input, end, weight)


def lerp_tensor_(input, end, weight):
    r = _ternary_try(input, end, weight, 2, 0.0, input)
    if r is not None:
        return input
    from flag_gems.ops.lerp import lerp_tensor_ as _orig
    return _orig(input, end, weight)


def lerp_scalar(input, end, weight):
    r = _ternary_try(input, end, None, 3, _f32(weight))
    if r is not None:
        return r
    from flag_gems.ops.lerp import lerp_scalar as _orig
    return _orig(input, end, weight)


def lerp_scalar_(input, end, weight):
    r = _ternary_try(input, end, None, 3, _f32(weight), input)
    if r is not None:
        return input
    from flag_gems.ops.lerp import lerp_scalar_ as _orig
    return _orig(input, end, weight)
