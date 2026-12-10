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
import triton.language.extra.smt as smt

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@triton.jit
def _fill_scalar_kernel(OUT, n, VAL, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.full((BLOCK,), 1.0, tl.float32) * VAL
    tl.store(OUT + offs, v.to(OUT.type.element_ty), mask=offs < n)


_FILL_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _fast_cast(t, dtype):
    """Elementwise cast through the backend kernel (wave194).

    ``aten::to`` lowers to the generic copy kernel on this stack and runs at
    0.09 GB/s: 11.0 ms for the 1 MB f16 input of (8,64,32,32) and 21.5 ms for
    the 4 MB of (4,64,64,64), against 0.3 / 0.5 ms through lowp_gemm's 1-D
    cast.  Bit-exact (an elementwise conversion), so it is safe on every path
    that only needs the values in another dtype.
    """
    if t.dtype == dtype:
        return t
    if os.environ.get("FLAGGEMS_SPACEMIT_CONV_FAST_CAST", "1") == "0":
        return t.to(dtype)
    try:
        from flag_gems.runtime.backend._spacemit.ops.lowp_gemm import cast_dtype
    except ImportError:
        return t.to(dtype)
    return cast_dtype(t, dtype)


def materialize_out_grad(g):
    """Turn an expanded (stride-0) conv2d output grad into a real tensor.

    wave177: `loss.backward()` on a scalar loss hands conv2d a grad_output whose
    strides are all zero.  The f32 dX matmul lowers that stride-0 operand into an
    smt descriptor, spine-opt emits `spestruct.pack`, and mlir-translate does not
    have the dialect registered - the whole backward dies with
    "Dialect `spestruct' not found".  (f16 only survives because `.to(f32)`
    materialises the operand on the way in.)  aten's own copy is not a fix: the
    generic copy kernel scalarises rank-4 stride arithmetic and takes 21.3 ms for
    a 4 MB f32 grad against 0.27 ms for this fill.  Anything that is not a pure
    broadcast keeps the generic `contiguous()`.
    """
    if g.is_contiguous():
        return g
    if g.dtype in _FILL_DTYPES and all(s == 0 for s in g.stride()):
        out = torch.empty(g.shape, dtype=g.dtype, device=g.device)
        n = out.numel()
        val = g[(0,) * g.dim()].item()
        _fill_scalar_kernel[(triton.cdiv(n, 8192),)](out, n, val, BLOCK=8192)
        return out
    return g.contiguous()


# cols[n, g*KK + t, m] = w[g, 0, t] * dy[n, g, m]  (depthwise dX, wave184).
#
# One program per (sample, group).  Every dst row is a scaled copy of the same
# dy row, so the whole thing is 1-D runs: load dy once per block, store KK
# times.  The per-group matmul it replaces is [KK,1] @ [1,L] - a rank-1 outer
# product that the mm entry answers with a full dispatch (0.39 ms) per launch.
@libentry()
@triton.jit
def _dw_dx_cols_kernel(
    DY, W, COLS, G: tl.constexpr, KK: tl.constexpr, L, BLOCK: tl.constexpr,
    EXACT: tl.constexpr,
):
    n = tl.program_id(0)
    g = tl.program_id(1)
    row = n * G + g
    dy_row = DY + row * L
    cols_row = COLS + row * KK * L
    w_row = W + g * KK
    for off0 in range(0, L, BLOCK):
        off = off0 + tl.arange(0, BLOCK)
        if EXACT:
            v = tl.load(dy_row + off).to(tl.float32)
        else:
            m = off < L
            v = tl.load(dy_row + off, mask=m, other=0.0).to(tl.float32)
        for t in tl.static_range(KK):
            wv = tl.load(w_row + t).to(tl.float32)
            if EXACT:
                tl.store(cols_row + t * L + off, v * wv)
            else:
                tl.store(cols_row + t * L + off, v * wv, mask=m)


# dw[ci, t] = sum_{n,m} dy[n,g,m] * cols_x[n, ci*KK + t, m]  (wave184).
#
# Covers every convolution with ONE output channel per group (depthwise is the
# WC == 1 case), which is where the backward used to run in_n*groups tiny
# matmuls.  Grid (sample*channel,); the KK taps are unrolled inside the program
# and each one is a pure 1-D stream over two contiguous runs of length L, so the
# program count is n*C instead of n*C*KK (4608 -> 512 at (8,64,32,32) k3p1:
# 18 ms of per-program overhead -> 3.9 ms).  One program per (n, ci) writes its
# own KK partial sums; the caller reduces over the sample axis.  A loop over the
# sample axis inside the program does NOT compile here - spine-opt answers
# "scf.for op not bufferizable ... cannot avoid RaW conflict" for a loop-carried
# accumulator - and this backend has no atomics to fold samples in one launch.
@libentry()
@triton.jit
def _dw_wgrad_kernel(
    DY, COLS, DW, G: tl.constexpr, WC: tl.constexpr, C: tl.constexpr,
    KK: tl.constexpr, L, BLOCK: tl.constexpr, EXACT: tl.constexpr,
):
    ng = tl.program_id(0)
    ci = ng % C
    n = ng // C
    g = ci // WC
    d = DY + (n * G + g) * L
    for t in tl.static_range(KK):
        c = COLS + (ng * KK + t) * L
        acc = tl.zeros((BLOCK,), tl.float32)
        for off0 in range(0, L, BLOCK):
            off = off0 + tl.arange(0, BLOCK)
            if EXACT:
                a = tl.load(d + off).to(tl.float32)
                b = tl.load(c + off).to(tl.float32)
            else:
                m = off < L
                a = tl.load(d + off, mask=m, other=0.0).to(tl.float32)
                b = tl.load(c + off, mask=m, other=0.0).to(tl.float32)
            acc += a * b
        tl.store(DW + ng * KK + t, tl.sum(acc, axis=0))


def dw_dx_cols(out_grad, weight, in_n, groups, kk, length, acc_dtype):
    """Patch matrix of a one-output-per-group dX as a scaled copy of dy.

    ``weight`` is the [groups, 1, kk] view of the conv weight: with a single
    output channel per group the matmul ``W_g^T @ dy_g`` is a rank-1 outer
    product, so every row of the patch matrix is ``dy`` times one scalar.
    """
    cols = torch.empty(
        in_n, groups * kk, length, dtype=acc_dtype, device=out_grad.device
    )
    dy = out_grad.reshape(in_n * groups, length)
    wf = weight.reshape(groups, kk)
    block = 1024
    with torch_device_fn.device(out_grad.device):
        _dw_dx_cols_kernel[(in_n, groups)](
            dy,
            wf,
            cols,
            G=groups,
            KK=kk,
            L=length,
            BLOCK=block,
            EXACT=(length % block == 0),
        )
    return cols


def dw_weight_grad(x, out_grad, kh, kw, stride, padding, dilation, groups):
    """Weight gradient of a one-output-per-group conv from one unfold + a reduce.

    ``x`` must already be in the accumulator dtype (f32 for the 16-bit carriers).
    Returns the f32 gradient of shape ``[channels, kh*kw]``; the caller reshapes.
    """
    n, c = x.shape[0], x.shape[1]
    length = out_grad.shape[2] * out_grad.shape[3]
    kk = kh * kw
    wc = c // groups
    cols = torch.nn.functional.unfold(
        x, (kh, kw), dilation=dilation, padding=padding, stride=stride
    ).reshape(n, c * kk, length)
    part = torch.empty(n, c, kk, dtype=torch.float32, device=x.device)
    dy = out_grad.reshape(n * groups, length)
    block = 1024
    with torch_device_fn.device(x.device):
        _dw_wgrad_kernel[(n * c,)](
            dy,
            cols,
            part,
            G=groups,
            WC=wc,
            C=c,
            KK=kk,
            L=length,
            BLOCK=block,
            EXACT=(length % block == 0),
        )
    # n is the outer axis, so this is a non-inner reduction over n*c*kk
    # elements (a few thousand) - the reduce kernel's own dispatch, not a copy.
    return part.sum(dim=0)


# dW of a grouped 3x3 same-size conv read straight from padded planes (wave192).
#
# The unfold + bmm path writes the whole patch matrix (18.9 MB at
# (8,64,32,32) g16 oc64) and runs one bmm whose B operand is a transposed
# view: 11.8 ms for 21 MB (1.7 GB/s), 4.7 ms of unfold on top.  This kernel
# never materialises the patch matrix.  x and dy are each copied once into a
# plane padded by whole rows (PH rows above and below, PW columns on each
# side), so every tap is one constant flat offset:
#
#     dW[oc, ci, ky, kx] = sum_{n, q} DY[n, oc, q] * XP[n, ci, q + off(ky,kx)]
#
# with off(ky,kx) = (KH-1-PH+ky)*W2 + (kx-PW).  One program per
# (group, output channel, input channel) holds KK named 1-D accumulators; the
# sum over the sample axis is a tl.static_range inside the same program, so
# the whole dW is 16*4*4*9 = 2304 tl.sum calls.  Sample folding is what makes
# this shape work: p8 measured the per-(sample, group, channel) grid at
# 18432 sums (8.5 ms of epilogue, tl.sum lowers to a scalar loop here), a
# nested runtime sample loop trips spine-opt ("scf.for ... cannot avoid RaW
# conflict") and a flat i0 // LQ loop loses the induction variable's
# divisibility (66 ms).
#
# Measured, same process, min of 6, versus the live path:
#   (8,64,32,32) g16 oc64 k3p1  17.5 -> 12.7 ms (1.38x)
#   (4,64,64,64) g16 oc64 k3p1  42.2 -> 20.6 ms (2.05x)
#   (2,64,32,32) g16 oc64 k3p1   6.4 ->  4.1 ms (1.55x)
# The 9x tap re-read stays in L1 (a 32x32 plane is 4 KB); DRAM traffic is the
# two padded planes, 5 MB.  FLAGGEMS_SPACEMIT_CONV_WGRAD_FLAT=0 restores the
# unfold + bmm path.
@triton.jit
def _dw_plane_copy_kernel(SRC, DST, IH: tl.constexpr, IW: tl.constexpr,
                          W2: tl.constexpr, COLP: tl.constexpr,
                          ROFF: tl.constexpr, DROW: tl.constexpr,
                          BLOCK: tl.constexpr):
    p = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    m = i < IH * IW
    v = tl.load(SRC + p * (IH * IW) + i, mask=m, other=0.0)
    r = i // IW
    c = i - r * IW
    tl.store(DST + p * DROW + (r + ROFF) * W2 + c + COLP, v, mask=m)


@triton.jit
def _plane_flat_copy_kernel(SRC, DST, NOFF: tl.constexpr, DROW: tl.constexpr,
                            N: tl.constexpr, BLOCK: tl.constexpr):
    """wave206: one contiguous run per plane, SRC[p*N : p*N+N] to
    DST[p*DROW+NOFF : ...].

    The 2-D tile copy exists to move an IW-wide row into a W2-wide plane.  When
    W2 == IW (pad 0) there is no shift at all and the tile's masked store is
    pure loss: the x stack at 56x56 g8 ic8 copies in 0.57 ms here (single
    run) against 2.9 ms for the RB=64 tile; per plane with a 4096-lane block
    the whole copy measures 0.6 ms.
    """
    p = tl.program_id(0)
    idx = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = idx < N
    tl.store(DST + p * DROW + NOFF + idx, tl.load(SRC + p * N + idx, mask=m),
             mask=m)


@triton.jit
def _ld32(ptr):
    """Load a plane element and widen it to f32 (a no-op for f32 planes).

    wave194: the dW planes follow the input dtype, so f16/bf16 planes load as
    16-bit while the multiply and the accumulator stay f32.  An explicit
    widening is needed because the product of two f16 loads would otherwise
    stay f16.
    """
    return tl.load(ptr).to(tl.float32)


@libentry()
@triton.jit
def _dw_flat3_kernel(DYP, XP, OUT, G: tl.constexpr, OG: tl.constexpr,
                     IC: tl.constexpr, W2: tl.constexpr, CHUNK: tl.constexpr,
                     LQ: tl.constexpr, TB: tl.constexpr, LQX: tl.constexpr,
                     N: tl.constexpr, PW: tl.constexpr):
    g = tl.program_id(0)
    j = tl.program_id(1)
    oc = j // IC
    ci = j - oc * IC
    idx = tl.arange(0, CHUNK)
    a0 = tl.zeros((CHUNK,), tl.float32)
    a1 = tl.zeros((CHUNK,), tl.float32)
    a2 = tl.zeros((CHUNK,), tl.float32)
    a3 = tl.zeros((CHUNK,), tl.float32)
    a4 = tl.zeros((CHUNK,), tl.float32)
    a5 = tl.zeros((CHUNK,), tl.float32)
    a6 = tl.zeros((CHUNK,), tl.float32)
    a7 = tl.zeros((CHUNK,), tl.float32)
    a8 = tl.zeros((CHUNK,), tl.float32)
    for s in tl.static_range(N):
        db = DYP + (s * G + g) * OG * LQX + oc * LQX
        xb = XP + (s * G + g) * IC * LQX + ci * LQX + TB
        for c0 in range(0, LQ, CHUNK):
            dv = _ld32(db + c0 + idx)
            a0 += _ld32(xb + c0 + idx - PW) * dv
            a1 += _ld32(xb + c0 + idx + (1 - PW)) * dv
            a2 += _ld32(xb + c0 + idx + (2 - PW)) * dv
            a3 += _ld32(xb + c0 + idx + W2 - PW) * dv
            a4 += _ld32(xb + c0 + idx + W2 + (1 - PW)) * dv
            a5 += _ld32(xb + c0 + idx + W2 + (2 - PW)) * dv
            a6 += _ld32(xb + c0 + idx + 2 * W2 - PW) * dv
            a7 += _ld32(xb + c0 + idx + 2 * W2 + (1 - PW)) * dv
            a8 += _ld32(xb + c0 + idx + 2 * W2 + (2 - PW)) * dv
    ob = OUT + ((g * OG + oc) * IC + ci) * 9
    tl.store(ob + 0, tl.sum(a0, 0))
    tl.store(ob + 1, tl.sum(a1, 0))
    tl.store(ob + 2, tl.sum(a2, 0))
    tl.store(ob + 3, tl.sum(a3, 0))
    tl.store(ob + 4, tl.sum(a4, 0))
    tl.store(ob + 5, tl.sum(a5, 0))
    tl.store(ob + 6, tl.sum(a6, 0))
    tl.store(ob + 7, tl.sum(a7, 0))
    tl.store(ob + 8, tl.sum(a8, 0))


@triton.jit
def _dw_plane_copy2d_kernel(SRC, DST, IH: tl.constexpr, IW: tl.constexpr,
                            W2: tl.constexpr, COLP: tl.constexpr,
                            ROFF: tl.constexpr, DROW: tl.constexpr,
                            RB: tl.constexpr, BW: tl.constexpr):
    """Copy dW input planes row by row with no per-lane division (wave193).

    ``_dw_plane_copy_kernel`` above needs ``r = i // IW``; the spacemit
    PtrAnalysis will not rewrite an addptr fed by arith.divsi, so that store
    is scalarised (9.0 ms at 28x28, 22.1 ms at 56x56 for ~3 MB).  Here the row
    and column come from two aranges, the address stays affine, and the same
    copy runs 2.5x / 1.9x faster.
    """
    p = tl.program_id(0)
    r = tl.program_id(1) * RB + tl.arange(0, RB)
    c = tl.arange(0, BW)
    m = (r < IH)[:, None] & (c < IW)[None, :]
    v = tl.load(SRC + p * (IH * IW) + r[:, None] * IW + c[None, :], mask=m,
                other=0.0)
    tl.store(DST + p * DROW + (r[:, None] + ROFF) * W2 + (c[None, :] + COLP),
             v, mask=m)

@triton.jit
def _dw_plane_copy2d_sub_kernel(SRC, DST, OH: tl.constexpr, OW: tl.constexpr,
                                W2: tl.constexpr, COLP: tl.constexpr,
                                ROFF: tl.constexpr, DROW: tl.constexpr,
                                RB: tl.constexpr, BW: tl.constexpr):
    """Copy an OH x OW dY plane into the padded dW plane (wave205).

    Same row/column layout as _dw_plane_copy2d_kernel, but the source row
    stride is OW (the output plane is a sub-rectangle of the input plane when
    pad is below the centre).  Rows OH.. and columns OW.. of the destination
    stay zero from the caller's fill.
    """
    p = tl.program_id(0)
    r = tl.program_id(1) * RB + tl.arange(0, RB)
    c = tl.arange(0, BW)
    m = (r < OH)[:, None] & (c < OW)[None, :]
    v = tl.load(SRC + p * (OH * OW) + r[:, None] * OW + c[None, :], mask=m,
                other=0.0)
    tl.store(DST + p * DROW + (r[:, None] + ROFF) * W2 + (c[None, :] + COLP),
             v, mask=m)


@libentry()
@triton.jit
def _dw_flat3_ot4_kernel(DYP, XP, OUT, G: tl.constexpr, OG: tl.constexpr,
                        IC: tl.constexpr, W2: tl.constexpr,
                        CHUNK: tl.constexpr, LQ: tl.constexpr,
                        TB: tl.constexpr, LQX: tl.constexpr,
                        N: tl.constexpr, PW: tl.constexpr):
    """wave193: four output channels per program, x taps loaded once.

    Same layout as _dw_flat3_kernel, but the og = 4 outputs of a group share
    the nine x loads and each keeps its own nine accumulators (36 total).
    Loads per 128-lane block drop from og*(1+9) = 40 lanes to 4+9 = 13, which
    is what this core is bound by: 7.3 -> 5.6 ms at (8,64,32,32),
    14.2 -> 10.2 at (8,128,28,28), 19.0 -> 16.2 at (8,64,56,56).
    """
    g = tl.program_id(0)
    j = tl.program_id(1)
    ob = j // IC
    ci = j - ob * IC
    idx = tl.arange(0, CHUNK)
    a0_0 = tl.zeros((CHUNK,), tl.float32)
    a0_1 = tl.zeros((CHUNK,), tl.float32)
    a0_2 = tl.zeros((CHUNK,), tl.float32)
    a0_3 = tl.zeros((CHUNK,), tl.float32)
    a0_4 = tl.zeros((CHUNK,), tl.float32)
    a0_5 = tl.zeros((CHUNK,), tl.float32)
    a0_6 = tl.zeros((CHUNK,), tl.float32)
    a0_7 = tl.zeros((CHUNK,), tl.float32)
    a0_8 = tl.zeros((CHUNK,), tl.float32)
    a1_0 = tl.zeros((CHUNK,), tl.float32)
    a1_1 = tl.zeros((CHUNK,), tl.float32)
    a1_2 = tl.zeros((CHUNK,), tl.float32)
    a1_3 = tl.zeros((CHUNK,), tl.float32)
    a1_4 = tl.zeros((CHUNK,), tl.float32)
    a1_5 = tl.zeros((CHUNK,), tl.float32)
    a1_6 = tl.zeros((CHUNK,), tl.float32)
    a1_7 = tl.zeros((CHUNK,), tl.float32)
    a1_8 = tl.zeros((CHUNK,), tl.float32)
    a2_0 = tl.zeros((CHUNK,), tl.float32)
    a2_1 = tl.zeros((CHUNK,), tl.float32)
    a2_2 = tl.zeros((CHUNK,), tl.float32)
    a2_3 = tl.zeros((CHUNK,), tl.float32)
    a2_4 = tl.zeros((CHUNK,), tl.float32)
    a2_5 = tl.zeros((CHUNK,), tl.float32)
    a2_6 = tl.zeros((CHUNK,), tl.float32)
    a2_7 = tl.zeros((CHUNK,), tl.float32)
    a2_8 = tl.zeros((CHUNK,), tl.float32)
    a3_0 = tl.zeros((CHUNK,), tl.float32)
    a3_1 = tl.zeros((CHUNK,), tl.float32)
    a3_2 = tl.zeros((CHUNK,), tl.float32)
    a3_3 = tl.zeros((CHUNK,), tl.float32)
    a3_4 = tl.zeros((CHUNK,), tl.float32)
    a3_5 = tl.zeros((CHUNK,), tl.float32)
    a3_6 = tl.zeros((CHUNK,), tl.float32)
    a3_7 = tl.zeros((CHUNK,), tl.float32)
    a3_8 = tl.zeros((CHUNK,), tl.float32)
    for s in tl.static_range(N):
        db = DYP + (s * G + g) * OG * LQX + ob * 4 * LQX
        xb = XP + (s * G + g) * IC * LQX + ci * LQX + TB
        for c0 in range(0, LQ, CHUNK):
            d0 = _ld32(db + 0 * LQX + c0 + idx)
            d1 = _ld32(db + 1 * LQX + c0 + idx)
            d2 = _ld32(db + 2 * LQX + c0 + idx)
            d3 = _ld32(db + 3 * LQX + c0 + idx)
            x0 = _ld32(xb + c0 + idx - PW)
            a0_0 += x0 * d0
            a1_0 += x0 * d1
            a2_0 += x0 * d2
            a3_0 += x0 * d3
            x1 = _ld32(xb + c0 + idx + (1 - PW))
            a0_1 += x1 * d0
            a1_1 += x1 * d1
            a2_1 += x1 * d2
            a3_1 += x1 * d3
            x2 = _ld32(xb + c0 + idx + (2 - PW))
            a0_2 += x2 * d0
            a1_2 += x2 * d1
            a2_2 += x2 * d2
            a3_2 += x2 * d3
            x3 = _ld32(xb + c0 + idx + W2 - PW)
            a0_3 += x3 * d0
            a1_3 += x3 * d1
            a2_3 += x3 * d2
            a3_3 += x3 * d3
            x4 = _ld32(xb + c0 + idx + W2 + (1 - PW))
            a0_4 += x4 * d0
            a1_4 += x4 * d1
            a2_4 += x4 * d2
            a3_4 += x4 * d3
            x5 = _ld32(xb + c0 + idx + W2 + (2 - PW))
            a0_5 += x5 * d0
            a1_5 += x5 * d1
            a2_5 += x5 * d2
            a3_5 += x5 * d3
            x6 = _ld32(xb + c0 + idx + 2 * W2 - PW)
            a0_6 += x6 * d0
            a1_6 += x6 * d1
            a2_6 += x6 * d2
            a3_6 += x6 * d3
            x7 = _ld32(xb + c0 + idx + 2 * W2 + (1 - PW))
            a0_7 += x7 * d0
            a1_7 += x7 * d1
            a2_7 += x7 * d2
            a3_7 += x7 * d3
            x8 = _ld32(xb + c0 + idx + 2 * W2 + (2 - PW))
            a0_8 += x8 * d0
            a1_8 += x8 * d1
            a2_8 += x8 * d2
            a3_8 += x8 * d3
    tl.store(OUT + ((g * OG + ob * 4 + 0) * IC + ci) * 9 + 0,
             tl.sum(a0_0, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 0) * IC + ci) * 9 + 1,
             tl.sum(a0_1, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 0) * IC + ci) * 9 + 2,
             tl.sum(a0_2, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 0) * IC + ci) * 9 + 3,
             tl.sum(a0_3, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 0) * IC + ci) * 9 + 4,
             tl.sum(a0_4, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 0) * IC + ci) * 9 + 5,
             tl.sum(a0_5, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 0) * IC + ci) * 9 + 6,
             tl.sum(a0_6, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 0) * IC + ci) * 9 + 7,
             tl.sum(a0_7, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 0) * IC + ci) * 9 + 8,
             tl.sum(a0_8, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 1) * IC + ci) * 9 + 0,
             tl.sum(a1_0, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 1) * IC + ci) * 9 + 1,
             tl.sum(a1_1, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 1) * IC + ci) * 9 + 2,
             tl.sum(a1_2, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 1) * IC + ci) * 9 + 3,
             tl.sum(a1_3, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 1) * IC + ci) * 9 + 4,
             tl.sum(a1_4, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 1) * IC + ci) * 9 + 5,
             tl.sum(a1_5, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 1) * IC + ci) * 9 + 6,
             tl.sum(a1_6, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 1) * IC + ci) * 9 + 7,
             tl.sum(a1_7, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 1) * IC + ci) * 9 + 8,
             tl.sum(a1_8, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 2) * IC + ci) * 9 + 0,
             tl.sum(a2_0, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 2) * IC + ci) * 9 + 1,
             tl.sum(a2_1, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 2) * IC + ci) * 9 + 2,
             tl.sum(a2_2, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 2) * IC + ci) * 9 + 3,
             tl.sum(a2_3, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 2) * IC + ci) * 9 + 4,
             tl.sum(a2_4, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 2) * IC + ci) * 9 + 5,
             tl.sum(a2_5, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 2) * IC + ci) * 9 + 6,
             tl.sum(a2_6, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 2) * IC + ci) * 9 + 7,
             tl.sum(a2_7, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 2) * IC + ci) * 9 + 8,
             tl.sum(a2_8, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 3) * IC + ci) * 9 + 0,
             tl.sum(a3_0, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 3) * IC + ci) * 9 + 1,
             tl.sum(a3_1, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 3) * IC + ci) * 9 + 2,
             tl.sum(a3_2, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 3) * IC + ci) * 9 + 3,
             tl.sum(a3_3, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 3) * IC + ci) * 9 + 4,
             tl.sum(a3_4, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 3) * IC + ci) * 9 + 5,
             tl.sum(a3_5, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 3) * IC + ci) * 9 + 6,
             tl.sum(a3_6, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 3) * IC + ci) * 9 + 7,
             tl.sum(a3_7, 0))
    tl.store(OUT + ((g * OG + ob * 4 + 3) * IC + ci) * 9 + 8,
             tl.sum(a3_8, 0))

@libentry()
@triton.jit
def _dw_flat3_ot2_kernel(DYP, XP, OUT, G: tl.constexpr, OG: tl.constexpr,
                        IC: tl.constexpr, W2: tl.constexpr,
                        CHUNK: tl.constexpr, LQ: tl.constexpr,
                        TB: tl.constexpr, LQX: tl.constexpr,
                        N: tl.constexpr, PW: tl.constexpr):
    """wave193: two output channels per program (og even but not a multiple
    of four)."""
    g = tl.program_id(0)
    j = tl.program_id(1)
    ob = j // IC
    ci = j - ob * IC
    idx = tl.arange(0, CHUNK)
    a0_0 = tl.zeros((CHUNK,), tl.float32)
    a0_1 = tl.zeros((CHUNK,), tl.float32)
    a0_2 = tl.zeros((CHUNK,), tl.float32)
    a0_3 = tl.zeros((CHUNK,), tl.float32)
    a0_4 = tl.zeros((CHUNK,), tl.float32)
    a0_5 = tl.zeros((CHUNK,), tl.float32)
    a0_6 = tl.zeros((CHUNK,), tl.float32)
    a0_7 = tl.zeros((CHUNK,), tl.float32)
    a0_8 = tl.zeros((CHUNK,), tl.float32)
    a1_0 = tl.zeros((CHUNK,), tl.float32)
    a1_1 = tl.zeros((CHUNK,), tl.float32)
    a1_2 = tl.zeros((CHUNK,), tl.float32)
    a1_3 = tl.zeros((CHUNK,), tl.float32)
    a1_4 = tl.zeros((CHUNK,), tl.float32)
    a1_5 = tl.zeros((CHUNK,), tl.float32)
    a1_6 = tl.zeros((CHUNK,), tl.float32)
    a1_7 = tl.zeros((CHUNK,), tl.float32)
    a1_8 = tl.zeros((CHUNK,), tl.float32)
    for s in tl.static_range(N):
        db = DYP + (s * G + g) * OG * LQX + ob * 2 * LQX
        xb = XP + (s * G + g) * IC * LQX + ci * LQX + TB
        for c0 in range(0, LQ, CHUNK):
            d0 = _ld32(db + 0 * LQX + c0 + idx)
            d1 = _ld32(db + 1 * LQX + c0 + idx)
            x0 = _ld32(xb + c0 + idx - PW)
            a0_0 += x0 * d0
            a1_0 += x0 * d1
            x1 = _ld32(xb + c0 + idx + (1 - PW))
            a0_1 += x1 * d0
            a1_1 += x1 * d1
            x2 = _ld32(xb + c0 + idx + (2 - PW))
            a0_2 += x2 * d0
            a1_2 += x2 * d1
            x3 = _ld32(xb + c0 + idx + W2 - PW)
            a0_3 += x3 * d0
            a1_3 += x3 * d1
            x4 = _ld32(xb + c0 + idx + W2 + (1 - PW))
            a0_4 += x4 * d0
            a1_4 += x4 * d1
            x5 = _ld32(xb + c0 + idx + W2 + (2 - PW))
            a0_5 += x5 * d0
            a1_5 += x5 * d1
            x6 = _ld32(xb + c0 + idx + 2 * W2 - PW)
            a0_6 += x6 * d0
            a1_6 += x6 * d1
            x7 = _ld32(xb + c0 + idx + 2 * W2 + (1 - PW))
            a0_7 += x7 * d0
            a1_7 += x7 * d1
            x8 = _ld32(xb + c0 + idx + 2 * W2 + (2 - PW))
            a0_8 += x8 * d0
            a1_8 += x8 * d1
    tl.store(OUT + ((g * OG + ob * 2 + 0) * IC + ci) * 9 + 0,
             tl.sum(a0_0, 0))
    tl.store(OUT + ((g * OG + ob * 2 + 0) * IC + ci) * 9 + 1,
             tl.sum(a0_1, 0))
    tl.store(OUT + ((g * OG + ob * 2 + 0) * IC + ci) * 9 + 2,
             tl.sum(a0_2, 0))
    tl.store(OUT + ((g * OG + ob * 2 + 0) * IC + ci) * 9 + 3,
             tl.sum(a0_3, 0))
    tl.store(OUT + ((g * OG + ob * 2 + 0) * IC + ci) * 9 + 4,
             tl.sum(a0_4, 0))
    tl.store(OUT + ((g * OG + ob * 2 + 0) * IC + ci) * 9 + 5,
             tl.sum(a0_5, 0))
    tl.store(OUT + ((g * OG + ob * 2 + 0) * IC + ci) * 9 + 6,
             tl.sum(a0_6, 0))
    tl.store(OUT + ((g * OG + ob * 2 + 0) * IC + ci) * 9 + 7,
             tl.sum(a0_7, 0))
    tl.store(OUT + ((g * OG + ob * 2 + 0) * IC + ci) * 9 + 8,
             tl.sum(a0_8, 0))
    tl.store(OUT + ((g * OG + ob * 2 + 1) * IC + ci) * 9 + 0,
             tl.sum(a1_0, 0))
    tl.store(OUT + ((g * OG + ob * 2 + 1) * IC + ci) * 9 + 1,
             tl.sum(a1_1, 0))
    tl.store(OUT + ((g * OG + ob * 2 + 1) * IC + ci) * 9 + 2,
             tl.sum(a1_2, 0))
    tl.store(OUT + ((g * OG + ob * 2 + 1) * IC + ci) * 9 + 3,
             tl.sum(a1_3, 0))
    tl.store(OUT + ((g * OG + ob * 2 + 1) * IC + ci) * 9 + 4,
             tl.sum(a1_4, 0))
    tl.store(OUT + ((g * OG + ob * 2 + 1) * IC + ci) * 9 + 5,
             tl.sum(a1_5, 0))
    tl.store(OUT + ((g * OG + ob * 2 + 1) * IC + ci) * 9 + 6,
             tl.sum(a1_6, 0))
    tl.store(OUT + ((g * OG + ob * 2 + 1) * IC + ci) * 9 + 7,
             tl.sum(a1_7, 0))
    tl.store(OUT + ((g * OG + ob * 2 + 1) * IC + ci) * 9 + 8,
             tl.sum(a1_8, 0))

@libentry()
@triton.jit
def _dw_flat5_kernel(DYP, XP, OUT, G: tl.constexpr, OG: tl.constexpr,
                    IC: tl.constexpr, W2: tl.constexpr,
                    CHUNK: tl.constexpr, LQ: tl.constexpr,
                    TB: tl.constexpr, LQX: tl.constexpr,
                    N: tl.constexpr, PW: tl.constexpr):
    """wave193: 5x5 stride-1 pad-2 dW from the same padded planes.

    25 named accumulators; the spacemit frontend rejects a Python list of
    accumulators ("only tuple comprehensions are supported"), and 4x25 would
    not fit the register budget.  Against unfold + bmm: 52.9 -> 20.8 ms at
    (8,64,32,32), 224 -> 30.6 at (4,64,64,64), 185 -> 34.1 at (8,128,28,28),
    266 -> 52.2 at (8,64,56,56).
    """
    g = tl.program_id(0)
    j = tl.program_id(1)
    oc = j // IC
    ci = j - oc * IC
    idx = tl.arange(0, CHUNK)
    a0 = tl.zeros((CHUNK,), tl.float32)
    a1 = tl.zeros((CHUNK,), tl.float32)
    a2 = tl.zeros((CHUNK,), tl.float32)
    a3 = tl.zeros((CHUNK,), tl.float32)
    a4 = tl.zeros((CHUNK,), tl.float32)
    a5 = tl.zeros((CHUNK,), tl.float32)
    a6 = tl.zeros((CHUNK,), tl.float32)
    a7 = tl.zeros((CHUNK,), tl.float32)
    a8 = tl.zeros((CHUNK,), tl.float32)
    a9 = tl.zeros((CHUNK,), tl.float32)
    a10 = tl.zeros((CHUNK,), tl.float32)
    a11 = tl.zeros((CHUNK,), tl.float32)
    a12 = tl.zeros((CHUNK,), tl.float32)
    a13 = tl.zeros((CHUNK,), tl.float32)
    a14 = tl.zeros((CHUNK,), tl.float32)
    a15 = tl.zeros((CHUNK,), tl.float32)
    a16 = tl.zeros((CHUNK,), tl.float32)
    a17 = tl.zeros((CHUNK,), tl.float32)
    a18 = tl.zeros((CHUNK,), tl.float32)
    a19 = tl.zeros((CHUNK,), tl.float32)
    a20 = tl.zeros((CHUNK,), tl.float32)
    a21 = tl.zeros((CHUNK,), tl.float32)
    a22 = tl.zeros((CHUNK,), tl.float32)
    a23 = tl.zeros((CHUNK,), tl.float32)
    a24 = tl.zeros((CHUNK,), tl.float32)
    for s in tl.static_range(N):
        db = DYP + (s * G + g) * OG * LQX + oc * LQX
        xb = XP + (s * G + g) * IC * LQX + ci * LQX + TB
        for c0 in range(0, LQ, CHUNK):
            d = _ld32(db + c0 + idx)
            x0 = _ld32(xb + c0 + idx - PW)
            a0 += x0 * d
            x1 = _ld32(xb + c0 + idx + (1 - PW))
            a1 += x1 * d
            x2 = _ld32(xb + c0 + idx + (2 - PW))
            a2 += x2 * d
            x3 = _ld32(xb + c0 + idx + (3 - PW))
            a3 += x3 * d
            x4 = _ld32(xb + c0 + idx + (4 - PW))
            a4 += x4 * d
            x5 = _ld32(xb + c0 + idx + W2 - PW)
            a5 += x5 * d
            x6 = _ld32(xb + c0 + idx + W2 + (1 - PW))
            a6 += x6 * d
            x7 = _ld32(xb + c0 + idx + W2 + (2 - PW))
            a7 += x7 * d
            x8 = _ld32(xb + c0 + idx + W2 + (3 - PW))
            a8 += x8 * d
            x9 = _ld32(xb + c0 + idx + W2 + (4 - PW))
            a9 += x9 * d
            x10 = _ld32(xb + c0 + idx + 2 * W2 - PW)
            a10 += x10 * d
            x11 = _ld32(xb + c0 + idx + 2 * W2 + (1 - PW))
            a11 += x11 * d
            x12 = _ld32(xb + c0 + idx + 2 * W2 + (2 - PW))
            a12 += x12 * d
            x13 = _ld32(xb + c0 + idx + 2 * W2 + (3 - PW))
            a13 += x13 * d
            x14 = _ld32(xb + c0 + idx + 2 * W2 + (4 - PW))
            a14 += x14 * d
            x15 = _ld32(xb + c0 + idx + 3 * W2 - PW)
            a15 += x15 * d
            x16 = _ld32(xb + c0 + idx + 3 * W2 + (1 - PW))
            a16 += x16 * d
            x17 = _ld32(xb + c0 + idx + 3 * W2 + (2 - PW))
            a17 += x17 * d
            x18 = _ld32(xb + c0 + idx + 3 * W2 + (3 - PW))
            a18 += x18 * d
            x19 = _ld32(xb + c0 + idx + 3 * W2 + (4 - PW))
            a19 += x19 * d
            x20 = _ld32(xb + c0 + idx + 4 * W2 - PW)
            a20 += x20 * d
            x21 = _ld32(xb + c0 + idx + 4 * W2 + (1 - PW))
            a21 += x21 * d
            x22 = _ld32(xb + c0 + idx + 4 * W2 + (2 - PW))
            a22 += x22 * d
            x23 = _ld32(xb + c0 + idx + 4 * W2 + (3 - PW))
            a23 += x23 * d
            x24 = _ld32(xb + c0 + idx + 4 * W2 + (4 - PW))
            a24 += x24 * d
    tl.store(OUT + ((g * OG + oc) * IC + ci) * 25 + 0,
             tl.sum(a0, 0))
    tl.store(OUT + ((g * OG + oc) * IC + ci) * 25 + 1,
             tl.sum(a1, 0))
    tl.store(OUT + ((g * OG + oc) * IC + ci) * 25 + 2,
             tl.sum(a2, 0))
    tl.store(OUT + ((g * OG + oc) * IC + ci) * 25 + 3,
             tl.sum(a3, 0))
    tl.store(OUT + ((g * OG + oc) * IC + ci) * 25 + 4,
             tl.sum(a4, 0))
    tl.store(OUT + ((g * OG + oc) * IC + ci) * 25 + 5,
             tl.sum(a5, 0))
    tl.store(OUT + ((g * OG + oc) * IC + ci) * 25 + 6,
             tl.sum(a6, 0))
    tl.store(OUT + ((g * OG + oc) * IC + ci) * 25 + 7,
             tl.sum(a7, 0))
    tl.store(OUT + ((g * OG + oc) * IC + ci) * 25 + 8,
             tl.sum(a8, 0))
    tl.store(OUT + ((g * OG + oc) * IC + ci) * 25 + 9,
             tl.sum(a9, 0))
    tl.store(OUT + ((g * OG + oc) * IC + ci) * 25 + 10,
             tl.sum(a10, 0))
    tl.store(OUT + ((g * OG + oc) * IC + ci) * 25 + 11,
             tl.sum(a11, 0))
    tl.store(OUT + ((g * OG + oc) * IC + ci) * 25 + 12,
             tl.sum(a12, 0))
    tl.store(OUT + ((g * OG + oc) * IC + ci) * 25 + 13,
             tl.sum(a13, 0))
    tl.store(OUT + ((g * OG + oc) * IC + ci) * 25 + 14,
             tl.sum(a14, 0))
    tl.store(OUT + ((g * OG + oc) * IC + ci) * 25 + 15,
             tl.sum(a15, 0))
    tl.store(OUT + ((g * OG + oc) * IC + ci) * 25 + 16,
             tl.sum(a16, 0))
    tl.store(OUT + ((g * OG + oc) * IC + ci) * 25 + 17,
             tl.sum(a17, 0))
    tl.store(OUT + ((g * OG + oc) * IC + ci) * 25 + 18,
             tl.sum(a18, 0))
    tl.store(OUT + ((g * OG + oc) * IC + ci) * 25 + 19,
             tl.sum(a19, 0))
    tl.store(OUT + ((g * OG + oc) * IC + ci) * 25 + 20,
             tl.sum(a20, 0))
    tl.store(OUT + ((g * OG + oc) * IC + ci) * 25 + 21,
             tl.sum(a21, 0))
    tl.store(OUT + ((g * OG + oc) * IC + ci) * 25 + 22,
             tl.sum(a22, 0))
    tl.store(OUT + ((g * OG + oc) * IC + ci) * 25 + 23,
             tl.sum(a23, 0))
    tl.store(OUT + ((g * OG + oc) * IC + ci) * 25 + 24,
             tl.sum(a24, 0))



# wave198: dW of a 3x3 group out of the tensors themselves - no padded planes.
#
# wave193's layout pays two plane copies per call (a whole-plane fill plus a
# (RB,BW) tile) to make every tap a constant offset with no mask.  Measured on
# the dW entry of the training shapes (wave198 p1, same process, min of 4, ms):
#
#   shape                     total   copy   core
#   (8,28,28) g16 cg8 og8     24.46   4.61  18.99
#   (8,28,28) g16 cg4 og4      7.61   2.45   4.82
#   (4,56,56) g16 cg4 og4     13.30   5.35   7.47
#   (8,32,32) g16 cg4 og4     10.88   4.49   5.84
#
# so a fifth to two fifths of the entry is memory movement whose only purpose
# is the pad.  Two changes make the pad unnecessary:
#
#   * column: a kx != PW tap that crosses into the neighbouring row is killed
#     by a 0/1 value mask, the same trick _dx_flatn_kernel (wave196) and
#     _fwd_flatn_kernel (wave197) use - a value op, so the pointer stays
#     `i + constant` and the load still vectorises (tl.where blocks the fma
#     fusion, the multiply does not);
#   * row: the same trick with `i >= IW` / `i < P - IW`, so a ky != PH tap
#     that falls off the top or bottom of the plane contributes zero instead
#     of reading the neighbouring plane.
#
# Both planes then live in one contiguous buffer with a 64-element (256 B)
# aligned guard at each end, so all nine addresses stay inside the allocation
# and each copy is ONE flat run (3.8-6 GB/s) instead of a per-plane tile
# (1.3-1.9 GB/s).  The loop covers P = IH*IW elements instead of the padded
# (IH+2PH)*W2, which is where the core win comes from: 960 -> 784 at 28x28,
# 1024 -> 1024 at 32x32, 3528 -> 3136 at 56x56.
#
# The tail of a plane that CHUNK does not divide is covered by a 0/1 mask on
# the OT dY loads (a zero dY kills every tap of that lane), never by a scalar
# `min` on the index: a select feeding the addptr scalarises the load on this
# backend.
#
# FLAGGEMS_SPACEMIT_CONV_WGRAD_DIRECT=0 keeps the plane path.
@libentry()
@triton.jit
def _dw_direct_kernel(DYP, XP, OUT, G: tl.constexpr, OG: tl.constexpr,
                      IC: tl.constexpr, OT: tl.constexpr, P: tl.constexpr,
                      IW: tl.constexpr, CHUNK: tl.constexpr, N: tl.constexpr,
                      POW2W: tl.constexpr, TAIL: tl.constexpr):
    """wave198: OT output channels of one 3x3 group, taps straight from memory.

    One program per (group, output-channel tile, input channel): the nine x
    taps and the OT dY planes are read once per chunk and shared by the OT*9
    accumulators, exactly like _dw_flat3_ot4_kernel, but with no plane copy in
    front of it.
    """
    g = tl.program_id(0)
    j = tl.program_id(1)
    ob = j // IC
    ci = j - ob * IC
    base = tl.arange(0, CHUNK)
    a0_0 = tl.zeros((CHUNK,), tl.float32)
    a0_1 = tl.zeros((CHUNK,), tl.float32)
    a0_2 = tl.zeros((CHUNK,), tl.float32)
    a0_3 = tl.zeros((CHUNK,), tl.float32)
    a0_4 = tl.zeros((CHUNK,), tl.float32)
    a0_5 = tl.zeros((CHUNK,), tl.float32)
    a0_6 = tl.zeros((CHUNK,), tl.float32)
    a0_7 = tl.zeros((CHUNK,), tl.float32)
    a0_8 = tl.zeros((CHUNK,), tl.float32)
    a1_0 = tl.zeros((CHUNK,), tl.float32)
    a1_1 = tl.zeros((CHUNK,), tl.float32)
    a1_2 = tl.zeros((CHUNK,), tl.float32)
    a1_3 = tl.zeros((CHUNK,), tl.float32)
    a1_4 = tl.zeros((CHUNK,), tl.float32)
    a1_5 = tl.zeros((CHUNK,), tl.float32)
    a1_6 = tl.zeros((CHUNK,), tl.float32)
    a1_7 = tl.zeros((CHUNK,), tl.float32)
    a1_8 = tl.zeros((CHUNK,), tl.float32)
    if OT > 2:
        a2_0 = tl.zeros((CHUNK,), tl.float32)
        a2_1 = tl.zeros((CHUNK,), tl.float32)
        a2_2 = tl.zeros((CHUNK,), tl.float32)
        a2_3 = tl.zeros((CHUNK,), tl.float32)
        a2_4 = tl.zeros((CHUNK,), tl.float32)
        a2_5 = tl.zeros((CHUNK,), tl.float32)
        a2_6 = tl.zeros((CHUNK,), tl.float32)
        a2_7 = tl.zeros((CHUNK,), tl.float32)
        a2_8 = tl.zeros((CHUNK,), tl.float32)
        a3_0 = tl.zeros((CHUNK,), tl.float32)
        a3_1 = tl.zeros((CHUNK,), tl.float32)
        a3_2 = tl.zeros((CHUNK,), tl.float32)
        a3_3 = tl.zeros((CHUNK,), tl.float32)
        a3_4 = tl.zeros((CHUNK,), tl.float32)
        a3_5 = tl.zeros((CHUNK,), tl.float32)
        a3_6 = tl.zeros((CHUNK,), tl.float32)
        a3_7 = tl.zeros((CHUNK,), tl.float32)
        a3_8 = tl.zeros((CHUNK,), tl.float32)
    for s in tl.static_range(N):
        db = DYP + (s * G + g) * OG * P + ob * OT * P
        xb = XP + (s * G + g) * IC * P + ci * P
        for c0 in range(0, P, CHUNK):
            i = c0 + base
            if POW2W:
                cc = i & (IW - 1)
            else:
                cc = i % IW
            mc0 = (cc >= 1).to(tl.float32)
            mc2 = (cc < IW - 1).to(tl.float32)
            mr0 = (i >= IW).to(tl.float32)
            mr2 = (i < P - IW).to(tl.float32)
            m00 = mr0 * mc0
            m02 = mr0 * mc2
            m20 = mr2 * mc0
            m22 = mr2 * mc2
            d0 = _ld32(db + i)
            d1 = _ld32(db + P + i)
            if TAIL:
                mt = (i < P).to(tl.float32)
                d0 = d0 * mt
                d1 = d1 * mt
            if OT > 2:
                d2 = _ld32(db + 2 * P + i)
                d3 = _ld32(db + 3 * P + i)
                if TAIL:
                    d2 = d2 * mt
                    d3 = d3 * mt
            x0 = _ld32(xb + i - IW - 1) * m00
            a0_0 += x0 * d0
            a1_0 += x0 * d1
            if OT > 2:
                a2_0 += x0 * d2
                a3_0 += x0 * d3
            x1 = _ld32(xb + i - IW) * mr0
            a0_1 += x1 * d0
            a1_1 += x1 * d1
            if OT > 2:
                a2_1 += x1 * d2
                a3_1 += x1 * d3
            x2 = _ld32(xb + i - IW + 1) * m02
            a0_2 += x2 * d0
            a1_2 += x2 * d1
            if OT > 2:
                a2_2 += x2 * d2
                a3_2 += x2 * d3
            x3 = _ld32(xb + i - 1) * mc0
            a0_3 += x3 * d0
            a1_3 += x3 * d1
            if OT > 2:
                a2_3 += x3 * d2
                a3_3 += x3 * d3
            x4 = _ld32(xb + i)
            a0_4 += x4 * d0
            a1_4 += x4 * d1
            if OT > 2:
                a2_4 += x4 * d2
                a3_4 += x4 * d3
            x5 = _ld32(xb + i + 1) * mc2
            a0_5 += x5 * d0
            a1_5 += x5 * d1
            if OT > 2:
                a2_5 += x5 * d2
                a3_5 += x5 * d3
            x6 = _ld32(xb + i + IW - 1) * m20
            a0_6 += x6 * d0
            a1_6 += x6 * d1
            if OT > 2:
                a2_6 += x6 * d2
                a3_6 += x6 * d3
            x7 = _ld32(xb + i + IW) * mr2
            a0_7 += x7 * d0
            a1_7 += x7 * d1
            if OT > 2:
                a2_7 += x7 * d2
                a3_7 += x7 * d3
            x8 = _ld32(xb + i + IW + 1) * m22
            a0_8 += x8 * d0
            a1_8 += x8 * d1
            if OT > 2:
                a2_8 += x8 * d2
                a3_8 += x8 * d3
    o0 = OUT + ((g * OG + ob * OT) * IC + ci) * 9
    tl.store(o0 + 0, tl.sum(a0_0, 0))
    tl.store(o0 + 1, tl.sum(a0_1, 0))
    tl.store(o0 + 2, tl.sum(a0_2, 0))
    tl.store(o0 + 3, tl.sum(a0_3, 0))
    tl.store(o0 + 4, tl.sum(a0_4, 0))
    tl.store(o0 + 5, tl.sum(a0_5, 0))
    tl.store(o0 + 6, tl.sum(a0_6, 0))
    tl.store(o0 + 7, tl.sum(a0_7, 0))
    tl.store(o0 + 8, tl.sum(a0_8, 0))
    o1 = o0 + IC * 9
    tl.store(o1 + 0, tl.sum(a1_0, 0))
    tl.store(o1 + 1, tl.sum(a1_1, 0))
    tl.store(o1 + 2, tl.sum(a1_2, 0))
    tl.store(o1 + 3, tl.sum(a1_3, 0))
    tl.store(o1 + 4, tl.sum(a1_4, 0))
    tl.store(o1 + 5, tl.sum(a1_5, 0))
    tl.store(o1 + 6, tl.sum(a1_6, 0))
    tl.store(o1 + 7, tl.sum(a1_7, 0))
    tl.store(o1 + 8, tl.sum(a1_8, 0))
    if OT > 2:
        o2 = o1 + IC * 9
        tl.store(o2 + 0, tl.sum(a2_0, 0))
        tl.store(o2 + 1, tl.sum(a2_1, 0))
        tl.store(o2 + 2, tl.sum(a2_2, 0))
        tl.store(o2 + 3, tl.sum(a2_3, 0))
        tl.store(o2 + 4, tl.sum(a2_4, 0))
        tl.store(o2 + 5, tl.sum(a2_5, 0))
        tl.store(o2 + 6, tl.sum(a2_6, 0))
        tl.store(o2 + 7, tl.sum(a2_7, 0))
        tl.store(o2 + 8, tl.sum(a2_8, 0))
        o3 = o2 + IC * 9
        tl.store(o3 + 0, tl.sum(a3_0, 0))
        tl.store(o3 + 1, tl.sum(a3_1, 0))
        tl.store(o3 + 2, tl.sum(a3_2, 0))
        tl.store(o3 + 3, tl.sum(a3_3, 0))
        tl.store(o3 + 4, tl.sum(a3_4, 0))
        tl.store(o3 + 5, tl.sum(a3_5, 0))
        tl.store(o3 + 6, tl.sum(a3_6, 0))
        tl.store(o3 + 7, tl.sum(a3_7, 0))
        tl.store(o3 + 8, tl.sum(a3_8, 0))


# wave200: OT output channels share the 25 x taps - one x load feeds OT
# accumulators, so the load traffic per output channel drops by OT.  OT=1
# reproduces wave199 bit for bit; OT=2 measures 1.09-1.31x on the core (28x28
# 1.09, 32x32 1.20-1.25, 56x56 1.31, 64x64 1.29, og 2 at 64x64 1.31) at
# chunk 64 on an f32 plane, ties at 128 lanes (0.99) and loses on 16-bit
# (0.92-0.93, chunk 128) - the caller only asks for OT=2 on f32.  The masks,
# guards and tail handling are unchanged from wave199.
@libentry()
@triton.jit
def _dw_direct5_kernel(DYP, XP, OUT, G: tl.constexpr, OG: tl.constexpr,
                       IC: tl.constexpr, OT: tl.constexpr, P: tl.constexpr,
                       IW: tl.constexpr, CHUNK: tl.constexpr,
                       N: tl.constexpr, POW2W: tl.constexpr,
                       TAIL: tl.constexpr):
    """wave199/200: one 5x5 group, OT output channels, taps from memory."""
    g = tl.program_id(0)
    j = tl.program_id(1)
    ob = j // IC
    ci = j - ob * IC
    base = tl.arange(0, CHUNK)
    a0_0 = tl.zeros((CHUNK,), tl.float32)
    a1_0 = tl.zeros((CHUNK,), tl.float32)
    a2_0 = tl.zeros((CHUNK,), tl.float32)
    a3_0 = tl.zeros((CHUNK,), tl.float32)
    a4_0 = tl.zeros((CHUNK,), tl.float32)
    a5_0 = tl.zeros((CHUNK,), tl.float32)
    a6_0 = tl.zeros((CHUNK,), tl.float32)
    a7_0 = tl.zeros((CHUNK,), tl.float32)
    a8_0 = tl.zeros((CHUNK,), tl.float32)
    a9_0 = tl.zeros((CHUNK,), tl.float32)
    a10_0 = tl.zeros((CHUNK,), tl.float32)
    a11_0 = tl.zeros((CHUNK,), tl.float32)
    a12_0 = tl.zeros((CHUNK,), tl.float32)
    a13_0 = tl.zeros((CHUNK,), tl.float32)
    a14_0 = tl.zeros((CHUNK,), tl.float32)
    a15_0 = tl.zeros((CHUNK,), tl.float32)
    a16_0 = tl.zeros((CHUNK,), tl.float32)
    a17_0 = tl.zeros((CHUNK,), tl.float32)
    a18_0 = tl.zeros((CHUNK,), tl.float32)
    a19_0 = tl.zeros((CHUNK,), tl.float32)
    a20_0 = tl.zeros((CHUNK,), tl.float32)
    a21_0 = tl.zeros((CHUNK,), tl.float32)
    a22_0 = tl.zeros((CHUNK,), tl.float32)
    a23_0 = tl.zeros((CHUNK,), tl.float32)
    a24_0 = tl.zeros((CHUNK,), tl.float32)
    if OT > 1:
        a0_1 = tl.zeros((CHUNK,), tl.float32)
        a1_1 = tl.zeros((CHUNK,), tl.float32)
        a2_1 = tl.zeros((CHUNK,), tl.float32)
        a3_1 = tl.zeros((CHUNK,), tl.float32)
        a4_1 = tl.zeros((CHUNK,), tl.float32)
        a5_1 = tl.zeros((CHUNK,), tl.float32)
        a6_1 = tl.zeros((CHUNK,), tl.float32)
        a7_1 = tl.zeros((CHUNK,), tl.float32)
        a8_1 = tl.zeros((CHUNK,), tl.float32)
        a9_1 = tl.zeros((CHUNK,), tl.float32)
        a10_1 = tl.zeros((CHUNK,), tl.float32)
        a11_1 = tl.zeros((CHUNK,), tl.float32)
        a12_1 = tl.zeros((CHUNK,), tl.float32)
        a13_1 = tl.zeros((CHUNK,), tl.float32)
        a14_1 = tl.zeros((CHUNK,), tl.float32)
        a15_1 = tl.zeros((CHUNK,), tl.float32)
        a16_1 = tl.zeros((CHUNK,), tl.float32)
        a17_1 = tl.zeros((CHUNK,), tl.float32)
        a18_1 = tl.zeros((CHUNK,), tl.float32)
        a19_1 = tl.zeros((CHUNK,), tl.float32)
        a20_1 = tl.zeros((CHUNK,), tl.float32)
        a21_1 = tl.zeros((CHUNK,), tl.float32)
        a22_1 = tl.zeros((CHUNK,), tl.float32)
        a23_1 = tl.zeros((CHUNK,), tl.float32)
        a24_1 = tl.zeros((CHUNK,), tl.float32)
    for s in tl.static_range(N):
        db = DYP + (s * G + g) * OG * P + ob * OT * P
        xb = XP + (s * G + g) * IC * P + ci * P
        for c0 in range(0, P, CHUNK):
            i = c0 + base
            if POW2W:
                cc = i & (IW - 1)
            else:
                cc = i % IW
            m0 = (cc >= 2).to(tl.float32)
            m1 = (cc >= 1).to(tl.float32)
            m3 = (cc < IW - 1).to(tl.float32)
            m4 = (cc < IW - 2).to(tl.float32)
            r0 = (i >= 2 * IW).to(tl.float32)
            r1 = (i >= IW).to(tl.float32)
            r3 = (i < P - IW).to(tl.float32)
            r4 = (i < P - 2 * IW).to(tl.float32)
            d0 = _ld32(db + i)
            if OT > 1:
                d1 = _ld32(db + P + i)
            if TAIL:
                mt = (i < P).to(tl.float32)
                d0 = d0 * mt
                if OT > 1:
                    d1 = d1 * mt
            x0 = _ld32(xb + i - 2 * IW - 2) * (r0 * m0)
            a0_0 += x0 * d0
            if OT > 1:
                a0_1 += x0 * d1
            x1 = _ld32(xb + i - 2 * IW - 1) * (r0 * m1)
            a1_0 += x1 * d0
            if OT > 1:
                a1_1 += x1 * d1
            x2 = _ld32(xb + i - 2 * IW) * r0
            a2_0 += x2 * d0
            if OT > 1:
                a2_1 += x2 * d1
            x3 = _ld32(xb + i - 2 * IW + 1) * (r0 * m3)
            a3_0 += x3 * d0
            if OT > 1:
                a3_1 += x3 * d1
            x4 = _ld32(xb + i - 2 * IW + 2) * (r0 * m4)
            a4_0 += x4 * d0
            if OT > 1:
                a4_1 += x4 * d1
            x5 = _ld32(xb + i - 1 * IW - 2) * (r1 * m0)
            a5_0 += x5 * d0
            if OT > 1:
                a5_1 += x5 * d1
            x6 = _ld32(xb + i - 1 * IW - 1) * (r1 * m1)
            a6_0 += x6 * d0
            if OT > 1:
                a6_1 += x6 * d1
            x7 = _ld32(xb + i - 1 * IW) * r1
            a7_0 += x7 * d0
            if OT > 1:
                a7_1 += x7 * d1
            x8 = _ld32(xb + i - 1 * IW + 1) * (r1 * m3)
            a8_0 += x8 * d0
            if OT > 1:
                a8_1 += x8 * d1
            x9 = _ld32(xb + i - 1 * IW + 2) * (r1 * m4)
            a9_0 += x9 * d0
            if OT > 1:
                a9_1 += x9 * d1
            x10 = _ld32(xb + i - 2) * m0
            a10_0 += x10 * d0
            if OT > 1:
                a10_1 += x10 * d1
            x11 = _ld32(xb + i - 1) * m1
            a11_0 += x11 * d0
            if OT > 1:
                a11_1 += x11 * d1
            x12 = _ld32(xb + i)
            a12_0 += x12 * d0
            if OT > 1:
                a12_1 += x12 * d1
            x13 = _ld32(xb + i + 1) * m3
            a13_0 += x13 * d0
            if OT > 1:
                a13_1 += x13 * d1
            x14 = _ld32(xb + i + 2) * m4
            a14_0 += x14 * d0
            if OT > 1:
                a14_1 += x14 * d1
            x15 = _ld32(xb + i + 1 * IW - 2) * (r3 * m0)
            a15_0 += x15 * d0
            if OT > 1:
                a15_1 += x15 * d1
            x16 = _ld32(xb + i + 1 * IW - 1) * (r3 * m1)
            a16_0 += x16 * d0
            if OT > 1:
                a16_1 += x16 * d1
            x17 = _ld32(xb + i + 1 * IW) * r3
            a17_0 += x17 * d0
            if OT > 1:
                a17_1 += x17 * d1
            x18 = _ld32(xb + i + 1 * IW + 1) * (r3 * m3)
            a18_0 += x18 * d0
            if OT > 1:
                a18_1 += x18 * d1
            x19 = _ld32(xb + i + 1 * IW + 2) * (r3 * m4)
            a19_0 += x19 * d0
            if OT > 1:
                a19_1 += x19 * d1
            x20 = _ld32(xb + i + 2 * IW - 2) * (r4 * m0)
            a20_0 += x20 * d0
            if OT > 1:
                a20_1 += x20 * d1
            x21 = _ld32(xb + i + 2 * IW - 1) * (r4 * m1)
            a21_0 += x21 * d0
            if OT > 1:
                a21_1 += x21 * d1
            x22 = _ld32(xb + i + 2 * IW) * r4
            a22_0 += x22 * d0
            if OT > 1:
                a22_1 += x22 * d1
            x23 = _ld32(xb + i + 2 * IW + 1) * (r4 * m3)
            a23_0 += x23 * d0
            if OT > 1:
                a23_1 += x23 * d1
            x24 = _ld32(xb + i + 2 * IW + 2) * (r4 * m4)
            a24_0 += x24 * d0
            if OT > 1:
                a24_1 += x24 * d1
    o0 = OUT + ((g * OG + ob * OT) * IC + ci) * 25
    tl.store(o0 + 0, tl.sum(a0_0, 0))
    tl.store(o0 + 1, tl.sum(a1_0, 0))
    tl.store(o0 + 2, tl.sum(a2_0, 0))
    tl.store(o0 + 3, tl.sum(a3_0, 0))
    tl.store(o0 + 4, tl.sum(a4_0, 0))
    tl.store(o0 + 5, tl.sum(a5_0, 0))
    tl.store(o0 + 6, tl.sum(a6_0, 0))
    tl.store(o0 + 7, tl.sum(a7_0, 0))
    tl.store(o0 + 8, tl.sum(a8_0, 0))
    tl.store(o0 + 9, tl.sum(a9_0, 0))
    tl.store(o0 + 10, tl.sum(a10_0, 0))
    tl.store(o0 + 11, tl.sum(a11_0, 0))
    tl.store(o0 + 12, tl.sum(a12_0, 0))
    tl.store(o0 + 13, tl.sum(a13_0, 0))
    tl.store(o0 + 14, tl.sum(a14_0, 0))
    tl.store(o0 + 15, tl.sum(a15_0, 0))
    tl.store(o0 + 16, tl.sum(a16_0, 0))
    tl.store(o0 + 17, tl.sum(a17_0, 0))
    tl.store(o0 + 18, tl.sum(a18_0, 0))
    tl.store(o0 + 19, tl.sum(a19_0, 0))
    tl.store(o0 + 20, tl.sum(a20_0, 0))
    tl.store(o0 + 21, tl.sum(a21_0, 0))
    tl.store(o0 + 22, tl.sum(a22_0, 0))
    tl.store(o0 + 23, tl.sum(a23_0, 0))
    tl.store(o0 + 24, tl.sum(a24_0, 0))
    if OT > 1:
        o1 = o0 + IC * 25
        tl.store(o1 + 0, tl.sum(a0_1, 0))
        tl.store(o1 + 1, tl.sum(a1_1, 0))
        tl.store(o1 + 2, tl.sum(a2_1, 0))
        tl.store(o1 + 3, tl.sum(a3_1, 0))
        tl.store(o1 + 4, tl.sum(a4_1, 0))
        tl.store(o1 + 5, tl.sum(a5_1, 0))
        tl.store(o1 + 6, tl.sum(a6_1, 0))
        tl.store(o1 + 7, tl.sum(a7_1, 0))
        tl.store(o1 + 8, tl.sum(a8_1, 0))
        tl.store(o1 + 9, tl.sum(a9_1, 0))
        tl.store(o1 + 10, tl.sum(a10_1, 0))
        tl.store(o1 + 11, tl.sum(a11_1, 0))
        tl.store(o1 + 12, tl.sum(a12_1, 0))
        tl.store(o1 + 13, tl.sum(a13_1, 0))
        tl.store(o1 + 14, tl.sum(a14_1, 0))
        tl.store(o1 + 15, tl.sum(a15_1, 0))
        tl.store(o1 + 16, tl.sum(a16_1, 0))
        tl.store(o1 + 17, tl.sum(a17_1, 0))
        tl.store(o1 + 18, tl.sum(a18_1, 0))
        tl.store(o1 + 19, tl.sum(a19_1, 0))
        tl.store(o1 + 20, tl.sum(a20_1, 0))
        tl.store(o1 + 21, tl.sum(a21_1, 0))
        tl.store(o1 + 22, tl.sum(a22_1, 0))
        tl.store(o1 + 23, tl.sum(a23_1, 0))
        tl.store(o1 + 24, tl.sum(a24_1, 0))


def dw_direct5_applies(og, ih, iw, kh, kw, ph, pw, pdt):
    """wave199: the tensor-direct 5x5 dW covers this call?

    Plane >= 400 px: at 256 px the direct arm loses 5% (0.83 -> 0.87 ms) while
    20x20 is already 1.28x and 24x24 1.53x, so the floor sits between them.
    16-bit planes wait for 1024 px, the same conservative break-even the 3x3
    direct route took in wave198.  Any og: the core runs OT=2 on an f32 plane
    when og is even (wave200) and OT=1 otherwise.
    """
    p = ih * iw
    return (kh == 5 and kw == 5 and ph == 2 and pw == 2 and p >= 400
            and (pdt is torch.float32 or p >= 1024))


def _dw_direct5_launch(xc, dy, pdt, in_n, groups, og, ic, ih, iw):
    """Run one wave199 direct 5x5 dW; returns an f32 (g*og, ic*25).

    Same guarded two-plane buffer as _dw_direct_launch: HEAD/TAIL are 64-element
    multiples, head long enough for the two-row backward tap (2*IW+2) and tail
    long enough for a chunk of tail lanes plus that tap.
    """
    p = ih * iw
    n = in_n
    gn = n * groups
    npx = gn * ic * p
    npy = gn * og * p
    # wave199: 64 f32 lanes / 128 16-bit lanes - a 16-bit CHUNK of 64 moves only
    # 128 B per load and measured 85 ms (vs 12.6) at (8,32,32) f16.
    chunk = int(os.environ.get(
        "FLAGGEMS_SPACEMIT_CONV_DW5_CHUNK",
        "64" if pdt is torch.float32 else "128"))
    nw = int(os.environ.get("FLAGGEMS_SPACEMIT_CONV_DW5_WARPS", "1"))
    # wave200: two output channels per program share the 25 x taps, the same
    # OT trade wave198's 3x3 core made.  f32 only - at 16-bit the OT=2 core
    # measured 0.92-0.93x (chunk 128, 50 accumulators pressure the register
    # file), so a 16-bit plane keeps the OT=1 core.  An odd og keeps OT=1.
    ot = 2 if (og % 2 == 0 and pdt is torch.float32
               and os.environ.get("FLAGGEMS_SPACEMIT_CONV_DW5_OT", "1") != "0") \
        else 1
    head = (2 * iw + 2 + 63) // 64 * 64
    tail = (chunk + 2 * iw + 2 + 63) // 64 * 64
    buf = _dw_workspace(head, npx, tail, npy, pdt, xc.device)
    if buf is None:
        buf = torch.zeros(head + npx + tail + npy + tail, dtype=pdt,
                          device=xc.device)
    od = head + npx + tail
    buf[head:head + npx].copy_(xc.reshape(-1))
    buf[od:od + npy].copy_(dy.reshape(-1))
    with torch_device_fn.device(xc.device):
        out = torch.empty((groups * og, ic * 25), dtype=torch.float32,
                          device=xc.device)
        _dw_direct5_kernel[(groups, (og // ot) * ic)](
            buf[od:], buf[head:], out, G=groups, OG=og, IC=ic, OT=ot, P=p, IW=iw,
            CHUNK=chunk, N=n, POW2W=(iw & (iw - 1)) == 0,
            TAIL=(p % chunk) != 0, num_warps=nw)
    return out


def dw_direct_applies(og, ih, iw, kh, kw, ph, pw, pdt):
    """wave198: the tensor-direct 3x3 dW covers this call?

    Even og only (the OT=2/OT=4 cores; an odd og would need OT=1, which this
    route has no kernel for), plane >= 256 px, and for a 16-bit plane at least
    1024 px: at (8,28,28) cg8 og8 the f16 arm measures a tie with the plane
    path (15.4 vs 15.5) while every f32 cell and every larger f16 cell wins,
    so the small f16 planes stay where they are.
    """
    p = ih * iw
    return (kh == 3 and kw == 3 and ph == 1 and pw == 1 and og % 2 == 0
            and p >= 256 and (pdt is torch.float32 or p >= 1024))


_DW_WS = {}


def _dw_workspace(head, npx, tail, npy, dtype, device):
    """Cached dW plane buffer (wave198).

    Keyed by the whole layout, not by size: the guard regions must sit at this
    shape's offsets, and a buffer reused from a layout with a different head or
    tail would hand the kernel stale interior values where it expects zeros.
    The guards are zeroed once at allocation and never written again - the two
    copies only fill the plane runs - so a hit costs nothing.  Four entries,
    oldest first.
    """
    key = (head, npx, tail, npy, dtype)
    ws = _DW_WS.get(key)
    if ws is not None:
        return ws
    total = head + npx + tail + npy + tail
    if total * 4 > (32 << 20):
        return None            # too big to keep resident; the caller zeroes it
    if len(_DW_WS) >= 4:
        _DW_WS.pop(next(iter(_DW_WS)))
    ws = torch.zeros(total, dtype=dtype, device=device)
    _DW_WS[key] = ws
    return ws


def _dw_direct_launch(xc, dy, pdt, in_n, groups, og, ic, ih, iw):
    """Run one wave198 direct dW; returns an f32 (g*og, ic*9), or None.

    The two plane sets are laid out back to back in one buffer:

        [ HEAD ][ x planes: n*g*ic * P ][ TAIL ][ dY planes: n*g*og * P ][ TAIL ]

    HEAD/TAIL are multiples of 64 elements so every plane base and every chunk
    store is 256-byte aligned, and the tail is long enough for the tail-lane
    reads (CHUNK - 1) plus the furthest tap (+IW + 1).  The buffer is cached
    per layout (_dw_workspace), so only the first call pays the zeroing.

    The copies go through aten's same-dtype ``copy_``: it is a memcpy on this
    stack (0.45 ms for 3.2 MB inside use_gems, 0.18 outside) while the flat
    Triton copy of the same run measured 0.7 GB/s - its only grid shape for one
    run is (1, nblocks) and this backend serialises that axis, and its tail
    clamp feeds a scalar minimum into the addptr, which drops the vector form.
    """
    p = ih * iw
    n = in_n
    gn = n * groups
    nx = gn * ic
    ny = gn * og
    npx = nx * p
    npy = ny * p
    chunk = 64 if pdt is torch.float32 else 128
    head = (iw + 2 + 63) // 64 * 64
    tail = (chunk + iw + 2 + 63) // 64 * 64
    ot = 4 if og % 4 == 0 else 2
    buf = _dw_workspace(head, npx, tail, npy, pdt, xc.device)
    if buf is None:
        buf = torch.zeros(head + npx + tail + npy + tail, dtype=pdt,
                          device=xc.device)
    od = head + npx + tail
    buf[head:head + npx].copy_(xc.reshape(-1))
    buf[od:od + npy].copy_(dy.reshape(-1))
    with torch_device_fn.device(xc.device):
        out = torch.empty((groups * og, ic * 9), dtype=torch.float32,
                          device=xc.device)
        _dw_direct_kernel[(groups, (og // ot) * ic)](
            buf[od:], buf[head:], out, G=groups, OG=og, IC=ic, OT=ot, P=p,
            IW=iw, CHUNK=chunk, N=n, POW2W=(iw & (iw - 1)) == 0,
            TAIL=(p % chunk) != 0, num_warps=1)
    return out


_DW_PLANES = {}


def _dw_planes(nx, ny, lqx, w2, ih, iw, kh, ph, pw, pdt, device):
    """wave206: the two dW planes, zeroed once per layout and then reused.

    The copies rewrite every plane's interior; the row/column guards and the
    slack after the last chunk are written by nobody, so they only have to be
    zero the first time.  Keyed on the whole layout - a buffer whose strides
    match but whose row width does not would hand the kernel stale values
    where it expects zeros (the same reason _dw_workspace keys on the layout).
    Returns (xp, dyp, fresh); fresh asks the caller to fill both.
    """
    key = (nx, ny, lqx, w2, ih, iw, kh, ph, pw, pdt, str(device))
    ws = _DW_PLANES.get(key)
    if ws is not None:
        return ws[0], ws[1], False
    total = (nx + ny) * lqx
    if total * (2 if pdt is not torch.float32 else 4) > (32 << 20):
        return (torch.empty((nx, lqx), dtype=pdt, device=device),
                torch.empty((ny, lqx), dtype=pdt, device=device), True)
    if len(_DW_PLANES) >= 4:
        _DW_PLANES.pop(next(iter(_DW_PLANES)))
    xp = torch.zeros((nx, lqx), dtype=pdt, device=device)
    dyp = torch.zeros((ny, lqx), dtype=pdt, device=device)
    _DW_PLANES[key] = (xp, dyp)
    return xp, dyp, True


def dw_flat_applies(kh, kw, stride, padding, dilation, dtype, nbytes):
    """Whether the flat-tap dW route covers this call (wave192/205/208).

    Square 3x3 / 5x5 stride-1 with any pad from 0 to the centre (wave205 used
    to require the centred pad), any dilation-free geometry, and the two
    padded planes under the 256 MB bound the unfold path also uses.  wave208:
    3x5 and 5x3 are admitted too - they run the 5x5 kernels on a padded
    geometry (see dw_flat_taps), which is still twice the unfold path.
    """
    return (
        kh in (3, 5)
        and kw in (3, 5)
        and stride == (1, 1)
        and 0 <= padding[0] <= (kh - 1) // 2
        and 0 <= padding[1] <= (kw - 1) // 2
        and dilation == (1, 1)
        and dtype in (torch.float32, torch.float16, torch.bfloat16)
        and nbytes <= (256 << 20)
    )


def dw_flat_taps(x, out_grad, in_n, ic, ih, iw, kh, kw, ph, pw, groups):
    """dW of a stride-1 grouped conv straight from padded planes.

    wave192 established the layout: x and out_grad are copied once into planes
    of width W2 = IW + 2*PW (whole plane zeroed first), so every tap of the
    weight gradient is one constant flat offset and no load needs a mask.

        dW[oc, ci, ky, kx] = sum_{n, q} DY[n, oc, q] * XP[n, ci, q + off]

    wave205: the layout carries the row pad in ROFF/TB and the column pad in
    the tap offsets (kx - PW), so any pad from 0 to (k-1)//2 runs the same
    kernels; only the column offsets used to be literals for the centred pad.

    wave193 fixes the two places that layout was leaving on the table:

    * the plane copy divided every lane by IW to recover the row.  The
      spacemit PtrAnalysis refuses to rewrite an addptr fed by arith.divsi
      ("pointer is not replaced with tts.make_tptr"), so that store ran
      scalarised: 9.0 ms at 28x28, 22.1 ms at 56x56.  The div-free (RB,BW)
      tile in _dw_plane_copy2d_kernel does the same copy in 3.6 / 11.8 ms.
    * one program per (group, output channel, input channel) re-read the nine
      x taps for every output channel.  Folding OG_OT output channels into one
      program shares those loads: per 128-lane block a group goes from
      og*(1+9) = 40 lanes to 4+9 = 13, and the 3x3 core goes 7.3 -> 5.6 ms at
      (8,64,32,32), 14.2 -> 10.2 at (8,128,28,28), 19.0 -> 16.2 at
      (8,64,56,56).  CHUNK 128 with one warp measured best in wave193; 256
      leaves two lanes per thread and gives up 5-17%.  wave209 runs an f32
      plane at 64 lanes and a 16-bit plane at 128 (numbers in the chunk block).

    kk == 25 (5x5, pad 2) takes _dw_flat5_kernel: 52.9 -> 20.8 ms at
    (8,64,32,32) and 224 -> 30.6 at (4,64,64,64) against unfold + bmm.

    wave194: with an f16 input the two planes are f16 as well (the copy and
    the nine tap re-reads are what the route is bound by), while every load is
    widened to f32 and every accumulator, the multiply and the output stay
    f32.  Against the f16 unfold path, same process, min of 3: 19.6 -> 6.1 ms
    at (8,64,32,32), 52.7 -> 11.9 at (4,64,64,64), 55.0 -> 8.7 at
    (8,128,28,28), 230.7 -> 23.2 for 5x5 at 64x64.  bf16 keeps f32 planes:
    spine-opt aborts (exit 134) widening a bf16 load inside this core (the
    same wheel limitation wave65 recorded), and the f32 plane still measures
    19.5 -> 12.2 ms at (8,64,32,32) and 229.2 -> 37.3 for 5x5 at 64x64.
    """
    if kh != kw:
        # wave208: a 3x5 is a 5x5 with one zero row above and below and the
        # row pad one larger (the same for the columns of a 5x3).  The layout
        # depends only on (k, pad), so the square kernels run unchanged on the
        # padded geometry and the real 15 taps slice back out; the two extra
        # taps read the plane's zero head and are dropped here.
        kh2 = kw2 = 5
        ph2 = ph + (1 if kh == 3 else 0)
        pw2 = pw + (1 if kw == 3 else 0)
        out = dw_flat_taps(x, out_grad, in_n, ic, ih, iw, kh2, kw2, ph2, pw2,
                           groups)
        out = out.reshape(-1, ic, 5, 5)
        out = out[:, :, 1:4, :] if kh == 3 else out[:, :, :, 1:4]
        return out.reshape(-1, ic * kh * kw)
    og = out_grad.shape[1] // groups
    oh = out_grad.shape[2]
    ow = out_grad.shape[3]
    xc = x if x.is_contiguous() else x.contiguous()
    dy = out_grad if out_grad.is_contiguous() else out_grad.contiguous()
    # wave194: the planes follow the input dtype.  A 16-bit plane halves the
    # two copies the route is bound by and halves the nine tap re-reads, while
    # the multiply and every accumulator stay f32 (wave123: f16 accumulation
    # misses the f64 truth by up to 3.7e-4).  f16 only: spine-opt aborts
    # (exit 134) on a bf16 load widened into this core, the same wheel
    # limitation wave65 recorded for every bf16 vendor path, so bf16 keeps
    # f32 planes and pays one fast cast instead.  Mixed dtypes fall back to
    # f32 planes so one kernel never sees two element types.
    pdt = torch.float32
    if xc.dtype is torch.float16 and dy.dtype is torch.float16:
        pdt = torch.float16
    odt = xc.dtype
    if pdt is torch.float32:
        xc = _fast_cast(xc, torch.float32)
        dy = _fast_cast(dy, torch.float32)
    kk = kh * kw
    # wave198: a 3x3 with an even number of output channels per group reads the
    # two tensors themselves (see _dw_direct_kernel) - no plane fill, no plane
    # copy, and the loop covers IH*IW elements instead of the padded plane.
    # Odd og keeps the plane path (its OT=1 core is untested on this route) and
    # k5 keeps _dw_flat5_kernel.
    if (dw_direct_applies(og, ih, iw, kh, kw, ph, pw, pdt)
            and os.environ.get("FLAGGEMS_SPACEMIT_CONV_WGRAD_DIRECT", "1")
            != "0"):
        od = _dw_direct_launch(xc, dy, pdt, in_n, groups, og, ic, ih, iw)
        if od is not None:
            return od.to(odt).reshape(groups * og, ic, kh, kw)
    # wave199: the 25-tap core takes the same direct route; k5 used to keep
    # _dw_flat5_kernel and its two padded planes.
    if (dw_direct5_applies(og, ih, iw, kh, kw, ph, pw, pdt)
            and os.environ.get("FLAGGEMS_SPACEMIT_CONV_WGRAD_DIRECT5", "1")
            != "0"):
        od = _dw_direct5_launch(xc, dy, pdt, in_n, groups, og, ic, ih, iw)
        if od is not None:
            return od.to(odt).reshape(groups * og, ic, kh, kw)
    w2 = iw + 2 * pw
    # wave209: the chunk is a lane count, not part of the layout - it only
    # splits the flat plane loop.  Measured core times (same data, min of 9):
    #   f32: k5 56x56 99.5 -> 48.9 at 64 lanes (25 accumulators spill at 256);
    #   k5 34x34 18.1 -> 12.5; 3x3 ot4 56x56 21.8 -> 19.3, 40x40 5.95 -> 5.14,
    #   34x34 4.69 -> 4.34, 32x32 7.64 -> 7.56, 28x28 7.61 -> 7.30, og12 11.8
    #   -> 10.8, og2 1.08 -> 0.97, og3 1.80 -> 1.67.
    #   16-bit planes lose badly at 64 (3x3 56x56 12.9 -> 25.2, k5 34x34 11.6
    #   -> 68.0, og2 0.77 -> 1.54) and keep 128, which also takes the k5 f16
    #   core 46.1 (256) -> 38.1 at 56x56.  FLAGGEMS_SPACEMIT_CONV_DW_CHUNK
    #   pins a value for A/B.
    chunk = 64 if pdt is torch.float32 else 128
    ck = os.environ.get("FLAGGEMS_SPACEMIT_CONV_DW_CHUNK")
    if ck:
        chunk = int(ck)
    if kk == 25:
        kernel, ot = _dw_flat5_kernel, 1
    elif og % 4 == 0:
        kernel, ot = _dw_flat3_ot4_kernel, 4
    elif og % 2 == 0:
        kernel, ot = _dw_flat3_ot2_kernel, 2
    else:
        kernel, ot = _dw_flat3_kernel, 1
    lq = triton.cdiv((ih + 2 * ph) * w2, chunk) * chunk
    # wave206: round the channel stride to 32 elements.  lq + kh*w2 + 64 is
    # 3694 f32 at k3 pad1 56x56 - 8 mod 16 bytes - so every plane base lands
    # off a 16-byte boundary and the 9-tap core loses its f32 vector form:
    # 32.0 -> 26.3 ms.  Pad 0 lands on 0 mod 16 already, so the rounding is
    # free there; it only ever adds up to 31 lanes per plane of slack.
    # FLAGGEMS_SPACEMIT_CONV_DW_PLANE=0 restores the wave205 copy plumbing.
    new_planes = os.environ.get(
        "FLAGGEMS_SPACEMIT_CONV_DW_PLANE", "1") != "0"
    lqx = (lq + kh * w2 + 64 + 31) // 32 * 32 if new_planes \
        else lq + kh * w2 + 64
    gn = in_n * groups
    bw = triton.next_power_of_2(iw)
    if new_planes:
        xp, dyp, fresh = _dw_planes(gn * ic, gn * og, lqx, w2, ih, iw, kh,
                                    ph, pw, pdt, x.device)
        # one row-block of 64 per plane: the tile store is masked in the
        # columns, so its cost is per-program overhead, not bandwidth - the
        # two copies at 56x56 go 4.4/4.5 (RB=32) -> 2.9/2.7 ms (RB=64).
        rb = 64
    else:
        xp = torch.empty((gn * ic, lqx), dtype=pdt, device=x.device)
        dyp = torch.empty((gn * og, lqx), dtype=pdt, device=x.device)
        fresh = True
        rb = 32 if bw <= 64 else 16
    cpw = 8 if bw <= 32 else 4
    with torch_device_fn.device(x.device):
        if fresh:
            _fill_scalar_kernel[(triton.cdiv(xp.numel(), 8192),)](
                xp, xp.numel(), 0.0, BLOCK=8192)
            _fill_scalar_kernel[(triton.cdiv(dyp.numel(), 8192),)](
                dyp, dyp.numel(), 0.0, BLOCK=8192)
        if w2 == iw and new_planes:
            # wave206: pad 0 keeps the input row width, so the plane copy is
            # one contiguous run of P per plane instead of a 2-D tile.
            _plane_flat_copy_kernel[(gn * ic, triton.cdiv(ih * iw, 4096))](
                xc, xp, NOFF=(kh - 1 + ph) * w2, DROW=lqx, N=ih * iw,
                BLOCK=4096)
        else:
            _dw_plane_copy2d_kernel[(gn * ic, triton.cdiv(ih, rb))](
                xc, xp, IH=ih, IW=iw, W2=w2, COLP=pw, ROFF=kh - 1 + ph,
                DROW=lqx, RB=rb, BW=bw, num_warps=cpw)
        if oh == ih and ow == iw:
            _dw_plane_copy2d_kernel[(gn * og, triton.cdiv(ih, rb))](
                dy, dyp, IH=ih, IW=iw, W2=w2, COLP=pw, ROFF=ph,
                DROW=lqx, RB=rb, BW=bw, num_warps=cpw)
        else:
            # wave205: dY is a sub-rectangle of the input plane (pad below the
            # centre), so its source row stride is OW, not IW.
            _dw_plane_copy2d_sub_kernel[(gn * og, triton.cdiv(oh, rb))](
                dy, dyp, OH=oh, OW=ow, W2=w2, COLP=pw, ROFF=ph,
                DROW=lqx, RB=rb, BW=bw, num_warps=cpw)
    out = torch.empty((groups * og, ic * kk), dtype=torch.float32,
                      device=x.device)
    with torch_device_fn.device(x.device):
        kernel[(groups, (og // ot) * ic)](
            dyp, xp, out, G=groups, OG=og, IC=ic, W2=w2, CHUNK=chunk, LQ=lq,
            TB=(kh - 1 - ph) * w2, LQX=lqx, N=in_n, PW=pw, num_warps=1)
    return out.to(odt).reshape(groups * og, ic, kh, kw)


# dX of a grouped conv straight from dY, with no patch matrix and no fold
# (wave188).
#
# The fold path writes cols (n, g*KK, L) - 18.9 MB at (8,64,32,32) g16 oc64 -
# and reads it back: 15.1 ms for the bmm plus 9.0 ms for F.fold, and both are
# dispatch-bound (the bmm moves 4 KB per program).  This kernel instead gathers
# dY per tap into dX: 2 MB written instead of 19 MB written + 19 MB read.
#
# The gather stays affine because dY is copied once into a halo layout: every
# row keeps (KW-1)*DW zero guard columns and the channel has a (KH-1)*DH zero
# rows of prefix, so a tap is a constant flat offset
#
#     dX[c, r, w] = sum_{ky,kx,o} W[o, c, ky, kx] * DY[o, r*W2 + w + off(ky,kx)]
#
# and no load needs a mask or a per-lane division.  The SAME block computes all
# IC channels of the group, so the 36 dY loads are shared (a per-channel
# program would read four times as much and is slower at every geometry).
#
# Rows per program is picked so that ICP*RB*BW stays near 2048 lanes: 4096
# spills (RB32 measured 3.4x slower than RB16 at (8,64,32,32)).
@libentry()
@triton.jit
def _dx_direct_kernel(
    DY, W, DX,
    G: tl.constexpr, OG: tl.constexpr, IC: tl.constexpr, ICP: tl.constexpr,
    IH: tl.constexpr, IW: tl.constexpr, W2: tl.constexpr, LS: tl.constexpr,
    OFF0: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
    DH: tl.constexpr, DW: tl.constexpr, RB: tl.constexpr, BW: tl.constexpr,
):
    ng = tl.program_id(0)
    g = ng % G
    r0 = tl.program_id(1) * RB
    icr1 = tl.arange(0, ICP)
    icm = icr1 < IC
    r = (r0 + tl.arange(0, RB))[:, None]
    c = tl.arange(0, BW)[None, :]
    lin = r * W2 + c
    dbase = DY + ng * OG * LS
    acc = tl.zeros((ICP, RB, BW), tl.float32)
    for ky in tl.static_range(KH):
        for kx in tl.static_range(KW):
            off = OFF0 - ky * DH * W2 - kx * DW
            for o in range(OG):
                dv = tl.load(dbase + o * LS + lin + off).to(tl.float32)
                wv = tl.load(W + ((g * OG + o) * IC + icr1) * (KH * KW)
                             + ky * KW + kx, mask=icm, other=0.0).to(tl.float32)
                acc += wv[:, None, None] * dv[None, :, :]
    tl.store(DX + ng * IC * (IH * IW) + icr1[:, None, None] * (IH * IW)
             + (r * IW + c)[None, :, :],
             acc.to(DX.type.element_ty),
             mask=icm[:, None, None] & (r[None, :, :] < IH)
             & (c[None, :, :] < IW))


@libentry()
@triton.jit
def _dx_halo_copy_kernel(
    DY, DYP,
    PT: tl.constexpr, PL: tl.constexpr, IH: tl.constexpr, IW: tl.constexpr,
    W2: tl.constexpr, LS: tl.constexpr, RB: tl.constexpr, BW: tl.constexpr,
    EXACT: tl.constexpr,
):
    """Copy dY rows into the halo layout (the caller zeroed the buffer)."""
    pid = tl.program_id(0)
    r0 = tl.program_id(1) * RB
    r = (r0 + tl.arange(0, RB))[:, None]
    c = tl.arange(0, BW)[None, :]
    if EXACT:
        v = tl.load(DY + pid * IH * IW + r * IW + c)
        tl.store(DYP + pid * LS + (PT + r) * W2 + PL + c, v)
    else:
        m = (r < IH) & (c < IW)
        v = tl.load(DY + pid * IH * IW + r * IW + c, mask=m, other=0.0)
        tl.store(DYP + pid * LS + (PT + r) * W2 + PL + c, v, mask=m)


@triton.jit
def _flat_copy_kernel(
    DST, SRC,
    DN: tl.constexpr, SN: tl.constexpr, DOFF: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Copy every contiguous SN-element plane of SRC into a DN-strided slot.

    The halo copy above is a (RB, BW) 2-D tile; the same multi-dimensional load
    path that caps the tap kernels also caps it at 1.3 GB/s, while this flat
    form moves 4-6 GB/s.

    wave196: SN no longer has to be a multiple of BLOCK - when it is not, the
    last block starts at SN-BLOCK and rewrites the overlap instead of masking
    a load (a masked 1-D run scalarises on this backend).
    """
    p = tl.program_id(0)
    base = tl.program_id(1) * BLOCK
    if SN % BLOCK != 0:
        base = tl.minimum(base, SN - BLOCK)
    i = base + tl.arange(0, BLOCK)
    v = tl.load(SRC + p * SN + i)
    tl.store(DST + p * DN + DOFF + i, v)


@triton.jit
def _dx_sub_copy_kernel(
    DY, DST, DOFF,
    OH: tl.constexpr, OW: tl.constexpr, IW: tl.constexpr,
    LS: tl.constexpr, RB: tl.constexpr, BW: tl.constexpr,
):
    """Embed each OH x OW dY plane at the top-left of an IH x IW zero plane.

    wave205: with pad below the centre the output plane is a sub-rectangle of
    the input plane, so the flat dX kernel (which indexes the *input* plane
    with the input row stride) needs dY laid out on that plane.  The buffer is
    zeroed once per shape and only the OH x OW corner is rewritten per call, so
    rows OH..IH-1 and columns OW..IW-1 stay zero and the kernel's row/column
    masks, which are written against IH/IW, stay exact.
    """
    pid = tl.program_id(0)
    r = tl.program_id(1) * RB + tl.arange(0, RB)
    c = tl.arange(0, BW)
    m = (r < OH)[:, None] & (c < OW)[None, :]
    v = tl.load(DY + pid * (OH * OW) + r[:, None] * OW + c[None, :],
                mask=m, other=0.0)
    tl.store(DST + DOFF + pid * LS + r[:, None] * IW + c[None, :], v, mask=m)


# wave191: dX as flat 1-D taps with one accumulator per input channel.
#
# wave190 measured what this backend can stream: a pure 1-D contiguous block
# reaches 16-17 GB/s at BLOCK >= 2048, while the broadcast form
# `acc += wv[:, None, None] * dv[None, :, :]` used by _dx_direct above runs at
# 0.4-0.7 GB/s whatever the block shape.  So one program owns IC named 1-D
# accumulators over a flat chunk of its output plane, every tap is ONE constant
# flat offset into a plane padded by whole rows only (no column guard), and
# each (o, ic, tap) weight is a scalar load.
#
# Without a column guard the kx != PW taps read into the neighbouring row's
# edge pixels.  Those lanes are zeroed by multiplying the loaded vector by a
# precomputed 0/1 float mask: a VALUE op, so the pointer expression stays a
# plain flat offset and the load still vectorises.  Measured at
# (8,64,32,32) g16 oc64: 16.8 -> 4.6 ms; `tl.where` on the same mask costs
# 7.3 ms (the select blocks the fma fusion, the multiply does not).  The
# multiply turns a NaN/inf in the neighbouring row into NaN here, which cannot
# spread anywhere the source plane was not already NaN.
#
# Chunk size is a cache decision, not a block-size one: the plane slice is
# re-read KH*KW*OG times, so a chunk of 512 floats (2 KB) stays in L1 and
# measures 7.2 ms at 32x32 against 15.2 for the whole 1024-element plane.
#
# wave196: the wave191 kernel needed IH*IW and IW to be powers of two (the
# column came from `idx & (IW-1)`) and named exactly four accumulators, which
# left every 28x28 and 56x56 plane on the block kernel (28.9 / 26.2 ms against
# 4.6 at 32x32).  Three changes make the same layout cover them:
#   * the column is `idx % IW` on a non-pow2 width (a value op - the pointer
#     expression stays `idx + constant`), `idx & (IW-1)` otherwise;
#   * the tail of a plane that CHUNK does not divide is covered by starting the
#     last block at P-CHUNK, so no lane needs a mask (scalar `min`);
#   * accumulators up to eight behind IC constexpr guards.
# Same process, min of 4, bitwise equal to the block kernel everywhere:
# (8,128,28,28) g16 oc128 k3 f32 53.8 -> 15.7 (3.4x), f16 56.6 -> 14.4 (3.9x);
# (4,64,56,56) g16 oc64 k3 26.1 -> 8.0 (3.3x); (8,64,28,28) 15.0 -> 6.9
# (2.2x).  The pow2 IC=4 cells tie the old kernel (32x32 4.52 -> 4.62, 64x64
# 7.86 -> 7.93), so this one kernel replaces it.
@triton.jit
def _dx_flatn_kernel(
    DY, W, DX,
    G: tl.constexpr, OG: tl.constexpr, IC: tl.constexpr,
    P: tl.constexpr, IW: tl.constexpr, LS: tl.constexpr,
    PT: tl.constexpr, PH: tl.constexpr, PW: tl.constexpr,
    KH: tl.constexpr, KW: tl.constexpr, CHUNK: tl.constexpr,
    POW2W: tl.constexpr,
):
    ng = tl.program_id(0)
    g = ng % G
    KK: tl.constexpr = KH * KW
    base = tl.program_id(1) * CHUNK
    if P % CHUNK != 0:
        base = tl.minimum(base, P - CHUNK)
    idx = base + tl.arange(0, CHUNK)
    if POW2W:
        c = idx & (IW - 1)
    else:
        c = idx % IW
    dbase = DY + ng * OG * LS
    a0 = tl.zeros((CHUNK,), tl.float32)
    if IC > 1:
        a1 = tl.zeros((CHUNK,), tl.float32)
    if IC > 2:
        a2 = tl.zeros((CHUNK,), tl.float32)
        a3 = tl.zeros((CHUNK,), tl.float32)
    if IC > 4:
        a4 = tl.zeros((CHUNK,), tl.float32)
        a5 = tl.zeros((CHUNK,), tl.float32)
        a6 = tl.zeros((CHUNK,), tl.float32)
        a7 = tl.zeros((CHUNK,), tl.float32)
    for ky in tl.static_range(KH):
        for kx in tl.static_range(KW):
            off = (PT + PH - ky) * IW + (PW - kx)
            if kx != PW:
                mf = c >= 0
                if kx > PW:
                    mf = c >= (kx - PW)
                elif kx < PW:
                    mf = c < IW - (PW - kx)
                mfv = mf.to(tl.float32)
            for o in range(OG):
                dv = tl.load(dbase + o * LS + idx + off).to(tl.float32)
                if kx != PW:
                    dv = dv * mfv
                wb = W + ((g * OG + o) * IC) * KK + ky * KW + kx
                a0 += tl.load(wb).to(tl.float32) * dv
                if IC > 1:
                    a1 += tl.load(wb + KK).to(tl.float32) * dv
                if IC > 2:
                    a2 += tl.load(wb + 2 * KK).to(tl.float32) * dv
                    a3 += tl.load(wb + 3 * KK).to(tl.float32) * dv
                if IC > 4:
                    a4 += tl.load(wb + 4 * KK).to(tl.float32) * dv
                    a5 += tl.load(wb + 5 * KK).to(tl.float32) * dv
                    a6 += tl.load(wb + 6 * KK).to(tl.float32) * dv
                    a7 += tl.load(wb + 7 * KK).to(tl.float32) * dv
    db = DX + ng * IC * P
    tl.store(db + idx, a0)
    if IC > 1:
        tl.store(db + P + idx, a1)
    if IC > 2:
        tl.store(db + 2 * P + idx, a2)
        tl.store(db + 3 * P + idx, a3)
    if IC > 4:
        tl.store(db + 4 * P + idx, a4)
        tl.store(db + 5 * P + idx, a5)
        tl.store(db + 6 * P + idx, a6)
        tl.store(db + 7 * P + idx, a7)


# wave201: the halo plane above costs a zero fill of (PT+IH+KH) rows plus a
# per-plane copy; at 28x28-64x64 that copy alone is 2.8-3.2 ms of a 6.7-9.4 ms
# route because it runs as one 2-D-tiled program per (plane, block).  Same
# taps, read straight off ONE contiguous copy of the whole dY stack that has
# GUARD zero elements at each end.  A tap offset that leaves its plane lands
# on the neighbouring plane's real values (in bounds, finite) or on the guard,
# and every out-of-plane lane is zeroed by a row *value* mask - the same trick
# the column guard already uses - so no load is masked and every pointer stays
# `base + idx + constant`.  Bitwise equal to the halo kernel at every cell
# (CHUNK only splits the output plane, it never reorders a tap sum).
#
# Measured (isolated buffers, min of 4): 56x56 5.59 -> 5.00 kernel and
# 3.66 -> 0.28 copy, 64x64 5.67 -> 4.72 and 3.54 -> 0.31, 28x28 3.39 -> 3.14
# and 2.91 -> 0.17, 32x32 3.44 -> 3.32 and 0.80 -> 0.19.
@triton.jit
def _dx_guard_kernel(
    DY, W, DX,
    G: tl.constexpr, OG: tl.constexpr, IC: tl.constexpr,
    P: tl.constexpr, IW: tl.constexpr, IH: tl.constexpr,
    PH: tl.constexpr, PW: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
    CHUNK: tl.constexpr, POW2W: tl.constexpr, GUARD: tl.constexpr,
):
    ng = tl.program_id(0)
    g = ng % G
    KK: tl.constexpr = KH * KW
    base = tl.program_id(1) * CHUNK
    if P % CHUNK != 0:
        base = tl.minimum(base, P - CHUNK)
    idx = base + tl.arange(0, CHUNK)
    if POW2W:
        c = idx & (IW - 1)
    else:
        c = idx % IW
    r = idx // IW
    dbase = DY + GUARD + ng * OG * P
    a0 = tl.zeros((CHUNK,), tl.float32)
    if IC > 1:
        a1 = tl.zeros((CHUNK,), tl.float32)
    if IC > 2:
        a2 = tl.zeros((CHUNK,), tl.float32)
        a3 = tl.zeros((CHUNK,), tl.float32)
    if IC > 4:
        a4 = tl.zeros((CHUNK,), tl.float32)
        a5 = tl.zeros((CHUNK,), tl.float32)
        a6 = tl.zeros((CHUNK,), tl.float32)
        a7 = tl.zeros((CHUNK,), tl.float32)
    for ky in tl.static_range(KH):
        rows = r + (PH - ky)
        rmv = ((rows >= 0) & (rows < IH)).to(tl.float32)
        for kx in tl.static_range(KW):
            off = (PH - ky) * IW + (PW - kx)
            if kx != PW:
                mf = c >= 0
                if kx > PW:
                    mf = c >= (kx - PW)
                elif kx < PW:
                    mf = c < IW - (PW - kx)
                mfv = rmv * mf.to(tl.float32)
            else:
                mfv = rmv
            for o in range(OG):
                dv = tl.load(dbase + o * P + idx + off).to(tl.float32)
                dv = dv * mfv
                wb = W + ((g * OG + o) * IC) * KK + ky * KW + kx
                a0 += tl.load(wb).to(tl.float32) * dv
                if IC > 1:
                    a1 += tl.load(wb + KK).to(tl.float32) * dv
                if IC > 2:
                    a2 += tl.load(wb + 2 * KK).to(tl.float32) * dv
                    a3 += tl.load(wb + 3 * KK).to(tl.float32) * dv
                if IC > 4:
                    a4 += tl.load(wb + 4 * KK).to(tl.float32) * dv
                    a5 += tl.load(wb + 5 * KK).to(tl.float32) * dv
                    a6 += tl.load(wb + 6 * KK).to(tl.float32) * dv
                    a7 += tl.load(wb + 7 * KK).to(tl.float32) * dv
    db = DX + ng * IC * P
    tl.store(db + idx, a0)
    if IC > 1:
        tl.store(db + P + idx, a1)
    if IC > 2:
        tl.store(db + 2 * P + idx, a2)
        tl.store(db + 3 * P + idx, a3)
    if IC > 4:
        tl.store(db + 4 * P + idx, a4)
        tl.store(db + 5 * P + idx, a5)
        tl.store(db + 6 * P + idx, a6)
        tl.store(db + 7 * P + idx, a7)


# wave209: the ic=16 cells (og16 56x56 g4, and any 16-channel group) had no
# flat route at all: the guard kernel stops at eight accumulators, the block
# kernel at og 4, so their dX ran the cols+fold path (45.6 ms at og16 56x56
# g4).  This variant is the same kernel with sixteen accumulators; one dv load
# feeds all sixteen, so the tap traffic does not grow with IC.  Measured dX
# alone at og16 56x56 g4 f32: fold 45.6 ms against 12.4 ms here (chunk 512;
# 128 -> 20.0, 256 -> 14.7), rel 5.6e-07 against the fold result.
@triton.jit
def _dx_guard16_kernel(
    DY, W, DX,
    G: tl.constexpr, OG: tl.constexpr,
    P: tl.constexpr, IW: tl.constexpr, IH: tl.constexpr,
    PH: tl.constexpr, PW: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
    CHUNK: tl.constexpr, POW2W: tl.constexpr, GUARD: tl.constexpr,
):
    ng = tl.program_id(0)
    g = ng % G
    KK: tl.constexpr = KH * KW
    base = tl.program_id(1) * CHUNK
    if P % CHUNK != 0:
        base = tl.minimum(base, P - CHUNK)
    idx = base + tl.arange(0, CHUNK)
    if POW2W:
        c = idx & (IW - 1)
    else:
        c = idx % IW
    r = idx // IW
    dbase = DY + GUARD + ng * OG * P
    a0 = tl.zeros((CHUNK,), tl.float32)
    a1 = tl.zeros((CHUNK,), tl.float32)
    a2 = tl.zeros((CHUNK,), tl.float32)
    a3 = tl.zeros((CHUNK,), tl.float32)
    a4 = tl.zeros((CHUNK,), tl.float32)
    a5 = tl.zeros((CHUNK,), tl.float32)
    a6 = tl.zeros((CHUNK,), tl.float32)
    a7 = tl.zeros((CHUNK,), tl.float32)
    a8 = tl.zeros((CHUNK,), tl.float32)
    a9 = tl.zeros((CHUNK,), tl.float32)
    a10 = tl.zeros((CHUNK,), tl.float32)
    a11 = tl.zeros((CHUNK,), tl.float32)
    a12 = tl.zeros((CHUNK,), tl.float32)
    a13 = tl.zeros((CHUNK,), tl.float32)
    a14 = tl.zeros((CHUNK,), tl.float32)
    a15 = tl.zeros((CHUNK,), tl.float32)
    for ky in tl.static_range(KH):
        rows = r + (PH - ky)
        rmv = ((rows >= 0) & (rows < IH)).to(tl.float32)
        for kx in tl.static_range(KW):
            off = (PH - ky) * IW + (PW - kx)
            if kx != PW:
                mf = c >= 0
                if kx > PW:
                    mf = c >= (kx - PW)
                elif kx < PW:
                    mf = c < IW - (PW - kx)
                mfv = rmv * mf.to(tl.float32)
            else:
                mfv = rmv
            for o in range(OG):
                dv = tl.load(dbase + o * P + idx + off).to(tl.float32)
                dv = dv * mfv
                wb = W + ((g * OG + o) * 16) * KK + ky * KW + kx
                a0 += tl.load(wb).to(tl.float32) * dv
                a1 += tl.load(wb + KK).to(tl.float32) * dv
                a2 += tl.load(wb + 2 * KK).to(tl.float32) * dv
                a3 += tl.load(wb + 3 * KK).to(tl.float32) * dv
                a4 += tl.load(wb + 4 * KK).to(tl.float32) * dv
                a5 += tl.load(wb + 5 * KK).to(tl.float32) * dv
                a6 += tl.load(wb + 6 * KK).to(tl.float32) * dv
                a7 += tl.load(wb + 7 * KK).to(tl.float32) * dv
                a8 += tl.load(wb + 8 * KK).to(tl.float32) * dv
                a9 += tl.load(wb + 9 * KK).to(tl.float32) * dv
                a10 += tl.load(wb + 10 * KK).to(tl.float32) * dv
                a11 += tl.load(wb + 11 * KK).to(tl.float32) * dv
                a12 += tl.load(wb + 12 * KK).to(tl.float32) * dv
                a13 += tl.load(wb + 13 * KK).to(tl.float32) * dv
                a14 += tl.load(wb + 14 * KK).to(tl.float32) * dv
                a15 += tl.load(wb + 15 * KK).to(tl.float32) * dv
    db = DX + ng * 16 * P
    tl.store(db + idx, a0)
    tl.store(db + P + idx, a1)
    tl.store(db + 2 * P + idx, a2)
    tl.store(db + 3 * P + idx, a3)
    tl.store(db + 4 * P + idx, a4)
    tl.store(db + 5 * P + idx, a5)
    tl.store(db + 6 * P + idx, a6)
    tl.store(db + 7 * P + idx, a7)
    tl.store(db + 8 * P + idx, a8)
    tl.store(db + 9 * P + idx, a9)
    tl.store(db + 10 * P + idx, a10)
    tl.store(db + 11 * P + idx, a11)
    tl.store(db + 12 * P + idx, a12)
    tl.store(db + 13 * P + idx, a13)
    tl.store(db + 14 * P + idx, a14)
    tl.store(db + 15 * P + idx, a15)


def dx_guard_span(ph, pw, iw, kh, kw):
    """Elements of zero guard needed at each end of the dY plane stack.

    The tap offsets run from ``(PH - (KH-1)) * IW + (PW - (KW-1))`` up to
    ``PH * IW + PW``, and every lane loads before its mask multiplies the
    value to zero (a value op, so the pointer stays a flat offset), so both
    ends need the full span: a pad below the centre makes the head span the
    larger one, and pad 0 needs no tail at all.  wave207: the pad-0 cells of
    wave205 were reading up to (KH-1)*IW + KW-1 elements before the buffer,
    which is what the intermittent NaN in the f16 cells was.
    """
    head = (kh - 1 - ph) * iw + (kw - 1 - pw)
    tail = ph * iw + pw
    return ((max(head, tail) + 63) // 64) * 64


def _dx_guard_chunk(p):
    """CHUNK for the guard kernel (wave201): 512 up to 1024 px of plane,
    1024 above.

    A 2048 block (four 2048-lane accumulators, 32 KB) is 5-7% faster on the
    56x56/64x64 cells but is not usable: the first execution of that variant
    in a process that has already run the autograd pass miscomputes its first
    block (56x56 rows 0..19 came out +0.97 per channel, rows 20..55 exact;
    the identical call re-run is exact, and replacing the `tl.minimum` clamp
    with `tl.where` changes nothing).  1024 never does it - fresh process and
    first-call-after-autograd were both exact - so it is the cap.
    """
    if p <= 1024:
        return 512
    return 1024


# The guards only have to hold finite values and they never change, so the
# stack is allocated zeroed once per shape and reused; the per-call cost of
# the route drops to one memcpy of dY (0.25 ms for the 2 MB at 32x32 against
# 0.68 for empty + two guard fills + aten copy_ under flag_gems.enable()).
# wave202: the grouped forward shares this cache (same key), so the cap covers
# two routes x two shapes before it thrashes.
# wave205: the embed variant adds a third key per shape (tag), so the cap grows
# with it; the planes are a few MB, not the patch matrix.
_DX_GUARD_BUFS = {}


def _dx_guard_buffer(device, dtype, numel, guard, tag=None):
    key = (str(device), dtype, numel, guard, tag)
    buf = _DX_GUARD_BUFS.get(key)
    if buf is None:
        if len(_DX_GUARD_BUFS) >= 16:
            _DX_GUARD_BUFS.clear()
        buf = torch.zeros(2 * guard + numel, dtype=dtype, device=device)
        _DX_GUARD_BUFS[key] = buf
    return buf


def _dx_guard_copy(src, dst):
    """One same-dtype copy into the guarded stack.

    Under flag_gems.enable() the backend's 1-D cast kernel moves 2 MB in
    0.25 ms against 0.34 for aten copy_ (0.46/0.53 for 4 MB), and it needs no
    dtype change here.
    """
    if os.environ.get("FLAGGEMS_SPACEMIT_CONV_DX_GUARD_CAST", "1") != "0":
        try:
            from flag_gems.runtime.backend._spacemit.ops.lowp_gemm import (
                cast_dtype,
            )
        except ImportError:
            pass
        else:
            cast_dtype(src, dst.dtype, out=dst)
            return
    dst.copy_(src.reshape(-1))


def dx_flat(out_grad, weight, in_n, ic, ih, iw, kh, kw, ph, pw, groups,
            out_dtype):
    """Grouped stride-1 conv input gradient as flat 1-D taps (wave191/196/205).

    Gate (caller checks it): IC in {1, 2, 4, 8} (wave209 adds the 16-accumulator
    kernel for IC == 16 on f32 planes; wave211 extends that cell to f16 and
    bf16 dY planes; wave212 drops its 1024 px floor to 256), stride 1,
    dilation 1,
    0 <= ph <= kh // 2, 0 <= pw <= kw // 2, 3 <= kh, kw <= 7, IW >= 8,
    256 <= IH*IW <= 4096, f32 or a 16-bit dtype whose plane is kept 16-bit
    (wave195).

    wave205: the output plane may be a sub-rectangle of the input plane (pad
    below the centre).  The tap kernel is unchanged - it still indexes the
    input plane and applies its row/column masks against IH/IW - but dY is
    copied into an IH x IW zero plane instead of a flat contiguous stack, so
    the rows and columns past OH/OW read as the padding they are.
    """
    og = out_grad.shape[1] // groups
    oh = out_grad.shape[2]
    ow = out_grad.shape[3]
    p = ih * iw
    pt = kh - 1
    ls = (pt + ih + kh) * iw + kw * 2
    dy = out_grad
    # wave195: a half-precision dY keeps its 16-bit halo plane; every tap
    # load widens to f32 in the kernel.  Wave194 left these cells on the block
    # kernel because flat4's gate demanded f32, and the f32 plane paid a cast
    # in plus twice the bytes in the fill and the copy.  The plane stays
    # bit-exact: f16 -> f32 widening is exact and the accumulate is f32.
    plane_dtype = (dy.dtype
                   if (out_dtype in (torch.float16, torch.bfloat16)
                       and dy.dtype == weight.dtype)
                   else torch.float32)
    if dy.dtype is not plane_dtype:
        dy = _fast_cast(dy, plane_dtype)
    if not dy.is_contiguous():
        dy = dy.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    # the accumulator stays f32 and the result is cast once: an f16 store from
    # the tap kernel runs at a third of the f32 rate (wave194)
    dx_dtype = (torch.float32
                if out_dtype in (torch.float16, torch.bfloat16)
                else out_dtype)
    dx = torch.empty((in_n, groups * ic, ih, iw), dtype=dx_dtype,
                     device=out_grad.device)
    if os.environ.get("FLAGGEMS_SPACEMIT_CONV_DX_GUARD", "1") != "0":
        # wave201: one contiguous copy of the whole dY stack with GUARD zeros
        # at each end, taps read at constant offsets off that copy; wave207
        # sizes both ends from dx_guard_span (pad 0 needs the head only).
        # wave205: a pad below the centre makes the output plane a
        # sub-rectangle, so each plane is embedded in an IH x IW zero plane
        # (allocated zeroed once per shape; only the corner is rewritten).
        planes = in_n * groups * og
        same = (oh == ih and ow == iw)
        numel = planes * p
        guard = dx_guard_span(ph, pw, iw, kh, kw)
        tag = None if same else ("emb", ih, iw, oh, ow)
        buf = _dx_guard_buffer(out_grad.device, plane_dtype, numel, guard,
                               tag)
        chunk = min(_dx_guard_chunk(p), 1 << (p.bit_length() - 1))
        with torch_device_fn.device(out_grad.device):
            if same:
                _dx_guard_copy(dy, buf[guard:guard + numel])
            else:
                bw = triton.next_power_of_2(ow)
                rb = 32 if bw <= 64 else 16
                _dx_sub_copy_kernel[(planes, triton.cdiv(oh, rb))](
                    dy, buf, DOFF=guard, OH=oh, OW=ow, IW=iw, LS=p,
                    RB=rb, BW=bw, num_warps=4)
            if ic == 16:
                # wave209: sixteen accumulators cannot take the 1024-lane block
                # (64 KB of accumulators); 512 measured best, 12.4 ms at
                # og16 56x56 g4 against 45.6 for the fold path.
                chunk = min(chunk, 512)
                _dx_guard16_kernel[(in_n * groups, triton.cdiv(p, chunk))](
                    buf, weight, dx,
                    G=groups, OG=og, P=p, IW=iw, IH=ih, PH=ph, PW=pw,
                    KH=kh, KW=kw, CHUNK=chunk,
                    POW2W=(iw == triton.next_power_of_2(iw)), GUARD=guard,
                    num_warps=2)
            else:
                _dx_guard_kernel[(in_n * groups, triton.cdiv(p, chunk))](
                    buf, weight, dx,
                    G=groups, OG=og, IC=ic, P=p, IW=iw, IH=ih, PH=ph, PW=pw,
                    KH=kh, KW=kw, CHUNK=chunk,
                    POW2W=(iw == triton.next_power_of_2(iw)), GUARD=guard,
                    num_warps=2)
        if dx_dtype is not out_dtype:
            return _fast_cast(dx, out_dtype)
        return dx
    dyp = torch.empty((in_n * groups, og, ls), dtype=plane_dtype,
                      device=out_grad.device)
    with torch_device_fn.device(out_grad.device):
        n_el = dyp.numel()
        _fill_scalar_kernel[(triton.cdiv(n_el, 8192),)](dyp, n_el, 0.0,
                                                        BLOCK=8192)
        # one contiguous run per plane, pow2 BLOCK, last block clamped back
        # instead of masked (wave196)
        pp = 1 << (p.bit_length() - 1)
        blk = min(1024, pp)
        _flat_copy_kernel[(in_n * groups * og, triton.cdiv(p, blk))](
            dyp, dy, DN=ls, SN=p, DOFF=pt * iw, BLOCK=blk, num_warps=2)
    # 2 programs per plane on a pow2 plane (a whole-plane block measures 9.3
    # against 4.6 at 32x32), one block covering a non-pow2 plane
    chunk = min(1024, max(128, p // 2 if pp == p else pp))
    with torch_device_fn.device(out_grad.device):
        _dx_flatn_kernel[(in_n * groups, triton.cdiv(p, chunk))](
            dyp, weight, dx,
            G=groups, OG=og, IC=ic, P=p, IW=iw, LS=ls, PT=pt, PH=ph, PW=pw,
            KH=kh, KW=kw, CHUNK=chunk, POW2W=(iw == triton.next_power_of_2(iw)),
            num_warps=2)
    if dx_dtype is not out_dtype:
        return _fast_cast(dx, out_dtype)
    return dx


def dx_direct_applies(ic, og, ih, iw, kh, kw, ph, pw, dtype, oh=None, ow=None,
                      dh=1, dw=1):
    """Whether dx_direct has a route for this cell (wave196/205/209).

    Kept next to the routes it describes so the generic module's gate cannot
    drift from the backend's: the flat tap route covers IC in {1,2,4,8} and
    OG <= 8 at 256..4096 pixels, the block kernel keeps its measured
    envelope of 1 < OG <= 4 and >= 900 pixels.

    wave205: the flat route takes any pad from 0 to kh // 2 (the output plane
    may be smaller than the input plane) when it can build the embedded dY
    plane; the block kernel still reads dY with the input stride and therefore
    stays on same-size cells.

    wave209: a 16-channel group has its own flat kernel (16 accumulators), so
    ic == 16 joins the flat route for f32 planes and og <= 16; wave212 drops
    its pixel floor from 1024 to the flat route's own 256 after measuring the
    kernel at 784/576/256 px (2.46/1.93/1.23x the fold route on f32, the same
    or better on f16/bf16).

    wave211: the 16-accumulator kernel widens a 16-bit dY load exactly like
    the 8-accumulator one did (wave195), so f16 and bf16 join the same cell;
    the plane stays 16-bit and the result is bit-identical to cols+fold
    (measured on og16 34x34 g2 and og16 56x56 g4).  The 16-bit knob below
    (DX_FLAT4_16) still opts out.  The 8-accumulator kernel keeps one
    accumulator per input channel, so OG does not pressure its registers: the
    og <= 8 cap was never measured past 8, and og 9..16 measures 1.26-1.70x
    the fold path on nine geometries (og12 32x32 g8 1.61x, og9 34x34 g8 1.70x,
    og16 64x64 g8 1.59x), so the cap moves to 16.
    """
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return False
    p = ih * iw
    same = oh is None or (oh == ih and ow == iw)
    big16 = (ic == 16 and og <= 16 and p >= 256
             and dtype in (torch.float32, torch.float16, torch.bfloat16))
    flat_ok = (
        os.environ.get("FLAGGEMS_SPACEMIT_CONV_DX_FLAT4", "1") != "0"
        and ((1 < og <= 16 and ic in (1, 2, 4, 8)) or big16)
        and 256 <= p <= 4096
        and iw >= 8
        and 0 <= ph <= kh // 2
        and 0 <= pw <= kw // 2
        and 3 <= kh <= 7
        and dh == 1
        and dw == 1
        and (same or os.environ.get(
            "FLAGGEMS_SPACEMIT_CONV_DX_GUARD", "1") != "0")
    )
    block_ok = (
        same
        and 1 < og <= 4
        and p >= 900
        and triton.next_power_of_2(ic) * triton.next_power_of_2(iw) <= 4096
    )
    return flat_ok or block_ok


def dx_direct(out_grad, weight, in_n, ic, ih, iw, kh, kw, ph, pw, dh, dw,
              groups, out_dtype):
    """Input gradient of a grouped stride-1 conv without cols/fold.

    Gate (caller checks it): stride 1, groups > 1, sizes fit; the flat branch
    needs 0 <= ph <= kh // 2, 0 <= pw <= kw // 2 (wave205, the output plane may
    be smaller than the input plane).
    """
    og = out_grad.shape[1] // groups
    p = ih * iw
    # wave191: flat 1-D tap route.  The broadcast kernel below measures
    # 0.4-0.7 GB/s because `wv[:, None, None] * dv[None, :, :]` is a weight
    # broadcast, while a 1-D accumulator with a scalar weight runs at 5-6 GB/s.
    # FLAGGEMS_SPACEMIT_CONV_DX_FLAT4=0 restores the block kernel.
    # wave205: pad may sit anywhere from 0 to the centre; the flat kernel
    # reads the embedded dY plane (see dx_flat) and its tap offsets already
    # carry PH/PW, so only the gate widened.
    if (
        os.environ.get("FLAGGEMS_SPACEMIT_CONV_DX_FLAT4", "1") != "0"
        and ((1 < og <= 16 and ic in (1, 2, 4, 8))
             or (ic == 16 and og <= 16
                 and out_dtype in (torch.float32, torch.float16,
                                   torch.bfloat16)
                 and p >= 256))
        and dh == 1
        and dw == 1
        and (out_dtype is torch.float32
             or (out_dtype in (torch.float16, torch.bfloat16)
                 and os.environ.get(
                     "FLAGGEMS_SPACEMIT_CONV_DX_FLAT4_16", "1") != "0"))
        and 256 <= p <= 4096
        and iw >= 8
        and 0 <= ph <= kh // 2
        and 0 <= pw <= kw // 2
        and 3 <= kh <= 7
    ):
        return dx_flat(out_grad, weight, in_n, ic, ih, iw, kh, kw, ph, pw,
                       groups, out_dtype)
    acc_dtype = (
        torch.float32
        if out_dtype in (torch.float16, torch.bfloat16)
        else out_dtype
    )
    dy = _fast_cast(out_grad, acc_dtype)
    if not dy.is_contiguous():
        dy = dy.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    w2 = iw + (kw - 1) * dw
    pt = (kh - 1) * dh
    pl = (kw - 1) * dw
    p0 = pt * w2 + pl
    rb = max(1, min(2048 // (triton.next_power_of_2(ic) * triton.next_power_of_2(iw)),
                    triton.next_power_of_2(ih)))
    bw = triton.next_power_of_2(iw)
    p1 = (rb + 2) * w2 + bw + (kw - 1) * dw + 1
    ls = p0 + ih * w2 + p1
    # The halo buffer has to be built by our own kernels: with flag_gems
    # enabled, `torch.zeros` + a rank-5 strided `.copy_()` fall into the generic
    # pointwise copy, which scalarises on the stride arithmetic and costs 14 ms
    # for the 2.4 MB at (8,64,32,32) - the whole gain of this route.
    dyp = torch.empty((in_n * groups, og, ls), dtype=acc_dtype,
                      device=out_grad.device)
    n_el = dyp.numel()
    ihp = triton.next_power_of_2(ih)
    exact = ihp == ih and bw == iw
    with torch_device_fn.device(out_grad.device):
        _fill_scalar_kernel[(triton.cdiv(n_el, 8192),)](dyp, n_el, 0.0,
                                                        BLOCK=8192)
        _dx_halo_copy_kernel[(in_n * groups * og, triton.cdiv(ih, min(ihp, 32)))](
            dy,
            dyp,
            PT=pt,
            PL=pl,
            IH=ih,
            IW=iw,
            W2=w2,
            LS=ls,
            RB=min(ihp, 32),
            BW=bw,
            EXACT=exact,
            num_warps=2,
        )
    # wave194: a 16-bit dX is written to an f32 buffer and cast once at the
    # end.  The tap kernel's f16 store runs at a third of the f32 rate on this
    # stack (34.7 vs 9.8 ms for the same core, measured on the carrier), while
    # the cast costs 0.3 ms.
    dx_dtype = (acc_dtype if out_dtype in (torch.float16, torch.bfloat16)
                else out_dtype)
    dx = torch.empty((in_n, groups * ic, ih, iw), dtype=dx_dtype,
                     device=out_grad.device)
    with torch_device_fn.device(out_grad.device):
        _dx_direct_kernel[(in_n * groups, triton.cdiv(ih, rb))](
            dyp,
            weight,
            dx,
            G=groups,
            OG=og,
            IC=ic,
            ICP=triton.next_power_of_2(ic),
            IH=ih,
            IW=iw,
            W2=w2,
            LS=ls,
            OFF0=p0 + ph * w2 + pw,
            KH=kh,
            KW=kw,
            DH=dh,
            DW=dw,
            RB=rb,
            BW=bw,
            num_warps=2,
        )
    if dx_dtype is not out_dtype:
        return _fast_cast(dx, out_dtype)
    return dx


@libentry()
@triton.jit
def _fwd_group_tap_kernel(
    XP, W, BIAS, Y,
    G: tl.constexpr, OG: tl.constexpr, OGP: tl.constexpr, IC: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr, W2: tl.constexpr, LS: tl.constexpr,
    KH: tl.constexpr, KW: tl.constexpr, DH: tl.constexpr, DW: tl.constexpr,
    RB: tl.constexpr, BW: tl.constexpr, HAS_BIAS: tl.constexpr,
):
    """Forward of a thin grouped 3x3 conv off a zero-padded input plane."""
    ng = tl.program_id(0)
    g = ng % G
    r0 = tl.program_id(1) * RB
    ocr = tl.arange(0, OGP)
    ocm = ocr < OG
    r = (r0 + tl.arange(0, RB))[:, None]
    c = tl.arange(0, BW)[None, :]
    lin = r * W2 + c
    xbase = XP + ng * IC * LS
    acc = tl.zeros((OGP, RB, BW), tl.float32)
    for ky in tl.static_range(KH):
        for kx in tl.static_range(KW):
            off = ky * DH * W2 + kx * DW
            for ic in tl.static_range(IC):
                xv = tl.load(xbase + ic * LS + lin + off).to(tl.float32)
                wv = tl.load(W + ((g * OG + ocr) * IC + ic) * (KH * KW)
                             + ky * KW + kx, mask=ocm, other=0.0).to(tl.float32)
                acc += wv[:, None, None] * xv[None, :, :]
    if HAS_BIAS:
        bv = tl.load(BIAS + g * OG + ocr, mask=ocm, other=0.0).to(tl.float32)
        acc += bv[:, None, None]
    tl.store(Y + ng * OG * (OH * OW)
             + ocr[:, None, None] * (OH * OW) + (r * OW + c)[None, :, :],
             acc.to(Y.type.element_ty),
             mask=ocm[:, None, None] & (r[None, :, :] < OH)
             & (c[None, :, :] < OW))



# wave190: grouped conv forward with FLAT 1-D tap loads (OG == 4).
#
# The wave189 kernel accumulates into (OGP, RB, BW) and therefore broadcasts a
# weight vector into every acc row.  This backend answers that broadcast with
# scalar code: measured 0.4-0.7 GB/s for `wv[:, None] * xv[None, :]` at every
# block size, against 16-17 GB/s for a plain 1-D FMA at BLOCK >= 2048.  Here
# each output channel keeps its own 1-D accumulator and a scalar weight, the
# plane is padded by whole rows only (PT = KH-1 zero rows top and bottom, no
# column guard), so every tap is ONE constant flat offset into a contiguous
# run.  Price: for kx != PW the load wraps into the neighbouring row's edge
# pixels, so a small border kernel rewrites the two edge columns exactly.
@triton.jit
def _fwd_flat4_kernel(
    XP, W, BIAS, Y,
    G: tl.constexpr, IC: tl.constexpr, IH: tl.constexpr, IW: tl.constexpr,
    LS: tl.constexpr, PT: tl.constexpr, PH: tl.constexpr, PW: tl.constexpr,
    KH: tl.constexpr, KW: tl.constexpr, RB: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    ng = tl.program_id(0)
    g = ng % G
    r0 = tl.program_id(1) * RB
    idx = r0 * IW + tl.arange(0, RB * IW)
    xbase = XP + ng * IC * LS
    ybase = Y + ng * 4 * (IH * IW)
    acc0 = tl.zeros((RB * IW,), tl.float32)
    acc1 = tl.zeros((RB * IW,), tl.float32)
    acc2 = tl.zeros((RB * IW,), tl.float32)
    acc3 = tl.zeros((RB * IW,), tl.float32)
    for ic in range(IC):
        for ky in tl.static_range(KH):
            for kx in tl.static_range(KW):
                off = (ky - PH + PT) * IW + (kx - PW)
                xv = tl.load(xbase + ic * LS + idx + off)
                acc0 += tl.load(
                    W + ((g * 4 + 0) * IC + ic) * (KH * KW) + ky * KW + kx
                ) * xv
                acc1 += tl.load(
                    W + ((g * 4 + 1) * IC + ic) * (KH * KW) + ky * KW + kx
                ) * xv
                acc2 += tl.load(
                    W + ((g * 4 + 2) * IC + ic) * (KH * KW) + ky * KW + kx
                ) * xv
                acc3 += tl.load(
                    W + ((g * 4 + 3) * IC + ic) * (KH * KW) + ky * KW + kx
                ) * xv
    if HAS_BIAS:
        acc0 += tl.load(BIAS + g * 4 + 0)
        acc1 += tl.load(BIAS + g * 4 + 1)
        acc2 += tl.load(BIAS + g * 4 + 2)
        acc3 += tl.load(BIAS + g * 4 + 3)
    tl.store(ybase + idx, acc0)
    tl.store(ybase + IH * IW + idx, acc1)
    tl.store(ybase + 2 * IH * IW + idx, acc2)
    tl.store(ybase + 3 * IH * IW + idx, acc3)


@triton.jit
def _fwd_flat4_border_kernel(
    XP, W, BIAS, Y,
    G: tl.constexpr, IC: tl.constexpr, IH: tl.constexpr, IW: tl.constexpr,
    LS: tl.constexpr, PT: tl.constexpr, PH: tl.constexpr, PW: tl.constexpr,
    KH: tl.constexpr, KW: tl.constexpr, HAS_BIAS: tl.constexpr,
):
    ng = tl.program_id(0)
    o = tl.program_id(1)
    g = ng % G
    oc = g * 4 + o
    r = tl.arange(0, IH)
    xbase = XP + ng * IC * LS
    acc0 = tl.zeros((IH,), tl.float32)
    acc1 = tl.zeros((IH,), tl.float32)
    for ky in tl.static_range(KH):
        for kx in tl.static_range(KW):
            row = (r + ky - PH + PT) * IW
            for ic in tl.static_range(IC):
                wv = tl.load(W + (oc * IC + ic) * (KH * KW) + ky * KW + kx)
                if kx >= PW:
                    acc0 += wv * tl.load(xbase + ic * LS + row + (kx - PW))
                if kx <= PW:
                    acc1 += wv * tl.load(
                        xbase + ic * LS + row + (IW - 1 + kx - PW)
                    )
    if HAS_BIAS:
        bv = tl.load(BIAS + oc)
        acc0 += bv
        acc1 += bv
    yb = Y + ng * 4 * (IH * IW) + o * (IH * IW)
    tl.store(yb + r * IW, acc0)
    tl.store(yb + r * IW + IW - 1, acc1)


# wave197: the wave190 forward kernel above is OG == 4 only and needs
# power-of-two planes, which left every 28x28 / 56x56 / 112x112 cell and every
# OG != 4 cell on the (OGP, RB, BW) broadcast kernel: 63.2 ms at
# (8,128,28,28) g16 cg8 og8, 39.8 at (8,64,28,28) g8 cg16 og4 and 27.5 at
# (4,64,56,56) g16 cg4 og4, against 12.9 for the same work on 64x64.  This is
# the wave196 dX recipe applied to the forward: one program owns OG named 1-D
# accumulators over a flat chunk of the output plane, every tap is ONE constant
# flat offset into a plane padded by whole rows only, and each weight is a
# scalar load.
#
# Two differences from the dX side:
#   * no border kernel.  Without a column guard the kx != PW taps read into the
#     neighbouring row's edge pixels; instead of rewriting those two columns
#     afterwards (the wave190 pair costs a second launch and a second read of
#     the plane), the loaded vector is multiplied by a 0/1 value mask, so the
#     pointer expression stays `idx + constant`.
#   * the plane is placed with _flat_copy_kernel (the wave196 clamped
#     whole-plane copy, 4-6 GB/s) instead of the (RB, BW) halo tile, which
#     measures 1.3 GB/s: 5.1 ms of the 27.5 at 56x56 was that copy alone.
#
# Measured through the public entry, interleaved in one process, min of 3,
# ms (wave189 broadcast -> flat): (8,128,28,28) g16 cg8 og8 62.8 -> 16.4
# (3.8x), (8,64,28,28) cg4 og4 17.1 -> 7.2 (2.4x), (8,64,56,56) 55.5 -> 19.6
# (2.8x), (4,64,56,56) 27.9 -> 9.7, (2,112,112) 51.0 -> 17.6 (2.9x),
# (2,96,96) 43.5 -> 12.1 (3.6x), (1,224,224) 101.4 -> 31.3 (3.2x),
# (2,48,48) og4 6.5 -> 2.7, (2,32,32) cg4 og2 4.1 -> 1.4, (4,32,32) og8
# 8.1 -> 2.1 (3.9x), (8,64,64) og3 30.7 -> 9.3 (3.3x), (2,56,56) og6 13.3 ->
# 3.7 (3.6x), 16x16 og2 0.86 -> 0.61.  f16 rides the f32 carrier into the same
# kernel: 2.1-3.5x on the same cells.  Not moved: CG 16 (0.99-1.01x, IC 16 is
# the load volume), CG 8 / OG 8 at 64x64 (0.99x) and OG 16 (0.96x, and the
# eight accumulators do not reach it).  Every cell is bit-identical to the
# wave189 kernel because the tap order is the same.  All three arms were
# compared this wave: the wave190 flat4 kernel accumulates ic-outer and is NOT
# bit-identical to wave189 (it agrees with it only through this kernel's
# route), so the OG == 4 / pow2 cells keep their wave190 branch above.
@triton.jit
def _fwd_flatn_kernel(
    XP, W, BIAS, Y,
    G: tl.constexpr, OG: tl.constexpr, IC: tl.constexpr,
    P: tl.constexpr, IW: tl.constexpr, LS: tl.constexpr,
    PT: tl.constexpr, PH: tl.constexpr, PW: tl.constexpr,
    KH: tl.constexpr, KW: tl.constexpr, CHUNK: tl.constexpr,
    POW2W: tl.constexpr, HAS_BIAS: tl.constexpr,
    GUARDED: tl.constexpr, IH: tl.constexpr, GUARD: tl.constexpr,
):
    ng = tl.program_id(0)
    g = ng % G
    KK: tl.constexpr = KH * KW
    base = tl.program_id(1) * CHUNK
    if P % CHUNK != 0:
        base = tl.minimum(base, P - CHUNK)
    idx = base + tl.arange(0, CHUNK)
    if POW2W:
        c = idx & (IW - 1)
    else:
        c = idx % IW
    if GUARDED:
        # wave202: one contiguous copy of the whole stack with GUARD zeros at
        # each end.  A tap that leaves the plane lands on the neighbouring
        # plane's real values or on the guard, so its lane is zeroed by the
        # row mask below instead of by a padded plane.
        xbase = XP + GUARD + ng * IC * LS
        rr = idx // IW
    else:
        xbase = XP + ng * IC * LS
    a0 = tl.zeros((CHUNK,), tl.float32)
    if OG > 1:
        a1 = tl.zeros((CHUNK,), tl.float32)
    if OG > 2:
        a2 = tl.zeros((CHUNK,), tl.float32)
    if OG > 3:
        a3 = tl.zeros((CHUNK,), tl.float32)
    if OG > 4:
        a4 = tl.zeros((CHUNK,), tl.float32)
    if OG > 5:
        a5 = tl.zeros((CHUNK,), tl.float32)
    if OG > 6:
        a6 = tl.zeros((CHUNK,), tl.float32)
    if OG > 7:
        a7 = tl.zeros((CHUNK,), tl.float32)
    # tap order (ky, kx, ic) is the wave189 kernel's, so the sum is bit-identical
    for ky in tl.static_range(KH):
        if GUARDED:
            off = (ky - PH) * IW
            rk = rr + ky - PH
            rmv = ((rk >= 0) & (rk < IH)).to(tl.float32)
        else:
            off = (ky - PH + PT) * IW
        for kx in tl.static_range(KW):
            offk = off + (kx - PW)
            if GUARDED:
                if kx == PW:
                    mfv = rmv
                else:
                    cm = c + (kx - PW) >= 0
                    cm = cm & (c + (kx - PW) < IW)
                    # the bool-and-then-cast form of this mask costs 2x on this
                    # backend (56x56 14.3 against 5.8 ms); rmv * cm is fine
                    mfv = rmv * cm.to(tl.float32)
            else:
                if kx != PW:
                    mf = c >= 0
                    if kx < PW:
                        mf = c >= (PW - kx)
                    else:
                        mf = c < IW - (kx - PW)
                    mfv = mf.to(tl.float32)
            for ic in range(IC):
                # wave213: a 16-bit plane stays 16-bit and widens here; the
                # accumulator is f32 either way.
                xv = tl.load(xbase + ic * LS + idx + offk).to(tl.float32)
                if GUARDED or kx != PW:
                    xv = xv * mfv
                wb = W + (g * OG * IC + ic) * KK + ky * KW + kx
                a0 += tl.load(wb).to(tl.float32) * xv
                if OG > 1:
                    a1 += tl.load(wb + IC * KK).to(tl.float32) * xv
                if OG > 2:
                    a2 += tl.load(wb + 2 * IC * KK).to(tl.float32) * xv
                if OG > 3:
                    a3 += tl.load(wb + 3 * IC * KK).to(tl.float32) * xv
                if OG > 4:
                    a4 += tl.load(wb + 4 * IC * KK).to(tl.float32) * xv
                if OG > 5:
                    a5 += tl.load(wb + 5 * IC * KK).to(tl.float32) * xv
                if OG > 6:
                    a6 += tl.load(wb + 6 * IC * KK).to(tl.float32) * xv
                if OG > 7:
                    a7 += tl.load(wb + 7 * IC * KK).to(tl.float32) * xv
    if HAS_BIAS:
        a0 += tl.load(BIAS + g * OG)
        if OG > 1:
            a1 += tl.load(BIAS + g * OG + 1)
        if OG > 2:
            a2 += tl.load(BIAS + g * OG + 2)
        if OG > 3:
            a3 += tl.load(BIAS + g * OG + 3)
        if OG > 4:
            a4 += tl.load(BIAS + g * OG + 4)
        if OG > 5:
            a5 += tl.load(BIAS + g * OG + 5)
        if OG > 6:
            a6 += tl.load(BIAS + g * OG + 6)
        if OG > 7:
            a7 += tl.load(BIAS + g * OG + 7)
    yb = Y + (ng * OG) * P
    tl.store(yb + idx, a0.to(Y.type.element_ty))
    if OG > 1:
        tl.store(yb + P + idx, a1.to(Y.type.element_ty))
    if OG > 2:
        tl.store(yb + 2 * P + idx, a2.to(Y.type.element_ty))
    if OG > 3:
        tl.store(yb + 3 * P + idx, a3.to(Y.type.element_ty))
    if OG > 4:
        tl.store(yb + 4 * P + idx, a4.to(Y.type.element_ty))
    if OG > 5:
        tl.store(yb + 5 * P + idx, a5.to(Y.type.element_ty))
    if OG > 6:
        tl.store(yb + 6 * P + idx, a6.to(Y.type.element_ty))
    if OG > 7:
        tl.store(yb + 7 * P + idx, a7.to(Y.type.element_ty))


def fwd_group_flatn(input, weight, bias, pad_h, pad_w, oh, ow, groups):
    """wave197: same-size group tap as flat 1-D taps, OG 2..8, any plane.

    k = 3, 5, 7 at pad = (k-1)/2 - the caller's gate guarantees oh == ih and
    ow == iw, which is what lets one flat index cover the whole output plane.
    """
    n, c, ih, iw = input.shape
    oc = weight.shape[0]
    cg = c // groups
    og = oc // groups
    kh, kw = weight.shape[2], weight.shape[3]
    pt = kh - 1
    p = ih * iw
    # whole rows of padding only, plus the KW-1-PW elements the last padding
    # row's tail taps can reach past the plane
    ls = (ih + 2 * pt) * iw + kw
    if not input.is_contiguous():
        input = input.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    if bias is not None and not bias.is_contiguous():
        bias = bias.contiguous()
    xp = None
    pp = 1 << (p.bit_length() - 1)
    blk = min(1024, pp)
    chunk = int(os.environ.get("FLAGGEMS_SPACEMIT_CONV_GFN_CHUNK", "0"))
    if chunk <= 0:
        # one plane's worth of taps stays in L1 as long as the chunk does; the
        # 1024-element blocks measure best from 56x56 up, while a 1024-pixel
        # plane is faster as two 512 blocks than as one (32x32 og2 0.82 vs
        # 0.93).  Chunks above 2048 lose on every cell tried.
        # wave213: the 512/1024 boundary sits at 1536 px, not 1024.  Measured
        # both dtypes, 512 wins by 8-15% on every plane in 1120..1521 px
        # (34x34 6.14 -> 5.41 f16 / 6.74 -> 5.81 f32) and 1024 wins from 1600
        # up (40x40 6.97 -> 6.15, 44x44 7.05 -> 6.47); a 4th 512-block with
        # only 64 fresh lanes is what flips it.
        chunk = 512 if p <= 1536 else 1024
    chunk = min(chunk, pp)
    # wave202: one contiguous copy of the whole stack into a guarded buffer -
    # the plane fill disappears and the copy runs at 7 GB/s instead of the
    # 1.1-1.4 GB/s of fill + _flat_copy_kernel.  The taps below then read
    # constant flat offsets and mask the lanes that leave the plane.
    # FLAGGEMS_SPACEMIT_CONV_GFN_GUARD=0 restores the padded plane.
    guarded = os.environ.get("FLAGGEMS_SPACEMIT_CONV_GFN_GUARD", "1") != "0"
    guard = 0
    ls_k = ls
    # wave213: the plane keeps the operand dtype.  A 16-bit input writes a
    # 16-bit stack (half the copy bytes, half the tap bytes) and the kernel
    # widens on load; the f32 accumulation and the single output rounding are
    # unchanged, so a 16-bit cell is bit-identical to the f32 carrier route.
    pd = input.dtype
    if guarded:
        # deepest tap excursion is PH*IW + PW elements past either end
        guard = ((pt * iw + kw + 63) // 64) * 64
        numel = n * groups * cg * p
        xp = _dx_guard_buffer(input.device, pd, numel, guard)
        with torch_device_fn.device(input.device):
            _dx_guard_copy(input, xp[guard:guard + numel])
        ls_k = p
    else:
        xp = torch.empty((n * groups, cg, ls), dtype=pd,
                         device=input.device)
        with torch_device_fn.device(input.device):
            _fill_scalar_kernel[(triton.cdiv(xp.numel(), 8192),)](
                xp, xp.numel(), 0.0, BLOCK=8192)
            _flat_copy_kernel[(n * groups * cg, triton.cdiv(p, blk))](
                xp, input, DN=ls, SN=p, DOFF=pt * iw, BLOCK=blk, num_warps=2)
    y = torch.empty((n, oc, oh, ow), dtype=pd, device=input.device)
    with torch_device_fn.device(input.device):
        _fwd_flatn_kernel[(n * groups, triton.cdiv(p, chunk))](
            xp,
            weight,
            bias if bias is not None else weight,
            y,
            G=groups,
            OG=og,
            IC=cg,
            P=p,
            IW=iw,
            LS=ls_k,
            PT=pt,
            PH=pad_h,
            PW=pad_w,
            KH=kh,
            KW=kw,
            CHUNK=chunk,
            POW2W=(iw == triton.next_power_of_2(iw)),
            HAS_BIAS=(bias is not None),
            GUARDED=guarded,
            IH=ih,
            GUARD=guard,
            num_warps=2,
        )
    return y


# wave204: the flat tap route had two hard assumptions hidden in one gate -
# pad == (k-1)/2 (so the output plane is the input plane) and KH == KW.  A pad
# below the centre makes the output plane a sub-rectangle of the input plane,
# and the natural generalisation is to keep the flat index on the INPUT plane:
# every tap offset stays a constant, the last KH-1 rows / KW-1 columns compute
# garbage that the store mask drops, and a non-square kernel only changes
# KH/KW.  The cost is IH*IW/(OH*OW) of extra MACs (1.04x for k3 pad0 at 64,
# 1.13x at 34, 1.28x for k5 pad0 at 34).
#
# Why the compact region is written with a masked store instead of a full
# plane plus a rectangular copy: under flag_gems.use_gems() a strided
# ``y.copy_(full[:, :, :oh, :ow])`` is dispatched to the FlagGems pointwise
# copy kernel and costs 31 ms on (8,64,54,54) against 0.6 ms of aten copy
# outside the context - the full-plane route measured 46 ms through the public
# entry.  The masked store loses vectorisation (PtrAnalysis leaves it a plain
# tt.store) but only costs ~4 ms, so the compact route is 19.6 ms there.
# Same-size cells (COMPACT=0) keep the unmasked store.
#
# Measured through the public entry, old -> new, ms: k3 pad0 34x34 g16 og4
# 32.9 -> 8, 56x56 g8 og8 60.6 -> 19.6, 64x64 g8 og8 77.0 -> 19.8, 28x28 g16
# og8 15.6 -> 3.4, k5 pad0 34x34 g16 og4 20.2 -> 13.6 (k5 pays its 1.28x of
# extra taps), k(3,5) pad(1,2) 34x34 g16 og4 276.6 -> 8.7, k(5,3) pad(2,1)
# 28x28 g16 og2 44.4 -> 2.8, k(3,7) pad(1,3) 32x32 g8 og4 49.7 -> 3.4.  OG
# 9..16 runs ceil(og/8) passes of at most 8 accumulators (a 16-accumulator
# build measured 1.06-1.15x slower): og16 56x56 43.4 -> 17.7, og12 32x32
# 20.1 -> 4.1, og16 28x28 14.9 -> 4.3.
@triton.jit
def _fwd_flatg_kernel(
    XP, W, BIAS, Y,
    G: tl.constexpr, OGT: tl.constexpr, OG: tl.constexpr, OGOFF: tl.constexpr,
    IC: tl.constexpr, P: tl.constexpr, IW: tl.constexpr, IH: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr,
    PH: tl.constexpr, PW: tl.constexpr,
    KH: tl.constexpr, KW: tl.constexpr, CHUNK: tl.constexpr,
    COMPACT: tl.constexpr, HAS_BIAS: tl.constexpr, GUARD: tl.constexpr,
):
    ng = tl.program_id(0)
    g = ng % G
    KK: tl.constexpr = KH * KW
    base = tl.program_id(1) * CHUNK
    if P % CHUNK != 0:
        base = tl.minimum(base, P - CHUNK)
    idx = base + tl.arange(0, CHUNK)
    c = idx % IW
    rr = idx // IW
    xbase = XP + GUARD + ng * IC * IH * IW
    a0 = tl.zeros((CHUNK,), tl.float32)
    a1 = tl.zeros((CHUNK,), tl.float32)
    a2 = tl.zeros((CHUNK,), tl.float32)
    a3 = tl.zeros((CHUNK,), tl.float32)
    a4 = tl.zeros((CHUNK,), tl.float32)
    a5 = tl.zeros((CHUNK,), tl.float32)
    a6 = tl.zeros((CHUNK,), tl.float32)
    a7 = tl.zeros((CHUNK,), tl.float32)
    for ky in tl.static_range(KH):
        rk = rr + ky - PH
        rmv = ((rk >= 0) & (rk < IH)).to(tl.float32)
        off = (ky - PH) * IW
        for kx in tl.static_range(KW):
            if kx == PW:
                mfv = rmv
            else:
                if kx < PW:
                    mf = c >= (PW - kx)
                else:
                    mf = c < IW - (kx - PW)
                mfv = rmv * mf.to(tl.float32)
            offk = off + (kx - PW)
            for ic in range(IC):
                # wave213: 16-bit plane widens on load (f32 accumulator).
                xv = tl.load(xbase + ic * IH * IW + idx + offk).to(
                    tl.float32) * mfv
                wb = W + ((g * OGT + OGOFF) * IC + ic) * KK + ky * KW + kx
                a0 += tl.load(wb).to(tl.float32) * xv
                if OG > 1:
                    a1 += tl.load(wb + IC * KK).to(tl.float32) * xv
                if OG > 2:
                    a2 += tl.load(wb + 2 * IC * KK).to(tl.float32) * xv
                if OG > 3:
                    a3 += tl.load(wb + 3 * IC * KK).to(tl.float32) * xv
                if OG > 4:
                    a4 += tl.load(wb + 4 * IC * KK).to(tl.float32) * xv
                if OG > 5:
                    a5 += tl.load(wb + 5 * IC * KK).to(tl.float32) * xv
                if OG > 6:
                    a6 += tl.load(wb + 6 * IC * KK).to(tl.float32) * xv
                if OG > 7:
                    a7 += tl.load(wb + 7 * IC * KK).to(tl.float32) * xv
    if HAS_BIAS:
        bb = BIAS + g * OGT + OGOFF
        a0 += tl.load(bb)
        if OG > 1:
            a1 += tl.load(bb + 1)
        if OG > 2:
            a2 += tl.load(bb + 2)
        if OG > 3:
            a3 += tl.load(bb + 3)
        if OG > 4:
            a4 += tl.load(bb + 4)
        if OG > 5:
            a5 += tl.load(bb + 5)
        if OG > 6:
            a6 += tl.load(bb + 6)
        if OG > 7:
            a7 += tl.load(bb + 7)
    yb = Y + (ng * OGT + OGOFF) * (OH * OW if COMPACT else P)
    if COMPACT:
        # the output plane is a sub-rectangle of the input plane: drop the
        # KH-1 / KW-1 rows and columns the flat index still computes
        oidx = rr * OW + c
        sm = (rr < OH) & (c < OW)
        tl.store(yb + oidx, a0.to(Y.type.element_ty), mask=sm)
        if OG > 1:
            tl.store(yb + OH * OW + oidx, a1.to(Y.type.element_ty), mask=sm)
        if OG > 2:
            tl.store(yb + 2 * OH * OW + oidx, a2.to(Y.type.element_ty), mask=sm)
        if OG > 3:
            tl.store(yb + 3 * OH * OW + oidx, a3.to(Y.type.element_ty), mask=sm)
        if OG > 4:
            tl.store(yb + 4 * OH * OW + oidx, a4.to(Y.type.element_ty), mask=sm)
        if OG > 5:
            tl.store(yb + 5 * OH * OW + oidx, a5.to(Y.type.element_ty), mask=sm)
        if OG > 6:
            tl.store(yb + 6 * OH * OW + oidx, a6.to(Y.type.element_ty), mask=sm)
        if OG > 7:
            tl.store(yb + 7 * OH * OW + oidx, a7.to(Y.type.element_ty), mask=sm)
    else:
        tl.store(yb + idx, a0.to(Y.type.element_ty))
        if OG > 1:
            tl.store(yb + P + idx, a1.to(Y.type.element_ty))
        if OG > 2:
            tl.store(yb + 2 * P + idx, a2.to(Y.type.element_ty))
        if OG > 3:
            tl.store(yb + 3 * P + idx, a3.to(Y.type.element_ty))
        if OG > 4:
            tl.store(yb + 4 * P + idx, a4.to(Y.type.element_ty))
        if OG > 5:
            tl.store(yb + 5 * P + idx, a5.to(Y.type.element_ty))
        if OG > 6:
            tl.store(yb + 6 * P + idx, a6.to(Y.type.element_ty))
        if OG > 7:
            tl.store(yb + 7 * P + idx, a7.to(Y.type.element_ty))


def fwd_group_flatg(input, weight, bias, pad_h, pad_w, oh, ow, groups):
    """wave204: flat group taps, any pad <= (k-1)/2 and any 3/5/7 x 3/5/7 k.

    Same guarded flat copy and constant tap offsets as fwd_group_flatn; the
    flat index covers the input plane and the store mask drops the rows and
    columns outside the output rectangle.  OG 9..16 runs ceil(og/8) passes,
    each with at most eight accumulators.
    FLAGGEMS_SPACEMIT_CONV_GFG=0 pins the old route, GFG_CHUNK overrides the
    block width.
    """
    n, c, ih, iw = input.shape
    oc = weight.shape[0]
    cg = c // groups
    og = oc // groups
    kh, kw = weight.shape[2], weight.shape[3]
    p = ih * iw
    # deepest tap excursion past a plane edge: PH rows and PW columns on
    # either side, plus one 64-element block of alignment
    guard = (((max(pad_h, kh - 1 - pad_h) * iw + max(pad_w, kw - 1 - pad_w)
               + 64 + 63) // 64) * 64)
    if not input.is_contiguous():
        input = input.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    if bias is not None and not bias.is_contiguous():
        bias = bias.contiguous()
    numel = n * groups * cg * p
    # wave213: 16-bit operands keep a 16-bit guarded stack; the kernel widens
    # on load, so nothing else changes.
    pd = input.dtype
    xp = _dx_guard_buffer(input.device, pd, numel, guard)
    with torch_device_fn.device(input.device):
        _dx_guard_copy(input, xp[guard:guard + numel])
    compact = oh != ih or ow != iw
    y = torch.empty((n, oc, oh, ow), dtype=pd, device=input.device)
    pp = 1 << (p.bit_length() - 1)
    chunk = int(os.environ.get("FLAGGEMS_SPACEMIT_CONV_GFG_CHUNK", "0"))
    if chunk <= 0:
        # wave213: same 1536 px boundary as flatn.  flatg 34x34 6.14 -> 5.41
        # f16 and 6.74 -> 5.81 f32; 40x40 goes the other way, 6.97 -> 6.15 f16
        # and 7.81 -> 6.87 f32.
        chunk = 512 if p <= 1536 else 1024
    chunk = min(chunk, pp)
    for off in range(0, og, 8):
        cnt = min(8, og - off)
        with torch_device_fn.device(input.device):
            _fwd_flatg_kernel[(n * groups, triton.cdiv(p, chunk))](
                xp,
                weight,
                bias if bias is not None else weight,
                y,
                G=groups,
                OGT=og,
                OG=cnt,
                OGOFF=off,
                IC=cg,
                P=p,
                IW=iw,
                IH=ih,
                OH=oh,
                OW=ow,
                PH=pad_h,
                PW=pad_w,
                KH=kh,
                KW=kw,
                CHUNK=chunk,
                COMPACT=compact,
                HAS_BIAS=(bias is not None),
                GUARD=guard,
                num_warps=2,
            )
    return y


def fwd_group_flat4(input, weight, bias, pad_h, pad_w, oh, ow, groups):
    """wave190: OG == 4, 3x3, pad <= 1, IH/IW powers of two, f32 only."""
    n, c, ih, iw = input.shape
    oc = weight.shape[0]
    cg = c // groups
    kh, kw = weight.shape[2], weight.shape[3]
    pt = kh - 1
    # one extra guard row: with PH < PT the right-edge taps of the last output
    # row land one element past the plane without it
    ls = (ih + 2 * pt + 1) * iw
    rb = max(1, 512 // iw)
    while rb > 1 and ih % rb:
        rb //= 2
    if not input.is_contiguous():
        input = input.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    if bias is not None and not bias.is_contiguous():
        bias = bias.contiguous()
    xp = torch.empty((n * groups, cg, ls), dtype=torch.float32,
                     device=input.device)
    n_el = xp.numel()
    with torch_device_fn.device(input.device):
        _fill_scalar_kernel[(triton.cdiv(n_el, 8192),)](xp, n_el, 0.0,
                                                        BLOCK=8192)
        _dx_halo_copy_kernel[(n * groups * cg, triton.cdiv(ih, min(ih, 32)))](
            input,
            xp,
            PT=pt,
            PL=0,
            IH=ih,
            IW=iw,
            W2=iw,
            LS=ls,
            RB=min(ih, 32),
            BW=iw,
            EXACT=True,
            num_warps=2,
        )
    y = torch.empty((n, oc, oh, ow), dtype=torch.float32, device=input.device)
    with torch_device_fn.device(input.device):
        _fwd_flat4_kernel[(n * groups, ih // rb)](
            xp,
            weight,
            bias if bias is not None else weight,
            y,
            G=groups,
            IC=cg,
            IH=ih,
            IW=iw,
            LS=ls,
            PT=pt,
            PH=pad_h,
            PW=pad_w,
            KH=kh,
            KW=kw,
            RB=rb,
            HAS_BIAS=(bias is not None),
            num_warps=2,
        )
        _fwd_flat4_border_kernel[(n * groups, 4)](
            xp,
            weight,
            bias if bias is not None else weight,
            y,
            G=groups,
            IC=cg,
            IH=ih,
            IW=iw,
            LS=ls,
            PT=pt,
            PH=pad_h,
            PW=pad_w,
            KH=kh,
            KW=kw,
            HAS_BIAS=(bias is not None),
            num_warps=1,
        )
    return y


def fwd_group_tap(input, weight, bias, pad_h, pad_w, oh, ow, groups):
    """Grouped conv forward as a tap gather over a padded input plane (wave189).

    Every existing route for a thin group (CG <= 16) is the dense
    block-diagonal rewrite: 16x the MACs at CG=4 (302M against 18.9M at
    (8,64,32,32) g16 oc64) and a tap kernel that streams the full C channel
    axis per tap.  Here one program owns (sample, group, RB rows); the acc is
    (OGP, RB, BW), each tap loads the padded input plane once per IC channel
    and broadcasts it over the OGP output rows of the group, so only the real
    MACs are issued and the input is read 9 taps deep instead of C deep.

    The plane is built by the same fill + row copy pair as the dX halo: F.pad
    costs 16.3 ms at (8,64,32,32) because the generic pad kernel scalarises
    the 34-wide rows, while the fill+copy pair measures 0.9 ms there and
    5.1 ms at 56x56.

    Gate (caller checks it): stride 1, dilation 1, k = kh x kw in 3/5/7 x
    3/5/7 at pad <= (k-1)/2, CG in {2,3,4,6,8,16}, 2 <= OG <= 16, f32.
    """
    n, c, ih, iw = input.shape
    oc = weight.shape[0]
    cg = c // groups
    og = oc // groups
    # wave190: flat 1-D tap route (see _fwd_flat4_kernel) for OG == 4 on
    # power-of-two planes.  wave197 kept this branch first: the masked flat
    # kernel below ties it at 64x64 (23.79 against 23.52) and is 4% behind at
    # 32x32, so there is nothing to gain by taking these cells over.
    # wave202: with the guarded build on, the flatn kernel below takes these
    # cells anyway - flat4's border kernel alone costs 2.8 ms at 32x32 against
    # a 3.6 ms tap kernel.  FLAGGEMS_SPACEMIT_CONV_GFN_GUARD=0 keeps flat4.
    if (
        og == 4
        and cg >= 4
        and weight.shape[2] == 3
        and weight.shape[3] == 3
        and ih == triton.next_power_of_2(ih)
        and iw == triton.next_power_of_2(iw)
        and ih >= 16
        and iw >= 16
        and pad_h == 1
        and pad_w == 1
        and input.dtype == torch.float32
        and os.environ.get("FLAGGEMS_SPACEMIT_CONV_GF4", "1") != "0"
        and os.environ.get("FLAGGEMS_SPACEMIT_CONV_GFN_GUARD", "1") == "0"
    ):
        return fwd_group_flat4(input, weight, bias, pad_h, pad_w, oh, ow,
                               groups)
    # wave197: flat taps for OG 2..8 on any plane size, k = 3/5/7 at
    # pad = (k-1)/2 (same-size); everything this branch does not take still
    # has 3x3 / pad <= 1 / f32 as its envelope.
    khw = weight.shape[2]
    kww = weight.shape[3]
    if (
        2 <= og <= 8
        and khw == kww
        and khw in (3, 5, 7)
        and ih >= 8
        and iw >= 8
        and pad_h == pad_w == (khw - 1) // 2
        and input.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and os.environ.get("FLAGGEMS_SPACEMIT_CONV_GFN", "1") != "0"
    ):
        return fwd_group_flatn(input, weight, bias, pad_h, pad_w, oh, ow,
                               groups)
    # wave204: flat taps for the geometries flatn does not cover - pad below
    # the centre (the output plane is a sub-rectangle of the input plane),
    # non-square 3x5 / 5x3 / 3x7 kernels, and OG 9..16 in two 8-accumulator
    # passes.  Same guarded flat copy; the flat index stays on the input
    # plane, so every tap offset is still a constant.
    khg = weight.shape[2]
    kwg = weight.shape[3]
    if (
        2 <= og <= 16
        and khg in (3, 5, 7)
        and kwg in (3, 5, 7)
        and ih >= 8
        and iw >= 8
        and 0 <= pad_h <= (khg - 1) // 2
        and 0 <= pad_w <= (kwg - 1) // 2
        and input.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and os.environ.get("FLAGGEMS_SPACEMIT_CONV_GFG", "1") != "0"
    ):
        return fwd_group_flatg(input, weight, bias, pad_h, pad_w, oh, ow,
                               groups)
    ogp = triton.next_power_of_2(og)
    w2 = iw + 2 * pad_w
    bw = triton.next_power_of_2(max(iw, ow))
    rb = max(1, min(2048 // (ogp * bw), triton.next_power_of_2(ih)))
    ls = (ih + 2 * pad_h) * w2 + bw + 8
    if not input.is_contiguous():
        input = input.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    if bias is not None and not bias.is_contiguous():
        bias = bias.contiguous()
    xp = torch.empty((n * groups, cg, ls), dtype=torch.float32,
                     device=input.device)
    n_el = xp.numel()
    ihp = triton.next_power_of_2(ih)
    exact = ihp == ih and bw == iw
    with torch_device_fn.device(input.device):
        _fill_scalar_kernel[(triton.cdiv(n_el, 8192),)](xp, n_el, 0.0,
                                                        BLOCK=8192)
        _dx_halo_copy_kernel[(n * groups * cg,
                              triton.cdiv(ih, min(ihp, 32)))](
            input,
            xp,
            PT=pad_h,
            PL=pad_w,
            IH=ih,
            IW=iw,
            W2=w2,
            LS=ls,
            RB=min(ihp, 32),
            BW=bw,
            EXACT=exact,
            num_warps=2,
        )
    y = torch.empty((n, oc, oh, ow), dtype=torch.float32, device=input.device)
    with torch_device_fn.device(input.device):
        _fwd_group_tap_kernel[(n * groups, triton.cdiv(oh, rb))](
            xp,
            weight,
            bias if bias is not None else weight,
            y,
            G=groups,
            OG=og,
            OGP=ogp,
            IC=cg,
            OH=oh,
            OW=ow,
            W2=w2,
            LS=ls,
            KH=weight.shape[2],
            KW=weight.shape[3],
            DH=1,
            DW=1,
            RB=rb,
            BW=bw,
            HAS_BIAS=(bias is not None),
            num_warps=2,
        )
    return y


@libentry()
@triton.jit
def fused_im2col_bmm_kernel(
    input_ptr,
    weight_ptr,
    bias_ptr,
    output_ptr,
    im2col_buf_ptr,
    N,
    C,
    IH,
    IW,
    KH,
    KW,
    OC,
    stride_h,
    stride_w,
    pad_h,
    pad_w,
    dilation_h,
    dilation_w,
    OH,
    OW,
    GEMM_M,
    GEMM_K,
    KK,
    input_stride_n,
    input_stride_h,
    input_stride_w,
    input_stride_c,
    im2col_stride_n,
    im2col_stride_m,
    im2col_stride_k,
    weight_stride_oc,
    weight_stride_k,
    output_stride_n,
    output_stride_oc,
    output_stride_m,
    NUM_IM2COL_BLOCKS: tl.constexpr,
    NUM_BMM_TILES_PER_BATCH: tl.constexpr,
    NUM_TILES_N: tl.constexpr,
    BLOCK_SIZE_C: tl.constexpr,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SUB_BLK_M: tl.constexpr,
    MICRO_M: tl.constexpr,
    MICRO_K: tl.constexpr,
    MICRO_N: tl.constexpr,
):
    pid = tl.program_id(0)
    n_im2col = pid // (OH * OW)
    ohow = pid % (OH * OW)
    oh = ohow // OW
    ow = ohow % OW
    window_h = oh * stride_h - pad_h
    window_w = ow * stride_w - pad_w
    bmm_pid = tl.maximum(pid - NUM_IM2COL_BLOCKS, 0)
    pid_b = bmm_pid // NUM_BMM_TILES_PER_BATCH
    local_tile = bmm_pid % NUM_BMM_TILES_PER_BATCH
    pid_m = local_tile // NUM_TILES_N
    pid_n = local_tile % NUM_TILES_N
    block_m = pid_m * TILE_M
    block_n = pid_n * TILE_N
    bar = smt.global_mbarrier(0)
    is_im2col = pid < NUM_IM2COL_BLOCKS

    if is_im2col:
        input_block_ptr = tl.make_block_ptr(
            base=input_ptr,
            shape=(N, IH, IW, C),
            strides=(input_stride_n, input_stride_h, input_stride_w, input_stride_c),
            offsets=(n_im2col, 0, 0, 0),
            block_shape=(1, 1, 1, BLOCK_SIZE_C),
            order=(3, 2, 1, 0),
        )
        output_col_base_ptr = tl.make_block_ptr(
            base=im2col_buf_ptr,
            shape=(N, GEMM_M, GEMM_K),
            strides=(im2col_stride_n, im2col_stride_m, im2col_stride_k),
            offsets=(n_im2col, ohow, 0),
            block_shape=(1, 1, BLOCK_SIZE_C),
            order=(2, 1, 0),
        )

        for kh in range(KH):
            for kw in range(KW):
                h = window_h + kh * dilation_h
                w = window_w + kw * dilation_w
                valid_h = (h >= 0) & (h < IH)
                valid_w = (w >= 0) & (w < IW)
                valid = valid_h & valid_w
                for c_start in range(0, C, BLOCK_SIZE_C):
                    if valid:
                        input_ptr_cur = tl.advance(input_block_ptr, (0, h, w, c_start))
                        vals = tl.load(input_ptr_cur, boundary_check=(0, 1, 2, 3))
                        vals = tl.reshape(vals, (1, 1, BLOCK_SIZE_C))
                    else:
                        vals = tl.zeros(
                            (1, 1, BLOCK_SIZE_C), dtype=input_ptr.dtype.element_ty
                        )
                    col_idx = c_start * KK + kh * KW + kw
                    output_ptr_cur = tl.advance(output_col_base_ptr, (0, 0, col_idx))
                    tl.store(output_ptr_cur, vals, boundary_check=(0, 1, 2))
        smt.barrier_arrive(bar)

    else:
        if pid == NUM_IM2COL_BLOCKS:
            smt.barrier_set_expect(bar, NUM_IM2COL_BLOCKS)

        smt.barrier_wait(bar)
        a_ptr = tl.make_block_ptr(
            base=im2col_buf_ptr,
            shape=(N, GEMM_M, GEMM_K),
            strides=(im2col_stride_n, im2col_stride_m, im2col_stride_k),
            offsets=(pid_b, block_m, 0),
            block_shape=(1, TILE_M, TILE_K),
            order=(2, 1, 0),
        )

        b_ptr = tl.make_block_ptr(
            base=weight_ptr,
            shape=(OC, GEMM_K),
            strides=(weight_stride_oc, weight_stride_k),
            offsets=(block_n, 0),
            block_shape=(TILE_N, TILE_K),
            order=(1, 0),
        )

        if HAS_BIAS:
            bias_block_ptr = tl.make_block_ptr(
                base=bias_ptr,
                shape=(OC,),
                strides=(1,),
                offsets=(block_n,),
                block_shape=(TILE_N,),
                order=(0,),
            )
            bias_vals = tl.load(bias_block_ptr, boundary_check=(0,))
        output_ptr = output_ptr + pid_b * output_stride_n

        a_tile = tl.load(a_ptr, boundary_check=(0, 1, 2))
        a_tile = tl.trans(tl.reshape(a_tile, (TILE_M, TILE_K)))
        b_descriptor_load = smt.descriptor_load(b_ptr, (0, 0))
        b = smt.view(b_descriptor_load, (0, 0), (TILE_N, TILE_K), (MICRO_N, MICRO_K))
        sub_num = (min(TILE_M, GEMM_M - TILE_M * pid_m) + SUB_BLK_M - 1) // SUB_BLK_M
        for s in smt.parallel(0, sub_num):
            a = smt.view(
                a_tile, (0, s * SUB_BLK_M), (TILE_K, SUB_BLK_M), (MICRO_K, MICRO_M)
            )
            acc = smt.dot(b, a)
            acc = smt.view(acc, (0, 0), (TILE_N, SUB_BLK_M), (1, 1))
            if HAS_BIAS:
                acc += bias_vals[:, None]
            acc = acc.to(output_ptr.dtype.element_ty)
            o_ptr = tl.make_block_ptr(
                base=output_ptr,
                shape=(OC, GEMM_M),
                strides=(output_stride_oc, output_stride_m),
                offsets=(block_n, block_m + s * SUB_BLK_M),
                block_shape=(TILE_N, SUB_BLK_M),
                order=(1, 0),
            )
            tl.store(o_ptr, acc, boundary_check=(0, 1))


def conv2d(input, weight, bias=None, padding=0, stride=1, dilation=1, groups=1):
    logger.debug("GEMS_SPACEMIT CONV2D")

    N, C, H, W = input.shape
    OC, _, KH, KW = weight.shape

    str_h, str_w = (stride, stride) if isinstance(stride, int) else stride
    pad_h, pad_w = (padding, padding) if isinstance(padding, int) else padding
    dil_h, dil_w = (dilation, dilation) if isinstance(dilation, int) else dilation

    OH = (H + 2 * pad_h - dil_h * (KH - 1) - 1) // str_h + 1
    OW = (W + 2 * pad_w - dil_w * (KW - 1) - 1) // str_w + 1

    # wave54: a direct output-stationary convolution is 4.3-8.9x faster than the
    # fused im2col+bmm path on stride-1 f32 (bit-identical f32 accumulate order:
    # exact vs the vendor path on every shape measured).  Opt out with
    # FLAGGEMS_SPACEMIT_CONV_FAST=0.
    # wave69: conv_fast_applies() still rejects dilation != 1 for the shared
    # kernels, but the shifted-tap route handles it (the tap base becomes
    # kh*DIL*IW + kw*DIL), so a dilated square 3x3/5x5 stride-1 conv enters
    # conv2d_direct through its own gate.  FLAGGEMS_SPACEMIT_CONV_TAP9=0 or
    # FLAGGEMS_SPACEMIT_CONV_DIL=0 keeps the vendor path.
    from .conv2d_fast import (conv2d_direct, conv_fast_applies,
                              conv_fast_enabled, conv_phase_applies,
                              conv_1px_applies, conv_1x1_dense_applies,
                              conv_mp_applies, conv_mp_g_applies)

    dil_tap = (dil_h == dil_w and dil_h > 1 and groups == 1
               and KH == KW and KH in (3, 5, 7) and str_h == 1 and str_w == 1
               and 3 <= C <= 512 and 32 <= OC <= 512 and OH * OW >= 16
               and (KH == 3 or dil_h > 1
                    or os.environ.get("FLAGGEMS_SPACEMIT_CONV_TAP25", "0") == "1")
               and os.environ.get("FLAGGEMS_SPACEMIT_CONV_DIL", "1") != "0")
    # wave70: dilated depthwise has no fast route at all - conv_fast_applies()
    # rejects dilation, so it falls to the official im2col+bmm path, which at
    # (1,64,56,56) 5x5 d2 measures ~280 ms.  The depthwise kernel only needed
    # the tap offset to carry the dilation (kh*DILH / kw*DILW); both strides and
    # any square or non-square dilation stay expressible.  Floor as the f32
    # depthwise gate.
    dil_dwise = (groups == C == OC and (dil_h != 1 or dil_w != 1)
                 and N * OC * OH * OW * KH * KW >= (1 << 14) and OW >= 4
                 and os.environ.get("FLAGGEMS_SPACEMIT_CONV_DW_DIL", "1") != "0")
    # wave71: dilated and strided at once - the phase planes keep m affine
    dil_phase = (dil_h == dil_w and dil_h > 1 and groups == 1
                 and (str_h > 1 or str_w > 1)
                 and conv_phase_applies(N, C, OC, OH, OW, KH, KW, str_h, str_w))
    if conv_fast_enabled() and (dil_tap or dil_phase or dil_dwise
                                or conv_1px_applies(N, C, OC, OH, OW, KH, KW,
                                                    groups)
                                or conv_mp_applies(N, C, OC, OH, OW, KH, KW,
                                                   str_h, str_w, H, W,
                                                   dil_h, dil_w, groups)
                                or conv_mp_g_applies(N, C, OC, OH, OW, KH, KW,
                                                     str_h, str_w, H, W,
                                                     dil_h, dil_w, groups)
                                or conv_1x1_dense_applies(N, C, OC, OH, OW,
                                                          str_h, str_w, H, W,
                                                          KH, KW, pad_h, pad_w,
                                                          groups)
                                or conv_fast_applies(input, weight, stride, dilation, groups)):
        return conv2d_direct(input, weight, bias, pad_h, pad_w, OH, OW,
                             SH=str_h, SW=str_w, groups=groups,
                             dil_h=dil_h, dil_w=dil_w)

    GEMM_M = OH * OW
    KK = KH * KW
    GEMM_K = C * KK

    im2col_buf = torch.empty(
        (N, GEMM_M, GEMM_K), dtype=input.dtype, device=input.device
    )

    output = torch.empty((N, OC, OH, OW), dtype=input.dtype, device=input.device)

    input_nhwc = input.permute(0, 2, 3, 1).contiguous()
    weight_flat = weight.view(OC, -1).contiguous()

    NUM_IM2COL_BLOCKS = N * OH * OW

    TILE_M = 128
    TILE_N = 128
    TILE_K = triton.next_power_of_2(GEMM_K)
    BLOCK_SIZE_C = 32
    SUB_BLK_M = 32
    MICRO_M = 8
    MICRO_K = 8
    MICRO_N = 16

    num_tiles_m = triton.cdiv(GEMM_M, TILE_M)
    num_tiles_n = triton.cdiv(OC, TILE_N)
    NUM_BMM_TILES_PER_BATCH = num_tiles_m * num_tiles_n
    NUM_BMM_BLOCKS = N * NUM_BMM_TILES_PER_BATCH

    total_blocks = NUM_IM2COL_BLOCKS + NUM_BMM_BLOCKS
    grid = (total_blocks,)

    if bias is not None:
        bias_ptr = bias.contiguous()
    else:
        bias_ptr = torch.empty(0, device=input.device, dtype=input.dtype)

    output_3d = output.view(N, OC, GEMM_M)

    with torch_device_fn.device(input.device):
        fused_im2col_bmm_kernel[grid](
            input_nhwc,
            weight_flat,
            bias_ptr,
            output_3d,
            im2col_buf,
            N,
            C,
            H,
            W,
            KH,
            KW,
            OC,
            str_h,
            str_w,
            pad_h,
            pad_w,
            dil_h,
            dil_w,
            OH,
            OW,
            GEMM_M,
            GEMM_K,
            KK,
            input_nhwc.stride(0),
            input_nhwc.stride(1),
            input_nhwc.stride(2),
            input_nhwc.stride(3),
            im2col_buf.stride(0),
            im2col_buf.stride(1),
            im2col_buf.stride(2),
            weight_flat.stride(0),
            weight_flat.stride(1),
            output_3d.stride(0),
            output_3d.stride(1),
            output_3d.stride(2),
            NUM_IM2COL_BLOCKS=NUM_IM2COL_BLOCKS,
            NUM_BMM_TILES_PER_BATCH=NUM_BMM_TILES_PER_BATCH,
            NUM_TILES_N=num_tiles_n,
            BLOCK_SIZE_C=BLOCK_SIZE_C,
            TILE_M=TILE_M,
            TILE_N=TILE_N,
            TILE_K=TILE_K,
            HAS_BIAS=(bias is not None),
            SUB_BLK_M=SUB_BLK_M,
            MICRO_M=MICRO_M,
            MICRO_K=MICRO_K,
            MICRO_N=MICRO_N,
        )

    return output
