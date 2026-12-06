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


@libentry()
@triton.jit
def _dw_flat3_kernel(DYP, XP, OUT, G: tl.constexpr, OG: tl.constexpr,
                     IC: tl.constexpr, W2: tl.constexpr, CHUNK: tl.constexpr,
                     LQ: tl.constexpr, TB: tl.constexpr, LQX: tl.constexpr,
                     N: tl.constexpr):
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
            dv = tl.load(db + c0 + idx)
            a0 += tl.load(xb + c0 + idx - 1) * dv
            a1 += tl.load(xb + c0 + idx) * dv
            a2 += tl.load(xb + c0 + idx + 1) * dv
            a3 += tl.load(xb + c0 + idx + W2 - 1) * dv
            a4 += tl.load(xb + c0 + idx + W2) * dv
            a5 += tl.load(xb + c0 + idx + W2 + 1) * dv
            a6 += tl.load(xb + c0 + idx + 2 * W2 - 1) * dv
            a7 += tl.load(xb + c0 + idx + 2 * W2) * dv
            a8 += tl.load(xb + c0 + idx + 2 * W2 + 1) * dv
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


def dw_flat_taps(x, out_grad, in_n, ic, ih, iw, kh, kw, ph, pw, groups,
                 chunk=256):
    """dW of a 3x3 stride-1 pad-1 grouped conv from padded planes (wave192).

    ``x`` is the f32 conv input, ``out_grad`` the f32 upstream gradient.  Both
    are copied into planes of width W2 = IW + 2*PW and height IH + 2*PH, the
    whole plane zeroed first so the taps need no mask.
    """
    og = out_grad.shape[1] // groups
    xc = x if x.is_contiguous() else x.contiguous()
    dy = out_grad if out_grad.is_contiguous() else out_grad.contiguous()
    w2 = iw + 2 * pw
    lq = triton.cdiv((ih + 2 * ph) * w2, chunk) * chunk
    lqx = lq + kh * w2 + 64
    gn = in_n * groups
    xp = torch.empty((gn * ic, lqx), dtype=torch.float32, device=x.device)
    dyp = torch.empty((gn * og, lqx), dtype=torch.float32, device=dy.device)
    blk = triton.next_power_of_2(ih * iw)
    with torch_device_fn.device(x.device):
        _fill_scalar_kernel[(triton.cdiv(xp.numel(), 8192),)](
            xp, xp.numel(), 0.0, BLOCK=8192)
        _fill_scalar_kernel[(triton.cdiv(dyp.numel(), 8192),)](
            dyp, dyp.numel(), 0.0, BLOCK=8192)
        _dw_plane_copy_kernel[(gn * ic,)](
            xc, xp, IH=ih, IW=iw, W2=w2, COLP=pw, ROFF=kh - 1 + ph,
            DROW=lqx, BLOCK=blk)
        _dw_plane_copy_kernel[(gn * og,)](
            dy, dyp, IH=ih, IW=iw, W2=w2, COLP=pw, ROFF=ph, DROW=lqx,
            BLOCK=blk)
    out = torch.empty((groups * og, ic * 9), dtype=torch.float32,
                      device=x.device)
    with torch_device_fn.device(x.device):
        _dw_flat3_kernel[(groups, og * ic)](
            dyp, xp, out, G=groups, OG=og, IC=ic, W2=w2, CHUNK=chunk, LQ=lq,
            TB=(kh - 1 - ph) * w2, LQX=lqx, N=in_n, num_warps=4)
    return out.reshape(groups * og, ic, 3, 3)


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
    """
    p = tl.program_id(0)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(SRC + p * SN + i)
    tl.store(DST + p * DN + DOFF + i, v)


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
# re-read KH*KW times, so a chunk of 512 floats (2 KB) stays in L1 and measures
# 7.2 ms at 32x32 against 15.2 for the whole 1024-element plane.
@triton.jit
def _dx_flat4_kernel(
    DY, W, DX,
    G: tl.constexpr, OG: tl.constexpr, IC: tl.constexpr,
    P: tl.constexpr, IW: tl.constexpr, LS: tl.constexpr,
    PT: tl.constexpr, PH: tl.constexpr, PW: tl.constexpr,
    KH: tl.constexpr, KW: tl.constexpr, CHUNK: tl.constexpr,
):
    ng = tl.program_id(0)
    g = ng % G
    idx = tl.program_id(1) * CHUNK + tl.arange(0, CHUNK)
    dbase = DY + ng * OG * LS
    a0 = tl.zeros((CHUNK,), tl.float32)
    a1 = tl.zeros((CHUNK,), tl.float32)
    a2 = tl.zeros((CHUNK,), tl.float32)
    a3 = tl.zeros((CHUNK,), tl.float32)
    c = idx & (IW - 1)
    for ky in tl.static_range(KH):
        for kx in tl.static_range(KW):
            off = (PT + PH - ky) * IW + (PW - kx)
            mf = c >= 0
            if kx > PW:
                mf = c >= (kx - PW)
            elif kx < PW:
                mf = c < IW - (PW - kx)
            mf = mf.to(tl.float32)
            for o in range(OG):
                dv = tl.load(dbase + o * LS + idx + off)
                if kx != PW:
                    dv = dv * mf
                wb = W + ((g * OG + o) * IC) * (KH * KW) + ky * KW + kx
                a0 += tl.load(wb) * dv
                a1 += tl.load(wb + KH * KW) * dv
                a2 += tl.load(wb + 2 * KH * KW) * dv
                a3 += tl.load(wb + 3 * KH * KW) * dv
    db = DX + ng * IC * P
    tl.store(db + idx, a0)
    tl.store(db + P + idx, a1)
    tl.store(db + 2 * P + idx, a2)
    tl.store(db + 3 * P + idx, a3)


def dx_flat4(out_grad, weight, in_n, ic, ih, iw, kh, kw, ph, pw, groups,
             out_dtype):
    """Grouped same-size conv input gradient as flat 1-D taps (wave191).

    Gate (caller checks it): IC == 4, stride 1, dilation 1, OH == IH,
    OW == IW, IH*IW a power of two in [256, 4096], pad == k // 2, f32.
    """
    og = out_grad.shape[1] // groups
    p = ih * iw
    pt = kh - 1
    ls = (pt + ih + kh) * iw + kw * 2
    dy = out_grad
    if dy.dtype is not torch.float32:
        dy = dy.float()
    if not dy.is_contiguous():
        dy = dy.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    dyp = torch.empty((in_n * groups, og, ls), dtype=torch.float32,
                      device=out_grad.device)
    with torch_device_fn.device(out_grad.device):
        n_el = dyp.numel()
        _fill_scalar_kernel[(triton.cdiv(n_el, 8192),)](dyp, n_el, 0.0,
                                                        BLOCK=8192)
        blk = min(p, 2048)
        _flat_copy_kernel[(in_n * groups * og, p // blk)](
            dyp, dy, DN=ls, SN=p, DOFF=pt * iw, BLOCK=blk, num_warps=2)
    dx = torch.empty((in_n, groups * ic, ih, iw), dtype=out_dtype,
                     device=out_grad.device)
    chunk = min(1024, max(128, p // 2))
    with torch_device_fn.device(out_grad.device):
        _dx_flat4_kernel[(in_n * groups, p // chunk)](
            dyp, weight, dx,
            G=groups, OG=og, IC=ic, P=p, IW=iw, LS=ls, PT=pt, PH=ph, PW=pw,
            KH=kh, KW=kw, CHUNK=chunk, num_warps=2)
    return dx


def dx_direct(out_grad, weight, in_n, ic, ih, iw, kh, kw, ph, pw, dh, dw,
              groups, out_dtype):
    """Input gradient of a same-size grouped conv without cols/fold.

    Gate (caller checks it): stride 1, OH == IH, OW == IW, OG > 1, sizes fit.
    """
    og = out_grad.shape[1] // groups
    p = ih * iw
    # wave191: flat 1-D tap route.  The broadcast kernel below measures
    # 0.4-0.7 GB/s because `wv[:, None, None] * dv[None, :, :]` is a weight
    # broadcast, while a 1-D accumulator with a scalar weight runs at 5-6 GB/s.
    # FLAGGEMS_SPACEMIT_CONV_DX_FLAT4=0 restores the block kernel.
    if (
        os.environ.get("FLAGGEMS_SPACEMIT_CONV_DX_FLAT4", "1") != "0"
        and 1 < og <= 4
        and ic == 4
        and dh == 1
        and dw == 1
        and out_dtype is torch.float32
        and 256 <= p <= 4096
        and p == triton.next_power_of_2(p)
        and iw >= 8
        and ph == kh // 2
        and pw == kw // 2
        and 3 <= kh <= 7
    ):
        return dx_flat4(out_grad, weight, in_n, ic, ih, iw, kh, kw, ph, pw,
                        groups, out_dtype)
    acc_dtype = (
        torch.float32
        if out_dtype in (torch.float16, torch.bfloat16)
        else out_dtype
    )
    dy = out_grad if out_grad.dtype == acc_dtype else out_grad.to(acc_dtype)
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
    dx = torch.empty((in_n, groups * ic, ih, iw), dtype=out_dtype,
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

    Gate (caller checks it): 3x3 stride 1, dilation 1, CG in {2,4,8},
    2 <= OG <= 16, f32.
    """
    n, c, ih, iw = input.shape
    oc = weight.shape[0]
    cg = c // groups
    og = oc // groups
    # wave190: flat 1-D tap route (see _fwd_flat4_kernel) for OG == 4 on
    # power-of-two planes; every other geometry keeps the wave189 kernel.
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
    ):
        return fwd_group_flat4(input, weight, bias, pad_h, pad_w, oh, ow,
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
