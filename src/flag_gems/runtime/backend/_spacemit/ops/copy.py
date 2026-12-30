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
from math import gcd

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# Direct-kernel fast path for copy_ (campaign 1011night). The generic pointwise
# `_copy_kernel` runs at ~0.73 GB/s on K3 (2048x2048 fp32: 46 ms); the direct
# kernel reaches ~19.6 GB/s (1.7 ms) for same-dtype contiguous copies, and since
# wave227 the same kernel also carries dtype casts (a plain store converts), so
# a contiguous cast copy is 1.5-4.2 ms instead of 43-50. The direct kernel also
# takes two dense tensors that share a stride pattern (a transposed destination
# fed by a transposed source, or to()'s preserve-format output) by walking both
# through flat storage-order views. The generic implementation is kept for every
# other case (broadcast, two differently strided sides, alias handling, fill
# values, and the dtypes outside _CAST_DTYPES).
_BLOCK = 8192

_ALLOWED_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
    torch.bool,
)

# wave227: dtype casts on the direct kernel.  Measured on this backend, 4.19M
# elements, every contiguous cast pair costs 43-50 ms through the pointwise
# kernel (one int64 address vector per element; rank-2 destinations scalarise
# outright) against 1.5-4.2 ms with the direct kernel.  A plain tl.store already
# converts, so the kernel needs no cast of its own - except to bool, where the
# backend truncates bits instead of comparing against zero.
#
# The cast set is the 8 dtypes the wave227 all-pairs matrix verified (65536
# elements per pair, NaN/inf/-0/subnormals in the first lanes).  int16/uint16 and
# the remaining torch dtypes keep the pointwise path for casts; same-dtype
# copies still use _ALLOWED_DTYPES.  Some admitted pairs are not what aten does -
# float64 -> 8-bit integers and floats -> uint8 saturate/wrap differently - but
# the pointwise path produces the identical words there (measured: 0 differing
# words in all 9 such pairs), so routing them changes no value, only the time.
_CAST_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
    torch.int8,
    torch.uint8,
    torch.int32,
    torch.int64,
)


# These pairs do not survive the switch: the two paths disagree on the result
# itself (measured end to end through the entry, 4.19M elements).  float64 ->
# int8/uint8 rounds to nearest where the pointwise path truncates, float16/
# bfloat16/float32 -> uint8 clamps negatives where the pointwise path wraps.
# Keeping the old path for them means this change moves no value anywhere.
#
# wave229: float64 -> float16/bfloat16 left this list.  aten converts a double
# to half in two steps (double -> float -> half), while a Triton store rounds
# once; on 4.19M words the one-step store differs from aten on 262 (f16) and 25
# (bf16) of them, all in the midpoint band.  The kernels now cast a float64
# source to float32 before the store, which reproduces aten exactly (0 words),
# so the pair is a pure speedup: 20.3 -> 3.4 ms contiguous, 373 -> 38 ms out of
# a transposed view.
_UNSAFE_CASTS = (
    (torch.float64, torch.int8),
    (torch.float64, torch.uint8),
    (torch.int64, torch.int8),
    (torch.int64, torch.uint8),
    (torch.float16, torch.uint8),
    (torch.bfloat16, torch.uint8),
    (torch.float32, torch.uint8),
)


def _cast_ok(dst_dtype, src_dtype):
    if dst_dtype is src_dtype:
        return True
    if dst_dtype is torch.bool or src_dtype is torch.bool:
        other = src_dtype if dst_dtype is torch.bool else dst_dtype
        return other in _CAST_DTYPES
    if dst_dtype not in _CAST_DTYPES or src_dtype not in _CAST_DTYPES:
        return False
    return (src_dtype, dst_dtype) not in _UNSAFE_CASTS


@libentry()
@triton.jit
def copy_direct_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    v = tl.load(x_ptr + offs, mask=m)
    if x_ptr.dtype.element_ty == tl.float64:
        # aten's double -> half conversion goes through float, so a store that
        # rounds once is not the same value (wave229).  Cast first, let the
        # store round the float; f64 -> f32 is exact enough to be identical.
        if y_ptr.dtype.element_ty == tl.float16:
            v = v.to(tl.float32)
        if y_ptr.dtype.element_ty == tl.bfloat16:
            v = v.to(tl.float32)
    if y_ptr.dtype.element_ty == tl.int1:
        # A direct store truncates the bits (0.5 -> 0, 2.0 -> 2); torch converts
        # to bool as "!= 0" and the pointwise path got this wrong (3.6M of 4.19M
        # words differed from aten, wave227).
        v = v != 0
    tl.store(y_ptr + offs, v, mask=m)


def _flat_pair(dst, src):
    """1-D views when both tensors walk their storage in the same order.

    Contiguous pairs are already flat.  A pair of dense tensors with identical
    strides - a transposed destination fed by a transposed source, or the
    preserve-format output of ``x.t().to(...)`` - also walks storage in the same
    order, so the direct kernel's linear indexing lands on the same element on
    both sides.  4.19M through the pointwise path costs 337-395 ms there against
    2-3 ms flat (wave228).
    """
    if dst.shape != src.shape:
        return None
    if dst.is_contiguous() and src.is_contiguous():
        return dst, src
    if dst.stride() != src.stride():
        return None
    if not (
        torch.ops.aten.is_non_overlapping_and_dense(dst)
        and torch.ops.aten.is_non_overlapping_and_dense(src)
    ):
        return None
    n = dst.numel()
    return (
        dst.as_strided((n,), (1,), dst.storage_offset()),
        src.as_strided((n,), (1,), src.storage_offset()),
    )


def _fast_pair(dst, src):
    """Flat views for the direct kernel, or None when the pair cannot use it."""
    if not isinstance(src, torch.Tensor):
        return None
    if dst.layout != torch.strided or src.layout != torch.strided:
        return None
    if dst.device != src.device:
        return None
    if dst.dtype not in _ALLOWED_DTYPES or src.dtype not in _ALLOWED_DTYPES:
        return None
    if not _cast_ok(dst.dtype, src.dtype):
        return None
    if dst.is_quantized or src.is_quantized:
        return None
    if dst.shape != src.shape:
        return None
    pair = _flat_pair(dst, src)
    if pair is None:
        return None
    n = dst.numel()
    if n == 0 or n > 2**31 - 1:
        return None
    try:
        if torch._C._is_alias_of(dst, src):
            return None
        if dst._is_zerotensor() or src._is_zerotensor():
            return None
    except Exception:
        return None
    return pair


def _fast_path_ok(dst, src):
    return _fast_pair(dst, src) is not None


# wave226: non-contiguous destinations.  The pointwise copy_ keeps its int64
# address vector for every non-dense destination: a 4.19M f32 copy takes 345 ms
# into a transposed view and 23 ms into a stride-2 slice, against 1.8 ms for the
# direct kernel.  Two kernels cover the shapes that show up in practice: dense
# rows with a per-row scalar base, and a tiled transpose for a destination whose
# unit-stride dim is the second-to-last (what ``permute(..., i, j)`` produces).
# Both cast on store, so the mul out= path (temporary + copy_ into a differently
# typed view) stops paying for the pointwise fallback.
#
# wave228: the same two kernels take a non-contiguous source with a dense
# destination.  The pointwise path is worse on that side than on the destination
# side - a 4.19M f32 copy out of a transposed view costs 337 ms (0.1 GB/s) and
# 395 ms through ``x.t().to(f32)`` - against 69 ms for the tiled transpose and
# 1.1 ms for a row gather (``x[::2]``: 23 ms pointwise).
_STRIDE_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_I32_MAX = 2**31 - 1


@libentry()
@triton.jit
def copy_rows_kernel(sp, dp, NROW, W, SHAPE: tl.constexpr, DSTR: tl.constexpr,
                     SSTR: tl.constexpr, NDIM: tl.constexpr,
                     DW: tl.constexpr, SW: tl.constexpr,
                     RPP: tl.constexpr, BLOCK: tl.constexpr):
    """One program owns up to RPP rows of one column block.

    The row id is decomposed with scalar div/mod (constexpr shapes fold to
    shifts for the common power-of-two views); the row base is a scalar and the
    column vector is single-strided on both sides, which is what PtrAnalysis
    needs to vectorise.
    """
    grp = tl.program_id(0)
    blk = tl.program_id(1)
    cols = blk * BLOCK + tl.arange(0, BLOCK)
    m = cols < W
    r0 = grp * RPP
    n = tl.minimum(NROW - r0, RPP)
    for i in range(0, n):
        r = r0 + i
        rem = r
        dbase = 0
        sbase = 0
        for d in tl.static_range(NDIM - 1, -1, -1):
            idx = rem % SHAPE[d]
            rem = rem // SHAPE[d]
            dbase += idx * DSTR[d]
            sbase += idx * SSTR[d]
        v = tl.load(sp + sbase + cols * SW, mask=m)
        if sp.dtype.element_ty == tl.float64:
            if dp.dtype.element_ty == tl.float16:
                v = v.to(tl.float32)
            if dp.dtype.element_ty == tl.bfloat16:
                v = v.to(tl.float32)
        tl.store(dp + dbase + cols * DW, v.to(dp.dtype.element_ty), mask=m)


@libentry()
@triton.jit
def copy_t2d_kernel(sp, dp, M, N, NT, TM: tl.constexpr, TN: tl.constexpr,
                    FOLD: tl.constexpr, I64: tl.constexpr = False):
    """Transpose one dense (M, N) matrix into a (N, M) view of stride (1, N).

    The tile is read as (TN, TM) so that on both sides the unit-stride axis is
    the last one; TM=256, TN=32 measured best across 2D and slabbed 4D shapes.

    wave230: launch order decides whether this kernel runs on one core.  For a
    single-slab (2-D) tensor the old grid (slabs, row-block, column-block) left
    one program on program_id(0) and took 68 ms for 4.19M f32; folding the
    column block onto axis 0 (FOLD) reaches 19.4 ms with the same tiles and
    arithmetic.  Slabbed tensors already draw their parallelism from the
    leading dim and measured 1.5-3x slower under the folded grid, so they keep
    the old layout.

    wave240: no tl.trans.  spine-opt lowers a 2-D transpose through a
    per-thread heap scratch buffer with two scalar copy loops (load ->
    scratch -> store, four scalar memory ops per element); loading the block
    already in the destination orientation (TM rows of TN strided source
    elements) and storing it row-contiguously does one scalar load and one
    scalar store per element.  Measured at the public entry, interleaved A/B,
    min of 15 (ms, old -> new): 4096x8192 f32 102.3 -> 89.5, 2048x4096 f32
    25.7 -> 22.7, 1152x2048 f32 8.0 -> 5.7, 2176x8704 f32 59.4 -> 46.3,
    3001x4096 f32 32.8 -> 28.4, 3001x117 0.83 -> 0.68, 1024x32 0.31 -> 0.27,
    2x512x512 1.79 -> 1.57, 1024x1024 f32f16 4.44 -> 4.09, f16f32 4.02 ->
    3.87, f64 6.92 -> 6.34, 768x8192 f16 7.20 -> 6.24, 2304x8192 f16 35.96 ->
    30.44, 256x4096 f16 1.25 -> 1.04.  The f64 -> f16/bf16 cast keeps the old
    orientation: the contiguous f64 load is 1.5x faster there (1024x1024
    3.68 vs 5.70 ms), while f64 -> f32/f64 gain 1.07-1.10x.
    """
    # wave296: above 2^31 - 1 elements the int32 offset products
    # (ps * M * N, ns * M, ms * N) wrap; promote the strides to int64.
    if I64:
        M = M.to(tl.int64)
        N = N.to(tl.int64)
    if FOLD:
        pid = tl.program_id(0)
        pn = pid % NT
        ps = pid // NT
        pm = tl.program_id(1)
    else:
        ps = tl.program_id(0)
        pm = tl.program_id(1)
        pn = tl.program_id(2)
    ms = pm * TM + tl.arange(0, TM)
    ns = pn * TN + tl.arange(0, TN)
    mm = ms < M
    nm = ns < N
    if sp.dtype.element_ty == tl.float64 and (
            dp.dtype.element_ty == tl.float16
            or dp.dtype.element_ty == tl.bfloat16):
        v = tl.load(sp + ps * M * N + ns[:, None] * M + ms[None, :],
                    mask=nm[:, None] & mm[None, :])
        v = v.to(tl.float32)
        tl.store(dp + ps * M * N + ms[:, None] * N + ns[None, :],
                 tl.trans(v).to(dp.dtype.element_ty),
                 mask=mm[:, None] & nm[None, :])
    else:
        v = tl.load(sp + ps * M * N + ns[None, :] * M + ms[:, None],
                    mask=mm[:, None] & nm[None, :])
        tl.store(dp + ps * M * N + ms[:, None] * N + ns[None, :],
                 v.to(dp.dtype.element_ty), mask=mm[:, None] & nm[None, :])


@libentry()
@triton.jit
def copy_t2d_pad_kernel(sp, dp, M, N, SM, TM: tl.constexpr, TN: tl.constexpr,
                        I64: tl.constexpr = False):
    """Transpose a dense (M, N) destination out of a padded dense source.

    Same tile as copy_t2d_kernel, but the source row stride is SM instead of
    M.  wave237: a dense f32 source whose rows start on the same L1/L2 sets
    (row stride a multiple of 16 cache lines) loses up to 2x; the caller
    copies the source into a buffer whose row stride is round_up(M, TM) + 16
    elements (one 64 B line, an odd line stride) and padded to whole tile
    blocks on both axes, then passes that buffer here.  wave238: the same
    padding also breaks the 16-bit alias (32 B line step, pad by 32 halfs) and
    is launched one slab at a time out of a single padded slab buffer.

    wave240: swapped-address form, no tl.trans (see copy_t2d_kernel).
    Direct kernel timing, min of 5 (ms, old -> new): 4096x8192 f32 97.6 ->
    75.9, 2048x4096 f32 24.5 -> 18.8, 2048x8192 f32 50.9 -> 38.0, 2048x4096
    f16 15.7 -> 12.4, 2048x8192 f16 31.3 -> 24.9.  Public entry, min of 15:
    4096x8192 f32 102.3 -> 89.5, 1024x513 f32 2.74 -> 2.06, 4096x8192 f16
    61.0 -> 55.9, 512x8192 f16 5.03 -> 4.35, 1024x8192 f16 14.6 -> 13.4.
    """
    # wave296: see copy_t2d_kernel; the padded source stride SM is
    # promoted too.
    if I64:
        M = M.to(tl.int64)
        N = N.to(tl.int64)
        SM = SM.to(tl.int64)
    pn = tl.program_id(0)
    pm = tl.program_id(1)
    ms = pm * TM + tl.arange(0, TM)
    ns = pn * TN + tl.arange(0, TN)
    mm = ms < M
    nm = ns < N
    v = tl.load(sp + ns[None, :] * SM + ms[:, None],
                mask=mm[:, None] & nm[None, :])
    tl.store(dp + ms[:, None] * N + ns[None, :], v,
             mask=mm[:, None] & nm[None, :])


@libentry()
@triton.jit
def copy_t2d_rows_kernel(sp, dp, M, N, BM: tl.constexpr, BN: tl.constexpr,
                         I64: tl.constexpr = False):
    """Transpose a dense (M, N) matrix into its (N, M) view, row by row.

    sp is the dense source read row-major; dp is the transposed matrix written
    row-major (dense, or a (N, M) view of stride (1, N)).  A destination row is
    one source column, so the load is a strided 1-D vector (stride M) and the
    store is one contiguous BN run.  Each program owns BM whole destination
    rows, which is what makes the strided load pay: the BM loads of one
    program touch adjacent words of the same cache lines.

    wave231: on a tall source (M <= 1024, N >= 4M) this measured 1.6-2.2x the
    2-D tile kernel (4096x512 f32 9.8 -> 5.6 ms, 2048x512 8.3 -> 4.2 ms,
    3001x117 2.0 -> 1.6 ms); a wide source keeps the tile kernel.
    """
    # wave296: see copy_t2d_kernel.
    if I64:
        M = M.to(tl.int64)
        N = N.to(tl.int64)
    pr = tl.program_id(0)
    pc = tl.program_id(1)
    ns = pc * BN + tl.arange(0, BN)
    nm = ns < N
    for i in range(0, BM):
        m = pr * BM + i
        ok = nm & (m < M)
        v = tl.load(sp + ns * M + m, mask=ok)
        if sp.dtype.element_ty == tl.float64:
            if dp.dtype.element_ty == tl.float16:
                v = v.to(tl.float32)
            if dp.dtype.element_ty == tl.bfloat16:
                v = v.to(tl.float32)
        tl.store(dp + m * N + ns, v.to(dp.dtype.element_ty), mask=ok)


@libentry()
@triton.jit
def copy_p4_kernel(sp, dp, TOT, C, CS, CD, SI1, DO0, I, J, NI, NJ, GX,
                   TI: tl.constexpr, TJ: tl.constexpr, CLAMP: tl.constexpr):
    """Copy a trailing perm(0, 3, 2, 1) view against its dense partner.

    sp/dp go in with the source/destination roles; the caller picks which side
    is the permuted view (see _p4_plan) and passes the two inner strides and
    the two base offsets.  For a fixed outer slab and middle axis c the copy is
    a (B, D) <-> (D, B) block transpose, so the same block loop as the t2d
    kernels moves it: axis0 ``ii`` is unit-stride on the source side, axis1
    ``jj`` is unit-stride on the destination side.

    wave242: the permuted (A, D, C, B) view of a dense (A, B, C, D) tensor has
    strides (B*C*D, 1, D, C*D); both copy directions are this kernel with the
    roles of B and D swapped.  The measured geometry is TI = 128 along the D
    axis and TJ = 32 along the B axis (16 KB of f32).  A 1-D grid runs 3x
    slower on the spine launcher (gridX is split by stream_threads, so a 2-D
    grid with both axes >= 4 is required); public entry (16,32,64,128) f32
    123.1 -> 18.6 ms (6.6x), (8,16,128,128) 60.5 -> 10.7, (4,32,96,64) 29.8 ->
    4.5, (1,32,256,128) 30.7 -> 5.4.  CLAMP=True handles dims the tile does not
    divide; the exact tile path needs no masks and is ~20% faster (18.4 vs
    23.6 ms on the 4.19M shape).  f64 -> f16/bf16 takes the same explicit
    float32 step as copy_t2d_kernel so the rounding matches aten.
    """
    pid = tl.program_id(0) + tl.program_id(1) * GX
    nblk = C * NI * NJ
    ab = pid // nblk
    r = pid % nblk
    tj = r % NJ
    r2 = r // NJ
    ti = r2 % NI
    cc = r2 // NI
    base = ab * TOT
    base_s = base + cc * CS
    base_d = base + cc * CD
    ii = ti * TI + tl.arange(0, TI)
    jj = tj * TJ + tl.arange(0, TJ)
    if CLAMP:
        mi = ii < I
        mj = jj < J
        iic = tl.minimum(ii, I - 1)
        jjc = tl.minimum(jj, J - 1)
        v = tl.load(sp + base_s + jjc[None, :] * SI1 + iic[:, None],
                    mask=mi[:, None] & mj[None, :])
        if sp.dtype.element_ty == tl.float64:
            if dp.dtype.element_ty == tl.float16:
                v = v.to(tl.float32)
            if dp.dtype.element_ty == tl.bfloat16:
                v = v.to(tl.float32)
        tl.store(dp + base_d + iic[:, None] * DO0 + jjc[None, :],
                 v.to(dp.dtype.element_ty), mask=mi[:, None] & mj[None, :])
    else:
        v = tl.load(sp + base_s + jj[None, :] * SI1 + ii[:, None])
        if sp.dtype.element_ty == tl.float64:
            if dp.dtype.element_ty == tl.float16:
                v = v.to(tl.float32)
            if dp.dtype.element_ty == tl.bfloat16:
                v = v.to(tl.float32)
        tl.store(dp + base_d + ii[:, None] * DO0 + jj[None, :],
                 v.to(dp.dtype.element_ty))


def _t2d_plan(dst, src):
    shape = dst.shape
    if len(shape) < 2:
        return None
    dstr = dst.stride()
    n, m = shape[-2], shape[-1]
    if dstr[-2] != 1 or dstr[-1] != n:
        return None
    slabs = 1
    expect = m * n
    for i in range(len(shape) - 3, -1, -1):
        if dstr[i] != expect:
            return None
        expect *= shape[i]
        slabs *= shape[i]
    if slabs * m * n != dst.numel():
        return None
    return slabs, m, n


def _rows_plan(dst, src):
    dstr = dst.stride()
    sstr = src.stride()
    dims = [
        (dst.shape[i], dstr[i], sstr[i]) for i in range(dst.dim())
        if dst.shape[i] != 1
    ]
    if not dims:
        return None
    wi = len(dims) - 1
    for i in range(len(dims) - 1, -1, -1):
        if dims[i][1] == 1:
            wi = i
            break
    w, dw, sw = dims[wi]
    if w < 2 or dw > 8 or sw > 8:
        return None
    rows = dims[:wi] + dims[wi + 1:]
    if len(rows) > 4:
        return None
    return rows, w, dw, sw


def _s2d_plan(dst, src):
    """Dense destination, transposed source: the kernel's input side is dense.

    copy_t2d_kernel reads a dense (n, m) matrix with the unit stride on its last
    axis and writes a dense (m, n) destination; ``dst.copy_(src)`` with a dense
    dst and a src whose ``transpose(-1, -2)`` is dense is the same pair with the
    two roles swapped.  Leading dims are slabs on both sides.
    """
    if dst.dim() < 2 or not dst.is_contiguous():
        return None
    if not src.transpose(-1, -2).is_contiguous():
        return None
    m, n = dst.shape[-2], dst.shape[-1]  # kernel M = dp rows, N = dp columns
    if src.stride()[-2] != 1 or src.stride()[-1] != m:
        return None
    return m, n


def _p4_plan(dst, src):
    """Trailing perm(0, 3, 2, 1) view against a dense partner.

    The permuted view (..., A, D, C, B) of a dense (..., A, B, C, D) tensor has
    strides (..., B*C*D, 1, D, C*D) on its last four axes.  A 3-D
    perm(0, 2, 1) (..., A, D, B) is the same shape with C = 1.  Leading axes
    must be dense slabs in the same order and are folded into A.  One side must
    be contiguous (the caller's gate already guarantees that); the result is
    (A, B, C, D, src_side) where src_side says the source is the permuted view.
    """
    shape = dst.shape
    nd = len(shape)
    if nd < 3:
        return None
    if src.is_contiguous() == dst.is_contiguous():
        return None
    src_side = not src.is_contiguous()
    strides = src.stride() if src_side else dst.stride()
    if nd == 3:
        a, d, b = shape
        if (strides[0], strides[1], strides[2]) != (b * d, 1, d):
            return None
        return a, b, 1, d, src_side
    _, d, c, b = shape[-4:]
    if (strides[-4], strides[-3], strides[-2], strides[-1]) != (
        d * c * b, 1, d, d * c
    ):
        return None
    suffix = 1
    for i in range(nd - 1, -1, -1):
        if i <= nd - 5 and strides[i] != suffix:
            return None
        suffix *= shape[i]
    return suffix // (d * c * b), b, c, d, src_side


# wave243: the B-axis tile cap was 32 only because wave242 tuned on the
# (16,32,64,128) shape where B itself is 32.  On shapes with B > 32 that cap
# held the tile to 32 x 32 (1024 elements) whenever D was small, leaving 4x
# the program count and narrow stores.  Measured at the kernel level,
# interleaved min of 15 (ms, cap 32 -> new cap):
#   f32 (16,128,64,32) 28.8 -> 18.7, (8,128,64,64) 22.7 -> 17.2,
#       (4,128,32,128) 9.7 -> 8.6, (16,128,64,128) 81.6 -> 67.4;
#   f16 (16,128,64,32) 25.9 -> 16.5, (8,128,64,64) 19.6 -> 15.0,
#       (16,128,64,128) 68.8 -> 56.4; bf16 follows f16.
# f64 keeps a 64-element B cap (128-wide tiles spilled on the source side:
# 16x128x64x32 src 36.4 vs 31.4 ms; every measured shape still won 1.08-1.19x
# over 32).  On the store side (src_side: destination is the dense partner, so
# B is the contiguous store width) B > 128 wants the old 32 for 16-bit
# (8x256x32x64 20.6 at 32 vs 22.9 at 64) and 64 for f32 (24.1 -> 23.1);
# B <= 128 wants 128 for all three.  On the load side (dst_side: dense source,
# B contiguous) 128 wins everywhere measured, including B = 256
# (8x256x32x64 18.8 -> 14.9 f16, 22.8 -> 17.6 f32).  Masked B in 33..128
# follows the same caps: (4,100,16,128) f32 5.9 -> 4.8, f16 5.4 -> 4.5.
# Shapes at or below 512K elements keep the old 32 cap: the bigger tiles cut
# the program count too far and lose there (2x256x16x64 f16 dst 2.52 -> 3.07,
# f32 src 2.89 -> 3.18 at 64; 2x64x16x64 f16 dst 1.03 -> 1.05; measured on
# three base offsets).  (4,100,16,128) at 819K elements still takes 128.
_P4_TD = 128
_P4_TB = 128
_P4_TB_F64 = 64
_P4_TB_MIN = 1 << 19


def _p4_tb_cap(src_side, b, esz, total):
    """B-axis tile cap: 128 except f64, big-B store-side and tiny shapes."""
    if total <= _P4_TB_MIN:
        return 32
    if esz >= 8:
        return _P4_TB_F64
    if src_side and b > 128:
        return 32 if esz == 2 else 64
    return _P4_TB


def _p4_axis(x, cap, min_tile=8):
    """(tile, masked) for one block axis.

    Use the largest power-of-two divisor of x up to cap when one of at least
    min_tile exists (the exact path has no masks), otherwise cap it at the
    power-of-two covering x and let the kernel clamp and mask the tail.  The D
    axis wants min_tile = 32: an 8-wide D tile collapsed 5x12x48x72 to 0.52x.
    """
    t = cap
    while t > min_tile and x % t:
        t //= 2
    if t >= min_tile and x % t == 0:
        return t, False
    return min(cap, triton.next_power_of_2(x)), True


def _p4_grid(total):
    """Split the program count into a 2-D grid with both axes >= 4 when possible.

    The spine launcher splits gridX into stream_threads-wide chunks inside a
    nested dispatch; a 1-D grid (or a 2-D grid with a tiny axis) ran 3x slower
    on the 4.19M shape (56.6 vs 19.3 ms for the same kernel and tiles).
    """
    gy = 1
    for d in range(4, min(total // 4, 256) + 1):
        if total % d == 0:
            gy = d
    if gy == 1:
        for d in range(2, min(total // 4, 256) + 1):
            if total % d == 0:
                gy = d
    return total // gy, gy


def _p4_launch(sp, dp, a, b, c, d, src_side):
    esz = max(sp.element_size(), dp.element_size())
    tb = _p4_tb_cap(src_side, b, esz, a * b * c * d)
    if src_side:
        i, j = d, b
        si1, do0, cs, cd = c * d, c * b, d, b
        ti, mi = _p4_axis(d, _P4_TD, 32)
        tj, mj = _p4_axis(b, tb, 8)
    else:
        i, j = b, d
        si1, do0, cs, cd = c * b, c * d, b, d
        ti, mi = _p4_axis(b, tb, 8)
        tj, mj = _p4_axis(d, _P4_TD, 32)
    ni = triton.cdiv(i, ti)
    nj = triton.cdiv(j, tj)
    total = a * c * ni * nj
    # Tiny blocks and tiny grids are faster on the pointwise path (the 5-D
    # 3072-element shape has 8x4 blocks: 0.80x; the 3-D 4096-element shape has
    # 4 programs: 0.99x).  Keep the p4 route once a block holds 64 elements and
    # the grid has 16 programs.
    if ti * tj < 64 or total < 16:
        return False
    gx, gy = _p4_grid(total)
    with torch_device_fn.device(dp.device):
        copy_p4_kernel[(gx, gy, 1)](
            sp, dp, b * c * d, c, cs, cd, si1, do0, i, j, ni, nj, gx,
            TI=ti, TJ=tj, CLAMP=mi or mj)
    return True


# wave231: launch shape for the transposed copy.  m is the number of
# destination rows (source columns) and n the destination row length (source
# rows) on both plans.  Measured on the board, f32, min of 5:
#   row kernel vs tile kernel (tall source): 4096x512 9.82 -> 5.60,
#     2048x512 8.28 -> 4.23, 3001x117 2.01 -> 1.61, 4096x128 2.33 -> 1.93;
#   wide sources lose (1024x2048: 8.79 -> 22), so the gate stops at m <= 1024.
#   tile (512, 64) vs (256, 32) when m, n >= 1024: 2048^2 19.4 -> 17.4,
#     2048x1024 10.4 -> 9.4, 1024x2048 10.5 -> 8.8, 512x2048 7.2 -> 5.9;
#   smaller shapes keep (256, 32) (128x4096 would lose 3.9 -> 7.1).
_T2D_ROWS_BM = 32
_T2D_ROWS_BN = 256

# wave234: BN=256 on the rows route is only safe while the strided load keeps
# enough L1 sets busy.  Source rows sit m*esz B apart, i.e. gcd(m*esz/64, 256)
# lines, so a BN-lane load puts BN*g/256 lines on each of the 256/g sets it
# touches.  At g = 64 (m a multiple of 1024 for f32) that is 4 sets holding 64
# lines each and the route collapses.  Measured on the board, f32, n = 8192,
# min of 7, shipped (32, 256) -> this rule (ms):
#   1024 91.3 -> 31.3 (128x128), 2048 200.8 -> 66.5 (128x64),
#   1280 37.5 and 1536 45.9 keep BN=256.  At g <= 32 the shipped (32, 256) is
#   within 10% of the best BM x BN combo at every measured m (256 3.7, 384 6.6,
#   512 10.7, 640 19.2, 768 22.7, 896 26.4), so that branch is left alone.
# End to end f32 (ms, old -> new): 1024x4096 47.5 -> 16.3, 1024x8192 93.8 ->
# 31.7, 1024x16384 185 -> 63.5, 2x1024x8192 185.6 -> 63.9, 2048x8192 69.0 ->
# 67.7, 2x2048x8192 138.8 -> 135.3.  Past m = 1024 the route only pays when the
# source rows are at least 16 lines apart: 1280x8192 44.8 -> 38.4 (g=16),
# 1536x8192 48.8 -> 47.1 (g=32); 1152x4608 (g=8) lost 18.4 -> 19.4 with the
# 256-lane launch and kept the tile until wave236 fixed its cfg below.
# The gate stops at m = 2048: past it n >= 4m needs a 64 MB+ plane that the
# campaign never had (2176x8704 g=8 measures 58.4 tile -> 42.3 with wave236's
# cfg, but g >= 16 launches there are still off their best and stay on the tile).
_T2D_ROWS_M_MAX = 2048
_T2D_ROWS_ELEMS = 8192
# wave245: the 16-bit rows gate has its own (wider) cap; see _t2d_rows16_ok.
_T2D_ROWS16_M_MAX = 8192
# wave278: the same-width 16-bit g = 8 class (m = 256 * odd) runs rows above
# the 8192 cap through m = 2^21.  Direct cfg grid, min of 2x2 (ns/elem,
# tile -> m/4 x 64; f16): 8448x1024 1.49 -> 1.40, 8448x4096 1.56 -> 1.44,
# 8448x8192 1.60 -> 1.45, 8448x16384 1.74 -> 1.47, 8448x32768 1.93 -> 1.73,
# 8448x65536 1.89 -> 1.73, 10496x1024 1.50 -> 1.39, 12544x1024 1.51 -> 1.40,
# 16640x1024 1.49 -> 1.39, 20736x1024 1.52 -> 1.37, 33024x1024 1.51 ->
# 1.36, 65792x1024 1.50 -> 1.35, 131328x1024 1.55 -> 1.43, 33024x4096
# 1.51 -> 1.41, 33024x16384 1.76 -> 1.43, 20736x16384 1.76 -> 1.43,
# 33024x32768 1.93 -> 1.69.  Small n wants BN 16 (8448x128 2.03 -> 1.29,
# 8448x192 2.33 -> 1.30, 8448x256 1.87 -> 1.32, 8448x512 1.48 -> 1.33).
# Strides within 512 B of a 512 KiB multiple, or within 2 KiB of a 1 MiB
# multiple, collapse the tile and take BN 8: 262400x1024 4.84 -> 2.54,
# 261888x1024 4.82 -> 2.01, 524032x1024 6.22 -> 1.93, 524544x1024
# 6.21 -> 1.90, 525056x1024 3.52 -> 2.06, 1049344x1024 4.03 -> 2.02,
# 1048832x1024 6.47 -> 1.99, 262400x4096 4.85 -> 2.01; 262912x1024
# (512 KiB + 1536 B) stays off the windows: tile 1.46, BN 64 1.34.
_T2D_ROWS16_G8_HIGH_M_MAX = 1 << 21
# wave285: the cast g = 64 class (m = 2048 * odd) keeps the rows route above
# the 8192 cap, through m = 100352.  Fresh-process public-entry A/B (cast
# tile -> rows, m/4 x 128, ms, bit exact, ns/elem in parentheses):
# 10240x1024 35.8 -> 30.8 (1.16), 10240x1088 43.9 -> 34.8 (1.26, 3.94 ->
# 3.13), 10240x4160 149.6 -> 125.5 (1.19, 3.51 -> 2.95), 10240x16384 575.2 ->
# 508.9 (1.13, 3.43 -> 3.03), 10240x32768 1166.0 -> 1004.4 (1.16); 14336x2112
# 109.5 -> 89.1 (1.23), 14336x8192 401.0 -> 361.5 (1.11); 18432x2112 140.6 ->
# 115.2 (1.22), 18432x8192 512.2 -> 459.5 (1.11); 22528x2112 172.7 -> 143.4
# (1.20), 22528x8192 634.0 -> 561.2 (1.13); 26624x2112 202.4 -> 168.1 (1.20),
# 26624x8192 740.0 -> 632.4 (1.17); 30720x2112 234.2 -> 188.2 (1.24);
# 34816x2112 268.1 -> 221.4 (1.21); 51200x2112 392.5 -> 313.5 (1.25),
# 51200x8192 1433.4 -> 1202.3 (1.19); 59392x2112 453.7 -> 366.8 (1.24);
# 67584x2112 514.3 -> 404.2 (1.27); 79872x2112 609.4 -> 488.5 (1.25);
# 100352x2112 769.2 -> 614.1 (1.25); src side 10240x2112 78.8 -> 63.5 (1.24),
# 14336x2112 110.2 -> 93.5 (1.18).  The cast tile reads 3.39-3.94 ns/elem
# there, rows 2.83-3.13; the cfg stays m/4 x 128 (m/8 at 10240 reads 1.00-1.04
# at the public entry).  n = 1024 is inside the arm, n < 1024 stays tile, and
# slabs > 1 stays tile.  Other high-m cast classes are not opened: g = 8
# 8448x4160 rows 0.76, g = 256 16384x4160 0.79; g = 16 8704x4160 1.42,
# g = 32 9216x4160 1.37 and g = 128 12288x4160 1.13 are left for later.
# wave290: the cast g = 64 cap rises from 100352 to 2^20.  Fresh-process
# public-entry A/B (cast tile -> rows, m/4 x 128, ms, bit exact, ns/elem in
# parentheses): 104448x2112 809.4 -> 668.4 (1.21, 3.67 -> 3.03), 108544x2112
# 1.25, 112640x2112 1.20, 116736x2112 1.24, 120832x2112 1.25, 124928x2112
# 1.25, 129024x2112 1.21, 133120x2112 1.23; 104448 at n = 1024 1.18, 1088
# 1.21, 4160 1.22, 8192 1.19; deep m at n = 1024: 145408 1.20, 206848 1.14,
# 411648 1.20, 522240 1.16, 1046528 1.20; src side 104448x2112 1.22,
# 133120x2112 1.19.  The cast tile reads 3.35-3.86 ns/elem, rows 2.80-3.18.
# wave291: the cast g = 64 class also opens n >= 16 and slabs 1..4.  n < 512
# takes m/8 x 32, n >= 512 keeps m/4 x 128.  Fresh-process public-entry
# A/B (cast tile -> rows, ms, bit exact, ns/elem in parentheses) at
# m = 104448: 16 28.8 -> 22.4 (1.29), 32 49.2 -> 42.1 (1.17), 48 43.8 ->
# 16.6 (2.63, 8.73 -> 3.31), 64 48.2 -> 21.6 (2.23), 96 48.0 -> 32.2
# (1.49), 128 50.1 -> 42.7 (1.17), 160 95.0 -> 53.5 (1.78), 192 97.1 ->
# 64.0 (1.52), 256 97.5 -> 85.3 (1.14), 320 143.1 -> 106.6 (1.34), 384
# 145.7 -> 127.7 (1.14), 416 192.3 -> 138.2 (1.39), 448 192.3 -> 148.7
# (1.29), 480 192.7 -> 159.6 (1.21), 512 180.7 -> 158.1 (1.14), 640
# 261.2 -> 220.8 (1.18), 768 268.7 -> 234.2 (1.15), 896 359.6 -> 294.0
# (1.22), 1008 356.7 -> 305.9 (1.17), 1023 365.6 -> 313.7 (1.17); 20
# 1.15, 24 1.22, 28 1.11, 36 3.17, 40 3.31, 44 2.61; n = 1..12 stay
# tile (0.88-1.02).  The m/4 x 128 arm loses on n <= 128 (4 x 1 programs:
# 48 0.77, 64 0.64, 96 0.44, 128 0.34) and at n = 384 (0.99-1.02); m/8 x
# 32 reads 3.13-3.34 ns/elem over n = 16..511.  Deep m: 206848x48 2.67,
# x192 1.50, x384 1.15; 522240x192 1.52, x384 1.15; 1046528x192 1.51;
# 104448x511 1.12, x513 1.17; 10240x48 2.82, x192 1.24, x384 1.13, x512
# 1.18.  Slabbed: 2x104448x1024 1.13, 2x104448x2112 1.20, 2x104448x512
# 1.18, 2x104448x256 1.25, 3x108544x2112 1.15, 4x104448x1024 1.16,
# 2x522240x1024 1.18, 2x10240x2112 1.11, 2x104448x48 1.38, 2x104448x96
# 1.50, 2x104448x192 1.14, 2x104448x384 1.14; slabbed n = 128 stays tile
# (0.34).  Src side: 104448x48 2.60, x96 1.51, x192 1.49, x384 1.14,
# x512 1.14, x768 1.20.
# wave292: below the 8192 cap the cast g = 64 class (m = 2048 / 6144) only
# opens the narrow band 33 <= n <= 240 and n >= 544; the middle stays on the
# tile.  Fresh-process public-entry A/B (cast tile -> rows, m/8 x 32 on
# n < 512, m/4 x 128 above, ms, bit exact): m = 2048: 33 2.59, 36 2.65,
# 40 2.52, 44 2.43, 48 2.15, 64 1.73, 96 1.34, 128 1.06, 160 1.52, 176
# 1.45, 192 1.32, 208 1.15, 224 1.11, 232 1.04, 240 0.98-1.03, 244 0.76,
# 252 0.72; 256 0.95 (m/8 x 32) / 1.18 (m/4 x 128), 320 0.90 / 1.21, 384
# 0.66 / 0.92, 448 0.77 / 1.30, 480 0.72 / 1.25, 512 0.93-0.96, 513 0.91,
# 520 0.93, 528 0.98-1.08, 544 1.09, 560 1.12, 576 1.22, 600 1.08, 608
# 1.11, 624 1.05, 640 1.14, 768 1.20, 896 1.14, 1008 1.14, 1023 1.07;
# m = 6144: 33 3.27, 36 3.69, 40 3.32, 44 2.69, 48 2.77, 64 2.13, 96 1.57,
# 128 1.21, 160 1.60, 176 1.33, 192 1.15, 208 1.01, 224 1.06, 232 1.01,
# 240 0.98, 244 0.86, 256 0.96 (m/8 x 32) / 1.27 (m/4 x 128), 384 1.06,
# 512 1.06, 513 1.11, 520 1.03, 528 1.14-1.16, 536 1.14, 544 1.20, 560
# 1.28, 576 0.97 / 1.31, 600 1.22, 608 1.23, 624 1.18, 768 1.16, 1023
# 1.14.  The 512..543 hole on m = 2048 (m/4 x 128 reads 0.88-1.04 there)
# and the ragged 244..508 region (the tile's 256 x 32 grid alternates
# 4.3-7.4 ns/elem and m/4 x 128 alternates 0.92-1.30) stay on the tile.
# n <= 32 ties (1.01-1.09); NaN/inf/-inf/-0 sources, bit exact.
# wave294: the cast g = 64 class (m = 2048 * odd) cap rises from 2^20 to
# 2^25, and its narrow cfg (n < 512) takes m/8 x 16 where n < 32 or
# n % 8 == 0.  Fresh-process public-entry A/B (cast tile -> rows, ms, bit
# exact, ns/elem in parentheses): m scan at n = 64 with m/8 x 32: 1050624
# 447.9 -> 209.9 (2.13, 6.66 -> 3.12), 2099200 883.3 -> 419.2 (2.11),
# 4196352 1783.5 -> 837.1 (2.13), 6146048 2586.1 -> 1224.6 (2.11),
# 8390656 3599.0 -> 1673.0 (2.15), 16779264 7044.1 -> 3345.6 (2.11),
# 25167872 10592.0 -> 5011.4 (2.11), 33552384 14089.2 -> 6691.9 (2.11,
# 6.56 -> 3.12).  The tile stays at 6.56-6.70 ns/elem at every g = 64
# stride (2 * m is 4096 * odd, never within 2 KiB of a 1 MiB multiple)
# while rows holds 3.00-3.18.  cfg cross at 1050624x64: m/8 x 16 3.01,
# m/4 x 16 3.01, m/16 x 16 3.02, m/4 x 32 3.12, m/8 x 32 3.12, m/4 x 128
# 10.80, m/8 x 64 13.02, m/4 x 64 13.03; m/8 x 8 reads 1.59 but fails bit
# exactness on 1050624x24..96 (repeated runs) and is rejected (the rows
# kernel needs BN >= 16).  n scan at m = 1050624 with m/8 x 32: 16 1.01,
# 32 1.03, 48 2.64, 64 2.13, 192 1.52, 384 1.15, 511 1.12, 512 1.18,
# 1024 1.20.  With m/8 x 16: 16 221.6 -> 201.4 (1.10, 11.98), 17 2.95,
# 18 3.17, 19 3.32, 20 3.70, 24 4.89, 32 431.9 -> 101.6 (4.25, 3.02),
# 48 2.80, 64 3.01, 96 1.51, 128 1.19, 192 1.57, 200 3.10, 384 1.21,
# 400 3.01, 448 3.01 (BN 32 3.15), 480 3.01 (BN 32 3.15), 500 3.55
# (BN 32 3.36), 511 3.85 (BN 32 3.46): the non-multiple-of-8 tails lose
# 3-11% with BN 16 while n < 32 wants BN 16 for the grid (BN 32 launches
# 8 x 1 programs there).  In-cap follow-up: 104448 16 1.08, 48 1.05,
# 192 1.03, 384 1.04, 100 0.95; 1046528x192 1.04; 10240x48 1.10; below
# the 8192 cap 2048 48..240 1.07-1.10 and 6144x48 1.08.  n >= 512 keeps
# m/4 x 128 (512 1.18, 1024 1.20); n < 16, slabs > 4, m > 2^25 and the
# first point above the cap, 33556480x64, stay on the cast tile (at
# n = 32 the above-cap points read 1.00-1.03 with either BN; wave295
# later raises the cap through m = 2^26).
# wave295: the cast g = 64 cap rises again, from 2^25 to 2^26, now that
# the wave294 BN 16 narrow cfg gives the rows kernel two program columns
# at n = 32 (8 x 2 = 16 programs).  Fresh-process public-entry A/B
# (cast tile -> rows, ms, bit exact, ns/elem in parentheses): 33556480x32
# 13477.6 -> 3215.7 (4.19, 12.55 -> 2.99), 41945088x32 16994.3 -> 4013.8
# (4.23, 12.66 -> 2.99), 67106816x32 27043.1 -> 6412.8 (4.22, 12.59 ->
# 2.99), 33556480x48 13769.3 -> 4818.7 (2.86, 8.55 -> 2.99), 33556480x64
# 5633.0 -> 5677.5 (0.99, the tile is already fast there at 2.62
# ns/elem against 6.56 at 33552384x64 just below the old cap, so that
# stride misses the conflict pattern).  All five cfg outputs are m/8 x
# 16 (n < 32 or n % 8 == 0).  The band above 2^26 cannot be measured at
# n = 32 on this board (m * n >= 2^32 elements is 25.8 GB of f16 source
# plus f32 destination), so the cap stops here and 67110912 = 2048 *
# 32769 stays on the cast tile.  slabs and n >= 512 above the cap are
# likewise unmeasured.
# wave296: the 2-D transpose kernel family (tile, pad, rows) computed its
# offsets in int32, so every shape above 2^31 - 1 elements wrapped its
# addresses (the wave295 cap 2^26 with n = 32 sat exactly on 2^31).  The
# three kernels take an I64 constexpr that promotes M/N (and SM) to int64
# and _t2d_launch sets it when a plane or the slab axis can exceed
# 0x7fffffff.  I64 = False keeps the old int32 code (direct kernel
# repeats: 1050624x64 3.31 -> 3.35 ns/elem, 33556480x32 3.25 -> 3.28,
# 0.99x).  With that in place the cast g = 64 cap rises from 2^26 to
# 2^27; fresh-process public-entry A/B (cast tile -> rows, ms, bit exact,
# ns/elem in parentheses): m = 67110912 (2048 * 32769, first point above
# the old cap) x24 21145.3 -> 4381.7 (4.83, 13.13 -> 2.72; repeat
# 20809.5 -> 4382.0, 4.75), x17 14702.0 -> 4964.6 (2.96, 12.89 -> 4.35,
# the masked second column costs the rows kernel), x32 5545.1 -> 5617.1
# (0.99, the tile is already fast there at 2.58); 83888128x24 26024.1 ->
# 5410.2 (4.81, 12.93 -> 2.69); 100665344x24 6244.8 -> 6289.3 (0.99,
# tile 2.58); 134215680 (2048 * 65535, top of the band) x16 28261.0 ->
# 25443.1 (1.11, the BN 16 grid is 8 x 1 there), x17 2053.6 -> 1919.8
# (1.07, both arms 0.83-0.90; one earlier process read 0.96), x24
# 8159.1 -> 8214.6 (0.99, tile 2.53).  The band is mixed like the g = 32
# deep band (the tile alternates between ~2.5 and ~12.9 ns/elem) while
# rows holds 2.7-3.0.  134219776 = 2048 * 65537 is the first point above
# the new cap and stays tile; n < 16 and slabs > 4 are unchanged.
_T2D_ROWS16_CAST_G64_M_MAX = 1 << 27
# wave286: the cast g = 16 class (m = 1024 * k + 512) continues above the
# 8192 cap through m = 2^21 for n >= 560 and one slab.  Fresh-process
# public-entry A/B (cast tile -> rows, m/8 x 16, ms, bit exact, ns/elem in
# parentheses), m scan at n = 4160: 8704 104.4 -> 71.4 (1.46, 2.88 ->
# 1.97), 9728 117.6 -> 79.6 (1.48), 10752 130.0 -> 84.3 (1.54), 12800
# 154.3 -> 99.8 (1.55), 14848 178.9 -> 113.4 (1.58), 16896 201.6 -> 138.9
# (1.45), 20992 253.2 -> 169.2 (1.50), 25088 299.6 -> 193.5 (1.55), 33280
# 402.9 -> 248.7 (1.62), 41472 499.1 -> 302.6 (1.65), 57856 697.0 ->
# 413.7 (1.68), 74240 892.7 -> 519.0 (1.72), 90624 1090.2 -> 624.9 (1.74),
# 107008 1289.4 -> 728.6 (1.77), 123392 1498.5 -> 835.1 (1.79), 131584
# 1572.0 -> 890.4 (1.77), 262656x1024 728.9 -> 406.1 (1.80); the tile stays
# at 2.87-2.92 ns/elem and the rows cfg reads 1.63-2.00.  n scan at m =
# 8704: 560 1.84 (3.47 -> 1.89), 576 2.01, 1024 1.47, 2048 1.24, 8192
# 1.24, 16384 1.35, 32768 1.21 (BN 256 hole), 65520 1.29, 65528 1.21
# (BN 256), 65536 1.22, 131072 1.20; n = 512 (1.03) and 544 (1.14) stay
# tile.  Above the cap a source row stride within 2 KiB of a 1 MiB multiple
# (m % 2^19 == 512 or 2^19 - 512) collapses the tile and the m/8 x 16 rows
# cfg alike: 2096640x768 reads 9.06 -> 4.53 with m/8 x 16 (2.00x) and
# 9.02 -> 1.90 with m/16 x 8 (4.75x); the other window points with m/16 x 8
# are 523776x1024 5.42 -> 2.61 (2.08x), 524800x1024 5.42 -> 2.50 (2.17),
# 1048064x1024 5.83 -> 2.02 (2.88), 1049088x1024 5.85 -> 2.02 (2.89).  The
# window is the same 1 MiB one wave278 uses for the same-width g = 8
# class.  Outside it 262656x1024 keeps m/8 x 16 (1.80) and m/16 x 8 loses
# (3.22 vs 1.51 ns/elem).  slabs > 1 stays tile.
_T2D_ROWS16_CAST_G16_M_MAX = 1 << 21
# wave287: the cast g = 32 class (m = 1024 * odd) continues above the
# 8192 cap through m = 2^22 for n >= 32 and one slab.  Fresh-process
# public-entry A/B (cast tile -> rows, ms, bit exact, ns/elem in
# parentheses), m scan at n = 4160: 9216 123.1 -> 86.7 (1.42, 3.21 ->
# 2.26), 11264 149.5 -> 106.1 (1.41), 13312 176.3 -> 125.8 (1.40), 15360
# 205.5 -> 142.9 (1.44), 17408 232.8 -> 168.1 (1.39), 19456 259.2 ->
# 187.1 (1.39), 25600 340.4 -> 243.0 (1.40), 33792 454.7 -> 321.5 (1.41),
# 50176 669.6 -> 475.4 (1.41), 66560 878.2 -> 624.3 (1.41), 99328
# 1329.4 -> 927.1 (1.43), 132096 1755.0 -> 1221.0 (1.44); the tile stays
# at 3.17-3.23 ns/elem there.  n scan at m = 9216: 32 8.09 (tile 21.2
# ns/elem), 48 4.23, 64 4.90, 96 3.09, 128 2.36, 192 2.22, 384 1.50, 512
# 1.44, 768 1.42, 1024 1.40, 2048 1.33, 4096 1.31, 6144 1.36, 8192 1.28,
# 12288 1.37, 16384 1.37, 32752 1.41, 32753 1.12, 32768 1.21, 65536
# 1.21; n = 16 stays tile.
# Deep m at n = 1024: 132096 1.46, 263168 1.48, 1049600 1.45; window
# points 523264x1024 1.45, 525312x1024 1.44 (the 1 MiB stride window that
# collapses cast g = 16 does not touch g = 32), 2098176x768 1.47,
# 4193280x256 1.54.  slabs > 1 stays tile.
# wave293: the cast g = 32 class (m = 1024 * odd) cap rises from 2^22 to
# 2^25.  Fresh-process public-entry A/B (cast tile -> rows, m/4 x 16, ms,
# bit exact, ns/elem in parentheses): 4195328x256 3321.1 -> 2165.0 (1.53,
# 3.09 -> 2.02), 4197376x256 3290.8 -> 2102.1 (1.57), 5243904x256 4129.3
# -> 2728.3 (1.51), 6292480x256 4973.4 -> 3214.0 (1.55), 8389632x128
# 3408.7 -> 2129.9 (1.60), 8391680x128 3257.2 -> 2078.3 (1.57),
# 10486784x64 3819.3 -> 1334.8 (2.86), 12583936x64 4665.3 -> 1590.5
# (2.93, 5.79 -> 1.97), 16776192x64 6090.0 -> 2120.5 (2.87), 16778240x64
# 6129.9 -> 2145.2 (2.86), 20972544x64 7748.4 -> 2639.7 (2.94), 25166848x64
# 9284.5 -> 3183.6 (2.92), 33553408x64 12579.3 -> 4275.4 (2.94, 5.86 ->
# 1.99).  n scan at m = 4195328: 32 1464.2 -> 261.8 (5.59, 10.91 -> 1.95),
# 48 2.85, 64 2.94, 96 2.02, 128 1.53, 192 1.98, 256 1.53, 384 1.55, 512
# 1.00 (tile reads 2.55 ns/elem there); n = 16 1.07 stays out.  Deep m
# narrow n: 8389632x32 5.62, 12583936x32 5.44.  cfg at 4195328x256:
# m/8 x 16 1.55, m/4 x 32 1.15, m/8 x 32 1.13; at 4195328x512: m/4 x 32
# 1.01, m/8 x 16 0.97, so m/4 x 16 stays.  The first point above the new
# cap, 33555456x64 (1024 * 32769), reads 0.99 because its tile is already
# fast (2.59 ns/elem); the deeper band is mixed and stays on the tile.
_T2D_ROWS16_CAST_G32_M_MAX = 1 << 25
# wave288: the cast g = 128 class (m = 4096 * odd) continues above
# the 8192 cap through m = 2^21 for n >= 16 and one slab.  Fresh-
# process public-entry A/B (cast tile -> rows, ms, bit exact, ns/elem
# in parentheses), m scan at n = 4160 (cfg m/4 x 128): 12288 179.9 ->
# 183.3 (0.98; repeats 0.97-1.16), 20480 298.2 -> 275.0 (1.08), 28672
# 418.1 -> 358.1 (1.17), 36864 535.9 -> 493.0 (1.09), 45056 655.2 ->
# 604.3 (1.08), 53248 772.0 -> 679.8 (1.14), 61440 893.3 -> 825.8
# (1.08), 69632 1009.9 -> 938.7 (1.08), 77824 1129.7 -> 1004.2 (1.12),
# 86016 1246.4 -> 1116.8 (1.12), 94208 1364.8 -> 1142.0 (1.20), 102400
# 1489.0 -> 1263.2 (1.18), 110592 1615.7 -> 1432.9 (1.13), 126976
# 1848.1 -> 1584.0 (1.17), 143360 2078.0 -> 1790.7 (1.16), 167936
# 2433.8 -> 2043.6 (1.19), 200704 2932.2 -> 2675.9 (1.10); deep m at
# n = 512: 528384 901.7 -> 791.0 (1.14), 1044480 1799.2 -> 1564.0
# (1.15), 2093056 3574.5 -> 3051.2 (1.17).  The tile stays at 3.48-3.52
# ns/elem at n = 4160.
# n boundary at m = 20480: with cfg m/4 x 128 the rows route loses
# below n = 512 (384 0.94, 192 0.68, 128 0.39, 64 0.85, 32 1.44 noisy),
# so n < 512 takes m/4 x 32 (kernel grid: n = 64 3.28 against 13.93 at
# BN 64, n = 128 3.33 against 10.63 at BN 128; public entry 16 1.15, 24
# 1.29, 32 1.32, 40 1.96, 48 2.16, 64 3.04, 96 1.70, 128 1.73, 192
# 1.41, 256 1.11, 384 1.14; n = 8 loses 0.83 and stays tile).  From
# n = 512: 512 1.23, 768 1.06, 1024 1.22, 2048 1.06, 4096 1.11, 6144
# 1.06, 8192 1.14, 12288 1.07, 16384 1.12, 32752 1.14, 32753 1.12,
# 32768 1.14, 65536 1.14.  The 12288 point is thin (0.97-1.16 across
# processes) and BN 128 alternates 2.8-3.1 with 3.5-3.6 at n = 512/2048;
# BN 32 ties 1.00-1.03 there.  slabs > 1 stays tile.
_T2D_ROWS16_CAST_G128_M_MAX = 1 << 21
# wave246: f32 rows with g <= 4 (and g = 8 above 2048) runs to 4096; measured
# to 4032 (g = 4) and 3968 (g = 8).
_T2D_ROWS32_M_MAX = 4096
# wave262: the g = 16 below-4m branch runs to m = 8192 (measured through
# 7936).  The next g = 16 value is 8448, whose below-4m band is mixed
# (n = m / 2m read 0.98 / 0.88 at 11008, 0.98 at 14592) and stays on the
# existing branches.
_T2D_ROWS32_G16_LOW_M_MAX = 8192
# wave256: f32 same-width g = 16 above 2048 runs on the rows kernel to 8192
# (measured through m = 7936; the 8448/8960 tile cliff is left out).
# wave257: cap raised to 16384 (measured through m = 16128; the tile cliff
# keeps both aligned and non-aligned n on rows, 1.30-1.56x).
# wave258: the same high band opens the g >= 32 classes; cap shared.
# wave259: cap raised to 20480 (probed through 20480; 20480x81952 is
# 6.25 GiB a tensor, three in flight 18.75 GiB of the 31 GiB board).
_T2D_ROWS32_HIGH_M_MAX = 20480
# wave263: tile cliff on total plane size in elements; see _t2d_rows_ok.
_T2D_ROWS32_CLIFF_ELEMS = 1 << 28
# wave265: the cliff band extends past the 20480 cap to m = 32512
# (the next step, 32768 with its 128 KiB rows, stays tile).
_T2D_ROWS32_CLIFF_M_MAX = 32512
# wave269: the g = 16 above-20480 band runs on rows through m = 40960
# (measured through 40704; the next g = 16 value, 41216, stays tile).
# Fresh-process public-entry A/B (tile -> rows, ns/elem): 33024x768
# 2.90 -> 2.33 (1.24x), 33024x2000 2.77 -> 2.32 (1.19), 33024x8000
# 2.76 -> 2.26 (1.22), 33024x8192 3.94 -> 2.36 (1.67), 33536x8000
# 4.02 -> 2.28 (1.76), 34048x8000 4.20 -> 2.46 (1.71), 34560x6000
# 2.65 -> 2.21 (1.20), 35584x4000 2.69 -> 2.20 (1.22), 36608x4000
# 2.61 -> 2.21 (1.18), 37632x4000 2.68 -> 2.21 (1.21), 39680x3000
# 2.65 -> 2.20 (1.20), 40704x3000 2.67 -> 2.20 (1.21), 40704x4096
# 2.58 -> 2.22 (1.16).  Rows stays flat at 2.2-2.3 ns/elem; the tile is
# 2.6-2.9 under the pad cliff and 3.9-4.2 above it.
# wave270: the same band continues past 40960 through m = 131072 (measured
# through 130816; the next g = 16 value, 131328, stays tile).  Rows holds
# 2.13-2.26 ns/elem while the tile reads 2.63-8.91 (pad cliffs and bad
# strides such as 65280 = 0xFF00): 41216x3000 1.19x, 41216x8000 1.75x,
# 41728x3000 1.19x, 42240x3000 1.20x, 42240x8000 1.75x, 43264x4000 1.19x,
# 45312x3000 1.19x, 48384x4000 1.23x, 51456x3000 1.21x, 55552x3000 1.22x,
# 61696x2000 1.24x, 65280x2000 2.86x, 65280x8000 3.23x, 69888x2000 1.25x,
# 75008x2000 1.24x, 82176x2000 1.26x, 98048x2000 2.22x, 104704x2000 1.27x,
# 130816x1024 1.39x, 130816x2000 4.04x.
# wave271: the band runs on past 131072 through m = 524544 (measured; the
# next g = 16 value, 525056, stays tile).  Rows holds 2.10-2.21 ns/elem
# except in a narrow bad step around 2^18 (261888..262400: rows 5.2, tile
# 7.8-10.1) and 2^19 (524032..524544: rows 5.8, tile 8.0-11.8), while the
# tile reads 2.5-4.0 under the pad cliff elsewhere.  Fresh-process tile ->
# rows factors: 131328x768 1.24, 131328x1024 1.21, 131328x2000 1.79,
# 131840x1024 1.23, 131840x2000 1.90, 132352x1024 1.18, 132352x2000 1.89,
# 133376x2000 1.89, 135424x2000 1.87, 143616x2000 1.88, 164096x1024 1.17,
# 164096x2000 1.86, 196864x1024 1.17, 196864x2000 1.86, 261376x768 1.38,
# 261376x1024 1.24, 261376x2000 1.96, 261888x768 1.95, 261888x1024 1.29,
# 261888x2000 1.79, 262400x1024 1.51, 262912x1024 1.83, 327424x1024 1.90,
# 393472x1024 1.81, 524032x768 2.03, 524032x1024 1.42, 524544x1024 1.38.
# wave272: the above-20480 cfg moves from m/8 x 32 (2.09-2.21 ns/elem) to
# m/4 x 16, which reads 1.21-1.42 on the same band: 41216x3000 1.42,
# 48384x4000 1.42, 65280x2000 1.36, 98048x2000 1.35, 131328x1024 1.28,
# 131328x2000 1.40, 164096x2000 1.33, 20736x8000 1.76, 261376x1024 1.22,
# 327424x1024 1.21, 393472x1024 1.25.  A source row stride within 1 KiB of a
# 1 MiB multiple (m % 2^18 == +-256) collapses the 32- and 16-lane loads
# alike (5.2-5.8); BN = 8 reads 2.19-2.40 there (261888x1024 2.25,
# 262400x1024 2.25, 524032x1024 2.25, 524544x1024 2.19, 524032x768 2.35).
# Exact 1 MiB strides (m % 2^18 == 0, g = 256) join rows with BN = 8 too
# (262144x1024 9.86 tile -> 2.91, 524288x1024 -> 2.90).
# wave273: the g = 16 band and the exact 1 MiB strides run on through
# m = 1048576 (2^20).  Fresh-process public-entry A/B (tile -> rows, ms):
# 525056x768 1645.8 -> 485.7 (3.39x), 525056x1024 2124.7 -> 649.8 (3.27),
# 525568x1024 2122.0 -> 644.4 (3.29), 526080x1024 2136.5 -> 644.0 (3.32),
# 526592x1024 2133.0 -> 643.3 (3.32), 527104x1024 2136.4 -> 643.5 (3.32),
# 786176x768 (3 MiB - 1 KiB bad stride) 6794.7 -> 1270.5 (5.35),
# 786432x768 (g = 256 exact 3 MiB) 6791.0 -> 1818.7 (3.73), 1048320x768
# (4 MiB - 1 KiB bad stride) 9345.4 -> 1565.4 (5.97), 1048576x768 (exact
# 4 MiB) 9965.2 -> 2362.8 (4.22).
# wave274: both bands run on through m = 2097152 (2^21).  Fresh-process
# public-entry A/B (tile -> rows, ms): 1048832x768 (4 MiB + 1 KiB bad
# stride) 3269.1 -> 1683.7 (1.94x), 1048832x1024 8641.2 -> 2057.3 (4.20),
# 1049344x768 3234.5 -> 968.8 (3.34), 1052416x768 3229.2 -> 957.3 (3.37),
# 1310720x768 (exact 5 MiB) 11316.8 -> 2920.1 (3.88), 1572864x768 (exact
# 6 MiB) 35423.7 -> 3497.7 (10.13), 1572864x1024 50059.7 -> 4645.3
# (10.78), 2097152x768 (exact 8 MiB) 46761.4 -> 4662.9 (10.03).  Rows
# holds 1.18-1.20 ns/elem at the ordinary g = 16 shapes, 2.09 on the bad
# stride, 2.88-2.90 on the exact strides; the tile collapses at 6-8 MiB
# strides (29 ns/elem).  m past 2^21 stays tile.
_T2D_ROWS32_G16_HIGH_M_MAX = 1 << 21
# wave275: the 2^28 cliff band above the old 32512 cap also pays on rows
# for the other high-g classes (the tile reads 3.8-9.2 ns/elem there).
# Fresh-process public-entry A/B (tile -> rows, ms): 32768x8192 (g = 256)
# 1941.3 -> 1288.9 (1.51x), 49152x5462 1108.9 -> 1025.7 (1.08),
# 65536x4096 2298.0 -> 1233.4 (1.86), 131072x2048 2462.4 -> 890.0 (2.77),
# 516608x1024 (g = 32) 2106.8 -> 1283.9 (1.64), 517632x1024 2112.6 ->
# 1301.0 (1.62), 516608x768 1620.5 -> 966.1 (1.68), 517120x1024 (g = 64)
# 2020.3 -> 1295.9 (1.56), 518144x1024 (g = 128) 2044.3 -> 1542.1 (1.33),
# 516096x1024 (g = 256) 2099.1 -> 1541.6 (1.36), 520192x1024 2027.2 ->
# 1545.2 (1.31), 262656x1024 (g = 32) 1087.2 -> 669.1 (1.62), 1048064x1024
# (g = 32) 4455.9 -> 2567.8 (1.74).  Below the cliff the same classes stay
# tile (254464x1024 2.48 -> 2.49, 33792x7936 2.71 -> 2.71) and 34816x7700 /
# 40960x6554 tie (1.03 / 0.99).  Config m/4 x 16 at g = 32, m/4 x 8 at
# g = 64/128/256 (grid at 517120: 2.44 against 3.24-3.36; 518144: 2.92
# against 3.24-3.60; 516096: 2.93 against 3.23-3.60).
# wave266: the cliff is the padded scratch buffer the tile route
# allocates (see _t2d_pad_elems); the pad-over band joins the same
# 2^28 line.
# wave267: the scratch cliff sits at 1 GiB - 128 KiB of bytes, not
# 1 GiB - 64 KiB: 4608x58048 and 3584x74560 (pad 2^28 - 21504 /
# - 19456 elements) are still slow (1.22x / 1.63x on rows) while
# 2560x104192 and 2304x104192 (pad 2^28 - 36864) reuse and keep the
# tile.  Slack is 32K elements (2^28 - 32768 = 1 GiB - 128 KiB).
_T2D_ROWS32_CLIFF_PAD_SLACK = 1 << 15
_T2D_ROWS32_PAD_CLIFF = (_T2D_ROWS32_CLIFF_ELEMS
                         - _T2D_ROWS32_CLIFF_PAD_SLACK)
# wave267: same-width 16-bit tiles cross the same byte cliff at
# 2^29 - 65536 elements (1 GiB - 128 KiB of f16 scratch); see
# _t2d_rows16_ok.
_T2D_PAD16_CLIFF_ELEMS = 1 << 29
_T2D_PAD16_CLIFF_SLACK = 1 << 16
_T2D_PAD16_CLIFF = _T2D_PAD16_CLIFF_ELEMS - _T2D_PAD16_CLIFF_SLACK
# wave268: the g = 16 class above the 20480 cap runs rows for every n >= 768,
# not only past the pad cliff (fresh-process public-entry A/B, tile -> rows,
# ns/elem): 20736x1000 2.75 -> 2.22 (1.24x), 20736x8000 2.76 -> 2.32
# (1.19), 21760x8000 2.76 -> 2.28 (1.21), 22784x8000 2.74 -> 2.31 (1.19),
# 28928x2000 2.70 -> 2.21 (1.23), 30464x2000 2.67 -> 2.18 (1.23),
# 31488x8000 2.73 -> 2.25 (1.21).  m = 32512 is worse: its 512x64 padded
# tile collapses to 4.8 ns/elem whenever n % 512 != 0 (32512x768 2.22x,
# 32512x2000 2.20x, 32512x8000 2.12x) while the aligned 32512x8192 tile
# keeps 2.56 ns and still loses 1.12x.  Past 4m the rule still pays
# (20736x82944 3.78 -> 2.83, 1.34x; 20736x83000 3.97 -> 2.86, 1.39x).
# g = 64 / 32 below the cliff lose on rows (21504x8000 0.81, 31744x6000
# 0.78, 32256x5000 0.85) and stay tile.
# wave248: the narrowing cast (f32 -> f16/bf16) rows gate runs to 8192 above
# 2048; measured to m = 8096 (g = 2) and m = 7936 (g = 16).
_T2D_ROWS32CAST_M_MAX = 8192

# wave236: at g = 8 the 256-lane launch is not merely mis-sized, the whole
# shape is 10-30% off its best.  Splitting the destination rows into four
# equal blocks (BM = m/4, always a multiple of 32 since g = 8 means m is a
# multiple of 128) with BN = 64 measured best at every g = 8 row count the
# gate can see.  Measured on the board, interleaved A/B, min of 7-9 (ms,
# shipped rows / tile -> this rule): 384x16384 12.7 -> 11.3, 640x8192 19.6 ->
# 12.2, 896x8192 27.1 -> 16.0, 896x4000 13.0 -> 8.2, 1152x4608 17.9 (tile) ->
# 11.3, 1152x8192 32.7 -> 20.5, 1408x8192 33.7 -> 25.0, 1664x8192 43.7 ->
# 29.1, 1920x8192 44.6 -> 33.6, 1920x8000 44.5 -> 34.3.  m = 128 keeps the
# old 32x256 (4 blocks of 32 rows x 64 lanes lose 1.2 -> 1.4 ms: too small a
# program), so the branch starts at m = 384.  The g >= 16 launches keep
# wave234's BN = 8192/g rule: 128x128 stays best at 1024x8192 (31.3 ms).
def _t2d_rows_g(m, esz):
    """Source row stride in L1 lines, folded onto the 256 sets."""
    lines = m * esz // 64
    return gcd(lines, 256) if lines else 1


# wave246: the f32 rows gate opens the g <= 4 classes above m = 1024 too,
# and (above the old 2048 cap) g <= 4 and g = 8 up to 4096.  Geometry is
# BM = m/4, BN = 128 for g <= 4 and BM = m/4, BN = 64 for g = 8 (wave236's
# rule), the same row-block split wave245 shipped for 16-bit.  Direct kernel
# vs the tile path, min of 3x3, bit exact (ms, tile -> rows):
#   1088x8192 22.1 -> 19.4 (1.14), 1216 24.5 -> 21.5 (1.14), 1600 31.9 ->
#   28.0 (1.14), 1984 38.9 -> 34.3 (1.13); n near 4m: 1088x4608 12.1 -> 11.1
#   (1.09), 1216x6144 17.8 -> 16.1 (1.10), 1984x8192 39.2 -> 34.4 (1.14);
#   above 2048 (n = 16384): 2080 90.0 -> 72.3 (1.25), 2112 92.1 -> 75.3
#   (1.22), 2336 99.8 -> 80.6 (1.24), 2752 119.8 -> 97.3 (1.23), 3008 129.2
#   -> 107.2 (1.21), 3520 151.3 -> 124.6 (1.21), 4032 173.2 -> 142.0 (1.22);
#   n near 4m: 2112x9216 46.1 -> 41.1 (1.12), 2752x11776 76.2 -> 68.9 (1.11);
#   g = 8 above 2048: 2176x8704 46.7 -> 42.5 (1.10), 2432x9728 58.1 -> 53.1
#   (1.10), 2688x10752 70.5 -> 64.6 (1.09), 3200x12800 101.1 -> 93.9 (1.08),
#   3456x16384 155.3 -> 136.5 (1.14), 3968x16384 177.9 -> 156.0 (1.14),
#   3968x15872 156.9 -> 151.2 (1.04); g >= 16 above 2048 stays on the tile
#   (2560x10240 69.3 tile vs 85.8 rows, 3072x12288 100.1 vs 133.9) and 4224
#   g = 8 only gains 1.04, so the cap sits at 4096.
# The same geometry also replaces the old 32x256 launch on the g <= 4 classes
# below 1024: public entry (shipped rows -> m/4 x 128), min of 3x3 (ms):
#   192x8192 3.68 -> 2.22 (1.66), 320 6.31 -> 2.65 (2.38), 448 7.71 -> 3.89
#   (1.98), 576 19.63 -> 10.24 (1.92), 704 22.03 -> 12.25 (1.80), 832 25.49
#   -> 14.25 (1.79), 960 28.88 -> 16.46 (1.75); g = 2 band n = 8192 288 1.38,
#   352 1.31, 416 1.24, 480 1.15, 544 1.30, 608 1.24, 672 1.29, 736 1.21,
#   800 1.30, 864 1.25, 928 1.29, 992 1.26; n = 4096 160 1.28, 224 1.15,
#   288 1.47, 352 1.42, 416 1.33, 480 1.19.  m = 64/96 keep 32x256 (m/4 below
#   32 rows loses 0.92 at 96x4096), m = 128 (g = 8) keeps 32x256 (1.03), and
#   g >= 8 keeps the existing g = 8 / g >= 16 launches.
#
# wave246 narrowing cast gate (desz == 2, f32 -> f16/bf16): the old f32 gate
# sent every narrowing cast to rows with the same-width cfg, which loses at
# 384x4096 2.52 -> 3.64 (0.69), 768x8192 17.84 -> 22.13 (0.81), 832 9.50 ->
# 12.94 (0.73), 960x4096 10.66 -> 14.69 (0.73), 2048x8192 63.0 -> 69.8 (0.90)
# because half-width stores are only 64 B at BN = 32 and the 32x256 launch is
# wrong for g = 4.  A dedicated gate takes g <= 4 (m % 32 == 0, 96..2048) with
# BM = m/4, BN = 128, the power-of-two m <= 1024 classes (m = 128/256/512/1024,
# 32x256 below 1024) where the cast tile collapses (256x8192 tile 21.2 -> rows 4.1,
# 512x8192 21.1 -> 11.0), and above 1024 the g = 16 / 32 classes (m = 1280,
# 1536, 1792) with the wave239/240 f32 cfg (1280x8192 tile 34.7 -> 32.3, 1536
# 44.6 -> 41.8, 1792 48.4 -> 43.4).  Public entry (tile -> rows, min of 9-15):
# 96x4096 1.28 -> 0.78 (1.64), 128 1.73 -> 1.35 (1.28), 160 1.87 -> 1.04
# (1.81), 192 2.36 -> 1.86 (1.27), 224 2.47 -> 1.26 (1.97), 256 7.35 -> 2.33
# (3.16), 512 11.35 -> 5.58 (2.03), 320x4096 with m/4x128 1.49 vs tile 2.29
# (1.54), 448 1.89 vs 3.42 (1.81), 704 6.15 vs 8.02 (1.30), 832 7.24 vs 9.86
# (1.36), 960 8.35 vs 11.06 (1.32), 192 m/4x128 1.10 vs 2.43 (2.21); g <= 4
# above 1024: 1088x8192 20.2 -> 18.4 (1.10), 1984 35.4 -> 33.1 (1.07),
# 1088x16384 42.5 -> 36.2 (1.17), 1984x16384 76.5 -> 65.4 (1.17).  g = 8
# above 1024 stays on the tile (1152x8192 21.7 tile vs 25.4 rows, 1408 26.6
# vs 30.9, 1664 31.4 vs 36.2, 1920 36.0 vs 41.4), as do m = 2048 (63.0 vs
# 69.8) and m = 1024; non-power-of-two g >= 8 below 1024 also stays on the
# tile (384 2.58 vs rows 4.10, 640 7.39 vs 7.78, 768 8.53 vs 10.66, 896
# 10.35 vs 10.65; 384/768 flip to rows-faster only in the sense that the tile
# is faster).  m = 96 keeps 32x256 (m/4 = 24 rows loses 0.79 -> 0.94).
# src side follows (512x4096 10.54 -> 5.80, 256 7.19 -> 2.45, 128 2.24 ->
# 1.72, 192 2.52 -> 2.11).
# wave256: the f32 same-width g = 16 class above m = 2048 is not all tile.
# The f32 pad tile only switches to 256x128 when n % 512 == 0 (wave241); for
# every other n it keeps 512x64 and its destination store slows, while the
# rows kernel stays flat (direct rows vs public-entry tile, interleaved, min
# of 3x3, bit exact, ms at n = 4m + 32): 2304 57.4 -> 50.8 (1.13), 2816
# 84.6 -> 76.5 (1.11), 3328 122.2 -> 113.5 (1.08), 3840 158.9 -> 151.7
# (1.05), 4352 217.6 -> 194.7 (1.12), 4864 274.3 -> 242.5 (1.13), 5376
# 330.7 -> 297.3 (1.11), 5888 386.0 -> 357.5 (1.08), 6400 460.2 -> 428.7
# (1.07), 6912 538.7 -> 499.3 (1.08), 7424 628.2 -> 584.2 (1.08), 7936
# 735.8 -> 682.1 (1.08).  8448/8960 read 1.49-1.54 but their tile path has a
# cliff (tile 4.0-4.4 ns/elem vs 2.7) and stay out of this gate.  Aligned n
# (n % 512 == 0) keep the 256x128 pad tile and rows wins only for m >= 4352
# (4352 1.07, 4864 1.05, 5376 1.05, 5888 1.02, 6400 1.01-1.02) while 3328 /
# 3840 read 1.00 and 6912 / 7424 / 7936 0.99-1.01, so aligned n take rows
# only for 4352 <= m <= 6400.  m = 2304/2816 also win on aligned n near 4m
# (1.02-1.06) but lose 2-8% past n = 12288 (16384 reads 0.92), so their
# non-aligned branch is capped at n <= 14336; m > 2816 keeps no n cap (4352
# reads 1.05-1.07 at 20480).  Non-16-aligned n follow the same win (2304
# 9217 1.04, 9224 1.08; 4352 17424 1.15), so no further n guard is used.
# Cfg: BM = m/4, BN = 32 through m = 2816 (2304 1.04-1.11, 2816 1.06-1.10);
# above that BM = m/8, BN = 32 (m/4 x 32 loses 3328 0.98, 3840 0.92, 4352
# 0.92, 4864 0.93 at n = 4m while m/8 x 32 reads 3328 1.02-1.08, 3840
# 1.01-1.05, 4352 1.05-1.13, 4864 1.05-1.13; 5376 1.05-1.12, 5888
# 1.02-1.09 and 6400 1.01-1.09 follow).  Cap m <= 8192 (measured to 7936).
# g = 8 and g = 32/64 above 2048 keep losing to the tile (2560 10256 0.81,
# 3072 12304 0.72, 3584 14352 0.81) and stay off; the g <= 4 / g = 8 gate
# and its 4096 cap are unchanged.
# wave257: the f32 g = 16 rows gate runs to m = 16384 (measured through
# m = 16128).  The 8448/8960 cliff is not a corner: every g = 16 m from
# 8448 to 16128 wins on both aligned and non-aligned n.  Direct rows
# (BM = m/8, BN = 32) vs public-entry tile, min of 2x2, bit exact, n = 4m
# then 4m + 32 (ms, tile -> rows): 8448 1105 -> 780 (1.42) / 1208 -> 811
# (1.49), 8960 1204 -> 907 (1.33) / 1299 -> 889 (1.46), 9472 1344 -> 997
# (1.35) / 1433 -> 995 (1.44), 9984 1493 -> 1140 (1.31) / 1563 -> 1116
# (1.40), 10496 1654 -> 1250 (1.32) / 1762 -> 1253 (1.41), 11008 1811 ->
# 1367 (1.33) / 1924 -> 1376 (1.40), 11520 1972 -> 1523 (1.30) / 2104 ->
# 1510 (1.39), 12032 2149 -> 1642 (1.31) / 2255 -> 1633 (1.38), 12544
# 2348 -> 1801 (1.30) / 2517 -> 1787 (1.41), 13056 2534 -> 1941 (1.31) /
# 2710 -> 1934 (1.40), 13568 2770 -> 2094 (1.32) / 2925 -> 2088 (1.40),
# 14080 2967 -> 2263 (1.31) / 3104 -> 2254 (1.38), 14592 3202 -> 2428
# (1.32) / 3415 -> 2411 (1.42), 15104 3409 -> 2595 (1.31) / 3612 -> 2579
# (1.40), 15616 3661 -> 2767 (1.32) / 3888 -> 2762 (1.41), 16128 3885 ->
# 2943 (1.32) / 4056 -> 2934 (1.38).  n sweep at m = 8448 and 8960, aligned
# n = 33792..49152 and non-aligned 33824..49216, all read 1.41-1.56x.  Cfg
# scan at 8448/8960 keeps BM = m/8, BN = 32 (m/4 x 32 reads 0.99/0.96,
# m/16 x 32 0.95/0.99, BN = 64/128/256 0.78-0.88).  Other g classes above
# 8192 also edge out the tile (8704 g = 32 1.18, 9728 g = 32 1.16, 8192 /
# 9216 1.07, 10240 1.04, 12288/13312 1.01, 14336 0.99, 15360 0.99) and
# stay off this wave.
# wave258: the m >= 8192 tile cliff is not specific to g = 16: every f32
# same-width g >= 32 class wins on rows there too, with its shipped cfg.
# Direct rows vs public-entry tile, min of 2x2, bit exact (ms, tile -> rows,
# non-aligned n = 4m + 32): g = 32 (m/4 x 128) 8704x34848 1247 -> 1002
# (1.25), 12800x51232 2671 -> 2149 (1.24), 15872x63520 3997 -> 3282
# (1.22); aligned n = 4m reads 1.16-1.19; n sweep 4m..8m at 8704/9728 on
# m/16 x 128 keeps 1.21-1.27 on both aligned and non-aligned n.  g = 64
# (m/4 x 128):
# 9216x36896 1373 -> 1199 (1.15), 11264 1.15, 13312 1.14, 15360 1.15;
# aligned 1.08-1.11.  g = 128 (m/4 x 64): 10240 1.08, 14336 1.06 (aligned
# 1.06).  g = 256 (m/4 x 64): 8192 1.11 (aligned 1.07), 12288 1.07, 16384
# aligned 1.18 but non-aligned 0.88 (the 256x128 pad tile collapses on
# aligned n there, the 512x64 tile does not), so g = 256 takes non-aligned
# n only through 12288 and aligned n (n % 512 == 0) through 16384.  Below
# the cliff g = 32 loses: 2560..7680 read 0.74-0.88 on rows (bench 512*odd,
# n = 4m and 4m + 32; tile 2.6-3.0 ns/elem below 8192, 3.9-4.1 above).
# Cfg scan at 8704/12800/15872: BN = 128 is 10-15% ahead of BN = 32/64
# for g = 32 (1.24 vs 1.09-1.15), BM = m/4, m/8 and m/16 within 2%, so the
# shipped (m/4, BN by g) stays; BN = 128 collapses for g = 128/256 (10240
# 0.81, 12288 0.55, 14336 0.90).  Cap 16384 (measured to 16384; next
# g = 32 m = 16896 left out).
# wave259: the high band runs to m = 20480.  Direct rows vs public-entry
# tile, fresh process per shape, min of 2x2, bit exact, n = 4m + 32
# unless noted (ms, tile -> rows): g = 16 (m/8 x 32) 16640 4422 -> 3159
# (1.40), 18176 5092 -> 3720 (1.37), 19200 5854 -> 4151 (1.41), 20224
# 6461 -> 4694 (1.38); g = 32 (m/4 x 128) 16896 4491 -> 3720 (1.21),
# 17920 5032 -> 4171 (1.21), 18944 5686 -> 4669 (1.22), 19968 6211 ->
# 5170 (1.20); g = 64 (m/4 x 128) 17408 4689 -> 4236 (1.11), 19456 5872
# -> 5337 (1.10); g = 128 (m/4 x 64) 18432 5416 -> 5019 (1.08; BN 32
# 0.96-0.99, BN 128 0.84-0.88); g = 256 (m/4 x 64) 20480 6636 -> 6183
# (1.07) at 4m + 32 and 6477 -> 6140 (1.06) at 4m.  The 16384 g = 256
# split is unchanged (aligned 1.13, non-aligned 0.85), so g = 256
# non-aligned n reopens only at m = 20480 (m <= 12288 already open).
# Cfg unchanged.
# wave260: boundary review of the f32 same-width rows gate.  Two findings.
# (1) The old n >= 4m rule is stale for the g <= 4 and g = 8 classes: rows
# wins at every ratio down to n = 768 (n = 4m - 1 included).  Direct rows vs
# public-entry tile, interleaved, min of 2x2-3x3, bit exact (ms, tile ->
# rows): 1088x1088 3.60 -> 2.88 (1.25), 1088x4351 12.13 -> 11.35 (1.07),
# 1216x2432 7.74 -> 6.64 (1.17), 1600x1600 7.17 -> 5.81 (1.23), 1984x3968
# 19.00 -> 17.06 (1.11), 2080x2080 11.08 -> 8.96 (1.24), 3008x768 5.70 ->
# 5.09 (1.12), 4032x8064 77.36 -> 67.54 (1.15), 528x768 0.97 -> 0.61 (1.58),
# 1040x1040 3.08 -> 2.47 (1.24), 1152x1152 3.93 -> 3.22 (1.22), 1152x4607
# 13.80 -> 13.23 (1.04), 2176x768 4.48 -> 3.84 (1.17), 3968x1536 14.88 ->
# 13.21 (1.13); 232-576 widths read 1.3-1.8x at n = 768..1536.  Below
# n = 768 the narrow 1024x16 tile still wins on the large-m shapes (3008x512
# 0.79, 4032x512 0.77, 3008x384 0.61) while small m is mixed (1600x256 1.34,
# 1600x384 0.92, 1600x176 0.99), so the branch keeps n >= 768 and leaves
# n < 768 on tile.  g = 16 below 4m also won the two probed shapes
# (2304x2304 1.13, 2304x4608 1.07) but g = 32 loses (2560x2560 0.84) and
# stays out; the g <= 4 / g = 8 branch still stops at m = 4096 (4224x16896
# g = 8 stays tile).
# (2) Shapes with m % 4 != 0 hit the floor m//4 cfg: cdiv(m, m//4) runs a
# fifth full BM-iteration block with almost every row masked out.  Using
# ceil(m/4) (ceil(m/8) for the m > 2816 g = 16 branch, ceil(m/4) for
# g >= 16) keeps four blocks: public entry 1001x4004 17.36 -> 9.27 (1.87),
# 1002x4008 16.69 -> 9.09 (1.84), 1298x5192 26.58 -> 14.68 (1.81),
# 3002x12008 143.06 -> 75.33 (1.90), 4030x16120 282.63 -> 147.13 (1.92).
# Canonical m (multiple of 16) resolves to the same BM as before.  m % 32
# == 16 (g = 1) shapes were probed and win as well: 1040x4160 11.03 -> 9.58
# (1.15), 1040x16384 45.44 -> 36.84 (1.23), 1104x4416 12.17 -> 10.52
# (1.16), and the small non-16-multiple m = 100/132/68/80/96 read 1.7-3.0x.
# wave261: the same boundary review for the g = 16 class and the legacy
# m <= 2048 gate (f32 same-width, direct rows vs public-entry tile,
# interleaved, min of 2x2-3x3, bit exact, both directions).
# (1) g = 16 (m = 256*odd: 768, 1280, 1792, 2304, 2816, 3328, 3840) wins
# below 4m as well, from n = 768: 768x768 1.01, 768x1152 1.08, 768x2304
# 1.01, 1280x768 1.17, 1280x1280 1.10, 1280x2560 1.06, 1792x768 1.12,
# 1792x1792 1.10, 1792x5376 1.07, 2304x768 1.17, 2304x2304 1.12,
# 2304x6912 1.09, 2816x768 1.18, 2816x2816 1.11, 2816x5632 1.08,
# 3328x768 1.13, 3328x3328 1.07, 3328x9984 1.06, 3840x768 1.12,
# 3840x3840 1.07, 3840x11520 1.05; 4m - 1 boundary 2304x9215 1.03,
# 2816x11263 1.01.  n = 512 loses for m >= 1792 (2304x512 0.73, 2816x512
# 0.71, 3328x512 0.69, 3840x512 0.69; 768x512 1.17, 1280x512 1.13), so the
# floor stays n >= 768.  n >= 4m is left on the existing branches.
# (2) The legacy m <= 2048 gate still sent the g >= 32 classes to rows even
# though the wave240/241 tile (orientation swap + 256x128 pad tile) now
# beats every rows cfg there by 1.2-1.5x: 1536 (g = 32) 1536x6144 31.30 ->
# 25.08 (1.25), 8192 41.57 -> 33.42 (1.24), 16384 86.09 -> 67.28 (1.28),
# 6208 1.19; 1024 (g = 64) 4096 15.48 -> 11.70 (1.32), 8191 1.32, 8192
# 30.56 -> 22.59 (1.35), 16384 61.80 -> 45.06 (1.37); 2048 (g = 128) 8192
# 61.02 -> 44.16 (1.38), 8200 1.35, 16384 130.92 -> 88.57 (1.48).  A nine
# cfg scan at 1536/1024/2048 (BM 32..m/4, BN 32..256) never closed the gap:
# best rows still read 0.79-0.81 tile at 1536, 0.73 at 1024, 0.74 at 2048
# (BN 256 collapses to 0.13-0.26 on g >= 64).  Those classes return to the
# tile.  m = 512 (g = 32, m < 768 keeps the default 32x256 cfg) keeps rows
# and opens n >= 768: 512x768 1.35, 512x1536 1.07, 512x2047 1.35 (512x512
# reads 0.94 and stays tile).  src side follows: 2304x2304 1.10, 768x1536
# 1.03, 512x1536 1.08, 1536x6144 1.23, 1024x8192 1.36, 2048x8192 1.39;
# slabs 2x2304x2304 1.12, 2x512x1536 1.42, 2x1024x8192 1.35.
# wave262: the g = 16 below-4m branch extends from m <= 4096 to m <= 8192
# (m = 4352..7936), same n >= 768 floor.  Direct rows kernel with the
# shipped cfg (m/8 x 32) vs public-entry tile, interleaved, min of 2x2,
# bit exact: n = 768 1.22-1.27 (4352x768 1.27, 4864 1.26, 5376 1.25,
# 5888 1.25, 6400 1.23, 6912 1.23, 7424 1.22, 7936 1.23), 1024 1.18-1.26,
# 1536 1.15-1.19, 2048 1.12-1.13, 3072 1.10-1.12, n = m 1.11-1.14,
# 1.5m 1.09-1.17, 2m 1.00-1.14, 3m 1.04-1.13, 4m - 1 1.01-1.09 for m <= 6912.
# For m = 7424/7936 the last 6% before 4m turns into a 1-4% loss (7424x29695
# 0.98, 7936x31743 0.97; 3.9m 0.99 / 0.96) while 3.75m still wins (7424 27840
# 1.04, 7936 29760 1.03), so m > 6912 keeps n <= 3.75m on rows.
# n = 512 still loses (0.68-0.71; tile 1024x16), so the floor stays 768.
# n >= 4m is untouched (aligned n for 6912..7936 still tile per wave256).
# Above the cap the below-4m band is mixed: 8448 1.20/1.16/1.16/0.98 at
# n = 768/2048/m/2m, 11008 1.17/1.07/1.04/0.88, 14592 1.18/1.06/0.98/1.33,
# 18176 1.23/1.09/1.35/1.31 (n = 512 0.68-0.71 throughout), so 8448+ is
# not opened here.
# wave263: the tile cliff is a total-size threshold, not an n/m ratio.  The
# f32 tile route (padded buffer copy + pad kernel) jumps from ~2.7 to ~3.9-4.2
# ns/elem once the plane crosses 2^28 elements (1 GiB f32), and to ~5.5-5.9
# ns/elem for m < 8192 with huge n.  Direct rows vs public-entry tile,
# interleaved, min of 2x2, bit exact, sweep across 2^28: m = 8704 (g = 32)
# 267.4M 2.66, 268.4M 2.98, 269.6M 3.98, 271.8M 3.92, 276.3M 3.89 (rows 3.30);
# m = 11264 (g = 64) 265.3M 2.63 -> 268.4M 4.18 (rows 3.81); m = 14336
# (g = 128) 267.9M 2.69 -> 268.4M 2.91 -> 271.6M 3.84 (rows 3.70).  Above the
# threshold rows wins for every g = 16/32/64/128 cell probed: high-band
# below-4m g = 32 8704x30976 1.21, 8704x34815 (4m - 1) 1.17, 11776x23552
# 1.17, 13824x19930 1.15, 15872x17424 1.20, 17920x15491 1.16, 19968x13955
# 1.17, 19968x19968 1.18; g = 64 11264x23831 1.10, 11264x24064 1.07,
# 13312x20676 1.07, 15360x17988 1.07, 17408x15932 1.09, 19456x14309 1.08;
# g = 128 10240x30720 1.05, 10240x38400 1.04, 14336x19456 1.04, 18432x15075
# 1.06; g = 16 16640x16643 1.35, 18176x15280 1.43,
# 19200x14493 1.40, 20224x13785 1.42.  The same threshold catches the m < 8192
# shapes with n >= 4m that used to stay tile: 3584x75008 1.66, 3072x87424
# 1.59, 2560x104960 1.63, 2048x131136 1.50, 1536x174848 1.71, 6912x65536
# 1.41, 7936x40960 1.46, 8448x32768 1.47, 8448x33791 1.44.  Just below the
# threshold stays tile (8704x30840 0.89, 11264x23552 0.74, 14336x18724 0.76;
# 8192x32767 and 7680x30752 below it too).  g = 256 is left out (16384x32769
# reads 0.91; its cliff band wins 1.04-1.46 elsewhere and is a later item).
# Rule: 768 <= m <= 20480, m * n >= 2^28, g in (16, 32, 64, 128) -> rows.
# wave264: g = 256 (m a multiple of 4096) joins the 2^28 cliff band for
# m = 4096, 12288 and 20480 only.  Public-entry A/B (wave263 gate -> rows,
# interleaved, min of 2x2, bit exact, ns/elem tile -> rows): m = 4096
# 5.34-5.63 -> 3.80-4.56, wins at 65535 1.23, 65536 1.40, 65537 1.41,
# 98304 1.41, 100000 1.41, 131072 1.41 (below 2^28 49152 0.68 stays tile);
# m = 12288 3.86-4.20 -> 3.69-3.89, wins 21846 1.07, 22528 1.04, 24576
# 1.06, 32768 1.07, 45056 1.05, 49151 1.08 (21845 below 2^28 1.08 left
# out); m = 20480 3.87-4.05 -> 3.64-3.71, wins 13108 1.10, 16384 1.08,
# 20480 1.06, 32768 1.08, 49152 1.10, 65536 1.09.  m = 16384 loses on the
# (4096, 64) cfg: 16385 0.48, 16897 0.47, 20000 0.52, 32769 0.53, 40000
# 0.49, 49152 0.73 (rows 6.6-8.7 ns/elem against tile 4.0-5.4) and stays
# tile below 4m; m = 8192 already takes rows from n = 4m = 32768 (5.9
# ns/elem both arms) and is untouched.  Rule: g in (16, 32, 64, 128), or
# g = 256 with m in (4096, 12288, 20480).
# wave265: the 2^28 cliff band runs past the 20480 cap to m = 32512; the
# next m, 32768 (128 KiB rows), reads 4.7-9.0 ns/elem on rows against
# 7.0-7.2 on tile (0.79-0.90 in three fresh processes; 1.46 at 8192 once)
# and stays tile.  Public-entry A/B (wave264 gate -> rows, interleaved,
# min of 2x2, bit exact, ns/elem tile -> rows): g = 16 20736x12946 4.03
# -> 2.79 (1.45), 21760x12337 4.05 -> 2.76 (1.47), 28928x9280 3.93 ->
# 2.35 (1.67), 30464x8812 3.94 -> 2.44 (1.61), 32512x8257 6.03 -> 2.48
# (2.43); g = 32 20992x12788 4.01 -> 3.27 (1.22), 22016x12193 4.03 ->
# 3.34 (1.21), 28160x9533 4.01 -> 3.34 (1.20), 32256x8323 4.00 -> 3.32
# (1.20); g = 64 21504x12484 4.01 -> 3.50 (1.15), 23552x11398 4.04 ->
# 3.54 (1.14), 25600x10486 3.99 -> 3.49 (1.14), 27648x9710 3.96 -> 3.57
# (1.11), 29696x9040 3.95 -> 3.37 (1.17), 31744x8457 4.00 -> 3.51
# (1.14); g = 128 22528x11916 3.97 -> 3.61 (1.10), 26624x10083 4.03 ->
# 3.56 (1.13), 30720x8739 3.96 -> 3.50 (1.13); g = 256 24576x10923 3.95
# -> 3.65 (1.08), 28672x9363 4.01 -> 3.52 (1.14).  Three fresh processes
# on m = 21504..28672 read 1.02-1.15; below 2^28 at 0.85x rows loses
# (0.74-0.82).  Deep in the n < 4m band: g = 16 32512x16000 2.14,
# 20736x20000 1.41, g = 64 21504x25000 1.12 / 40000 1.16, g = 256
# 24576x25000 0.99 / 45000 1.02.  Rule: 20480 < m <= 32512, n < 4m,
# m * n >= 2^28, g in (16, 32, 64, 128) or g = 256 with m in (24576,
# 28672).
# wave266: the 2^28 cliff is the tile route's padded scratch buffer, not
# the raw plane.  The f32 tile route allocates pad[(nt * ptn), sm] with
# sm = cdiv(m, ptm) * ptm + 16; when that buffer reaches 1 GiB the
# allocator stops reusing it between calls and every copy pays its page
# faults (4096x65000, pad 1020 MiB: first call 1599 ms then 694 ms; the
# same shape at 4096x65535, pad 1028 MiB, stays 1547 ms every call, 5.76
# ns/elem).  Rows allocates nothing, so the cliff test is the padded size.
# Fresh-process public-entry A/B (wave265 gate -> rows, interleaved, min
# of 2, bit exact, ns/elem tile -> rows): 4096x65535 5.76 -> 4.02 (1.43),
# 4096x65280 5.46 -> 3.82 (1.43), 1536x174760 5.85 -> 3.48 (1.68),
# 1536x173056 5.42 -> 3.36 (1.62), 3584x74896 5.75 -> 3.36 (1.71),
# 3584x74624 5.61 -> 3.36 (1.67), 2048x130048 5.38 -> 3.71 (1.45),
# 2048x130176 5.61 -> 3.72 (1.51), 4608x58112 4.19 -> 3.34 (1.25),
# 8704x30840 4.27 -> 3.35 (1.27), 11264x23831 4.25 -> 3.71 (1.14),
# 14336x18724 4.18 -> 3.84 (1.09), 21504x12483 4.12 -> 3.59 (1.15),
# 32256x8320 3.95 -> 3.11 (1.27), 32512x8256 6.02 -> 2.27 (2.66).  The
# boundary sits between 2048x130048 (pad 2^28 - 16384, slow 5.38) and
# 1536x172928 (pad 2^28 - 51200, reuses 2.73 -> rows 0.81), so the gate
# takes pad >= 2^28 - 16384.  Pad-under neighbours keep the tile and lose
# on rows: 1536x172928 0.81, 3584x74496 0.81, 4608x57984 0.85,
# 4096x49152 0.69, 32256x8192 0.87.  m = 32512's own slow tile below the
# pad line (32512x8000 rows 2.08, 8192 1.13) is left for a later wave.


def _t2d_pad_elems(m, n, esz=4, desz=4):
    """Elements in the tile route's padded scratch buffer (0 if none).

    wave266: the scratch size is what actually crosses the 1 GiB allocator
    cliff; the rows gate uses it next to the raw m * n threshold.
    """
    tm, tn = _t2d_tile(m, n, esz, True, desz)
    if not _t2d_pad_ok(m, n, esz, desz, True, 1, tm, tn):
        return 0
    ptm, ptn = _t2d_pad_tile(m, n, esz) or (tm, tn)
    padw = _T2D_PAD16 if esz == 2 else _T2D_PAD
    sm = triton.cdiv(m, ptm) * ptm + padw
    return triton.cdiv(n, ptn) * ptn * sm


def _t2d_rows_ok(m, n, esz=4, desz=4):
    if m < 64 or m * n < (1 << 18):
        return False
    g = _t2d_rows_g(m, esz)
    if desz == 2:
        return _t2d_rows32cast_ok(m, n) if esz == 4 else False
    if desz != 4:
        if n < 4 * m:
            return False
        return m <= _T2D_ROWS_M_MAX and (m <= 1024 or g >= 8)
    if 128 <= m <= _T2D_ROWS32_M_MAX and (g <= 4 or g == 8):
        return n >= 768
    if g == 16 and 128 <= m <= _T2D_ROWS32_G16_LOW_M_MAX and n < 4 * m:
        if m > 6912 and n * 4 > 15 * m:
            return False
        return n >= 768
    if g == 32 and m <= 512:
        return n >= 768
    if (768 <= m <= _T2D_ROWS32_HIGH_M_MAX
            and (m * n >= _T2D_ROWS32_CLIFF_ELEMS
                 or _t2d_pad_elems(m, n) >= _T2D_ROWS32_PAD_CLIFF)
            and (g in (16, 32, 64, 128)
                 or (g == 256 and m in (4096, 12288, 20480)))):
        return True
    # wave268: the g = 16 class above the 20480 cap runs rows for every
    # n >= 768, cliff or not (see the wave268 note above the cliff
    # constants); the cliff band below keeps its n < 4m guard for the
    # other g classes.
    if (_T2D_ROWS32_HIGH_M_MAX < m <= _T2D_ROWS32_G16_HIGH_M_MAX
            and g == 16 and n >= 768):
        return True
    # wave276: the g = 8 class (m = 128 * odd) above the 4096 cap runs rows
    # for every n >= 768 below 4m, cliff or not.  Direct cfg grid, min of
    # 2x2 (ns/elem, tile -> m/4 x 16): 4992x1024 2.24 -> 1.73,
    # 8320x1024 2.25 -> 1.54, 16512x1024 2.21 -> 1.41, 32896x1024
    # 2.22 -> 1.30, 65664x1024 2.30 -> 1.27, 24704x4096 2.28 -> 1.48,
    # 32896x4096 2.35 -> 1.45, 8320x8192 2.47 -> 1.88, 32896x8192
    # 2.47 -> 1.73, 32896x10240 2.40 -> 2.00, 32896x11264 2.42 -> 2.10.
    # At n >= 12288 BN = 64 wins (32896x12288 2.16 against 2.22 and tile
    # 2.49; 32896x16384 2.29 against 2.81 and tile 2.75; 8320x16384 2.33
    # against 3.01 and tile 2.76; 4224x16384 2.29 against 3.20 and tile
    # 2.72), so the cfg keeps BN = 64 there.  Strides m*4 = k * 512 KiB
    # +- 512 B (m % 2^17 in (128, 130944)) collapse the tile (5.4-6.8)
    # and take BN = 8 above 2^17: 262016x1024 6.74 -> 2.16 (BN 16 4.01),
    # 262272x1024 6.75 -> 2.20 (3.93), 393344x1024 5.39 -> 2.25 (2.69),
    # 131200x1024 5.41 -> 2.57-2.73 (BN 16 2.73); 130944x1024 5.47 ->
    # 2.51 stays BN = 16.
    if (_T2D_ROWS32_M_MAX < m <= _T2D_ROWS32_G16_HIGH_M_MAX
            and g == 8 and n >= 768 and n < 4 * m):
        return True
    # wave277: the g = 8 class below the 20480 cap also runs rows past 4m.
    # Direct cfg grid, min of 2x2 (ns/elem, tile -> m/4 x 64): 4224x16896
    # 2.47 -> 2.39, 4224x32768 2.70 -> 2.38, 4992x19968 2.48 -> 2.38,
    # 6272x25088 2.49 -> 2.37, 7552x30208 2.47 -> 2.36, 8320x33280
    # 2.47 -> 2.36, 8320x65536 2.64 -> 2.35, 12416x49664 2.47 -> 2.33,
    # 12416x65536 2.67 -> 2.33, 16512x66048 2.49 -> 2.32.  Above 20480
    # wave269 already opens the n >= 4m band through 32512; past 32512
    # the band stays tile (4m planes exceed the 31 GiB board).
    if (_T2D_ROWS32_M_MAX < m <= _T2D_ROWS32_HIGH_M_MAX
            and g == 8 and n >= 4 * m):
        return True
    # wave275: the 2^28 cliff band runs past the 32512 cap for the other
    # high-g classes (n >= 768, n < 4m, pad cliff included).
    if (_T2D_ROWS32_CLIFF_M_MAX < m <= _T2D_ROWS32_G16_HIGH_M_MAX
            and n >= 768 and n < 4 * m
            and g in (32, 64, 128, 256)
            and (m * n >= _T2D_ROWS32_CLIFF_ELEMS
                 or _t2d_pad_elems(m, n) >= _T2D_ROWS32_PAD_CLIFF)):
        return True
    # wave279: g = 256 at m = 16384 also joins the 2^28 cliff band, but
    # only on 2 KiB-aligned destination rows (n % 512 == 0).  Fresh-process
    # public-entry A/B (tile -> rows, ns/elem): 16384x16384 5.42 -> 4.14
    # (1.31x), 16384x32768 5.43 -> 4.16 (1.30), 16384x49152 5.34 -> 4.32
    # (1.24), 16384x65536 6.65 -> 4.40 (1.51, already open via n % 512 and
    # 4m).  On n % 512 != 0 the 512x64 padded tile stays fast and rows loses
    # (16384x20000 4.02 -> 4.18, 16384x40000 3.91 -> 4.27, 16384x50000
    # 3.87 -> 4.27); below the cliff both stay tile (16384x16000 2.77 ->
    # 2.77).
    if (m == 16384 and g == 256 and n % 512 == 0
            and (m * n >= _T2D_ROWS32_CLIFF_ELEMS
                 or _t2d_pad_elems(m, n) >= _T2D_ROWS32_PAD_CLIFF)):
        return True
    # wave272: an exact 1 MiB source row stride (m = k * 2^18, g = 256)
    # puts every lane of a load on one L1 set; rows with BN = 8 reads
    # 2.9-3.0 ns/elem while the 32-lane launch reads 6.75-7.05 and the
    # tile 9.86+ (262144x1024 9.86 -> 2.91, 524288x1024 -> 2.90).  n >= 768.
    if (_T2D_ROWS32_HIGH_M_MAX < m <= _T2D_ROWS32_G16_HIGH_M_MAX
            and g == 256 and m % (1 << 18) == 0 and n >= 768):
        return True
    # wave269: past 4m the wide-destination band above the 20480 cap also
    # pays on rows for g = 8/32/64 (fresh-process public-entry A/B, tile
    # -> rows, ns/elem): 20992x83968 3.82 -> 3.24 (1.18x), 20992x85000
    # 4.08 -> 3.34 (1.22), 21504x86016 3.78 -> 3.46 (1.09), 20608x82432
    # 2.54 -> 2.31 (1.10), 20864x83456 2.49 -> 2.31 (1.08).  g = 128
    # (22528x90112) needs 24.4 GB for three live planes and stays tile.
    if (_T2D_ROWS32_HIGH_M_MAX < m <= _T2D_ROWS32_CLIFF_M_MAX
            and n >= 4 * m and g in (8, 32, 64)):
        return True
    if (_T2D_ROWS32_HIGH_M_MAX < m <= _T2D_ROWS32_CLIFF_M_MAX
            and n < 4 * m
            and (m * n >= _T2D_ROWS32_CLIFF_ELEMS
                 or _t2d_pad_elems(m, n) >= _T2D_ROWS32_PAD_CLIFF)
            and (g in (16, 32, 64, 128)
                 or (g == 256 and m in (24576, 28672)))):
        return True
    if n < 4 * m:
        return False
    if m <= _T2D_ROWS_M_MAX:
        return g < 32 or m <= 512
    if 8192 <= m <= _T2D_ROWS32_HIGH_M_MAX:
        if g == 16:
            return True
        if g in (32, 64, 128):
            return True
        if g == 256:
            return m <= 12288 or n % 512 == 0 or m >= 20480
    if g == 16 and m <= _T2D_ROWS32_HIGH_M_MAX:
        if n % 512:
            return m > 2816 or n <= 14336
        return 4352 <= m <= 6400
    return False


def _t2d_rows32cast_ok(m, n):
    """wave246: f32 -> f16/bf16 narrowing casts on the rows route.

    wave248: above m = 2048 the g <= 4 class runs to 8192 (BM = m/4,
    BN = 128; 1.09-1.13x at n = 4m and 1.16-1.20x at n = 16384 for bf16 and
    f16), and the g = 16/32/64 classes join (g = 16 takes BN = 32 up to
    6400 and BM = m/8, BN = 256 for 6912..7424 (wave255), 1.04-1.17x;
    g = 32/64 take BN = 128, 1.04-1.12x).  g = 8 loses
    (2176 0.79, 2432 0.79, 2944 0.81), 2048 (g = 128) stays on the cast tile
    (0.82) and 4096/6144 (g = 128/256) stay off; measured to 8096.
    """
    if m < 96 or m % 32 or n < 4 * m or m * n < (1 << 18):
        return False
    if m > _T2D_ROWS32CAST_M_MAX:
        return False
    g = _t2d_rows_g(m, 4)
    if m <= 1024:
        if g <= 4:
            return True
        return (m & (m - 1)) == 0
    if m <= 2048:
        return g <= 4 or g in (16, 32)
    if g <= 4:
        return True
    if g == 16:
        return m <= 7424
    return g in (32, 64)


# wave244: the rows kernel also pays on 16-bit small-m planes.  The 16-bit
# gate is separate from the f32 one: m must be a multiple of 32 (source rows
# then start on 64 B lines, m*2 B), and for m < 384 its L1 set stride
# g = gcd(m/32, 256) must be <= 2 (m a multiple of 128 keeps the 16-bit tile,
# which wins there).  Direct rows vs public entry, min of 9-15 (ms): 96x4096
# 0.60 -> 0.45 (1.32), 160 1.01 -> 0.56 (1.81), 192x4096 1.08 -> 0.67 (1.61),
# 224 1.13 -> 0.60 (1.89), 288 1.57 -> 1.32 (1.19), 320 1.68 -> 1.42 (1.19),
# 352 1.72 -> 1.28 (1.34); public-entry A/B (gate off vs on, min of 15) 96
# 1.03-1.13, 160 1.28-1.33, 192 1.21-1.36 (n >= 512), 224 1.39, 288 1.29, 320
# 1.11-1.15, 352 1.28.  m not a multiple of 32 is mixed (100 0.30, 350 0.88);
# m = 64 loses past n = 4096.  BM = 64, BN = 256 at m >= 160, 32x256 below
# (m = 96); slabs <= 4 keeps the f32 limit.  Same-width 16-bit only in wave244;
# wave245 below extends the same kernel to the large-m classes and to casts.
#
# wave245: above m = 384 the 16-bit rows launch wants four equal row blocks
# (BM = m/4) and BN = 128, the same geometry the f32 g >= 16 launches use: it
# cuts the number of far-apart source rows a program touches in half and keeps
# prefetch/TLB pressure down (64x256 lost there, 96x128 wins at m = 384:
# 3.61 -> 2.85).  Public entry, interleaved A/B, min of 15 (ms, tile -> rows):
# 384x8192 3.61 -> 2.85 (1.27), 640 5.73 -> 4.29 (1.34), 896 8.25 -> 6.00
# (1.38), 1152 15.28 -> 12.47 (1.23), 1408 19.36 -> 15.68 (1.23), 1664 23.18
# -> 18.56 (1.25), 1920 24.74 -> 21.54 (1.15), 2176 28.63 -> 24.71 (1.16),
# 2432 31.49 -> 27.36 (1.15); the non-128 class 416..1760 is 1.08-1.51 across
# n = 1024..8192 (416x8192 2.68 -> 2.21, 544 4.30 -> 3.01, 800 6.47 -> 4.63),
# slabbed 2x832x8192 1.15, 4x544x8192 1.41, src side 1.17-1.57, bf16 1.19-1.59
# and f16->bf16 casts 1.19-1.44; large m continues (4128x4096 26.32 -> 22.29,
# 5152 32.37 -> 27.50, 6176 39.18 -> 32.86).  g >= 8 keeps the tile, which is
# much faster there (512x8192 4.57 vs 12.78 rows, 768 6.78 vs 12.64, 1024
# 13.77 vs 31.01, 1280 16.91 vs 26.52, 1536 20.62 vs 34.19, 1792 25.33 vs
# 34.04, 2048 padded 28.53 vs 48.82, 3072 42.89 vs 67.59, 3328 44.39 vs
# 62.02, 4096 56.76 vs 128.17), and m = 128 keeps the tile (1.43 vs 1.63);
# non-32 m stays off.  The gate caps m at 8192 (measured to 6176).
#
# Casts to f32 join the same gate (desz == 4): the cast tile is 256x32 below
# m = 1024 and 512x64 above, and rows with (m/4, 128) beats it everywhere the
# gate opens (f16->f32, min of 9, ms cast tile -> rows): 128x4096 1.67 -> 0.86
# (1.94), 192 2.38 -> 0.62 (3.8), 224 2.71 -> 0.72 (3.8), 384 2.72 -> 1.52
# (1.79), 416 2.60 -> 1.15 (2.3), 544 3.58 -> 1.47 (2.4), 640x8192 8.94 -> 4.86
# (1.84), 896 12.33 -> 6.86 (1.80), 1152 15.87 -> 13.18 (1.20), 1408 20.06 ->
# 16.45 (1.22), 1920 28.51 -> 22.66 (1.26), 1056..2016 1.19-1.31, 2336x4096
# 16.58 -> 13.61, 5152 36.11 -> 29.10; bf16 follows.  m = 96 keeps 32x256 and
# m < 128 on the cast side also uses 32x256; the one cast exception at g > 4
# is m = 1024 (g = 32), where 64x256 wins 15.73 -> 9.86 (1.60) at n = 4096
# (2048 x 2048 / 4096 / 8192: 7.74 -> 4.97, 15.36 -> 9.69, 30.53 -> 19.22).
# Cast g >= 8 (512, 768, 1280, 1536, 1792, 2048, 3072, 4096) keeps the tile:
# 768x4096 4.72 vs 7.85 rows, 1280 8.89 vs 14.03, 1792 12.82 vs 17.68, 4096
# 57.35 vs 62.77.  The 64x256 cfg that wave244 shipped for the small-m band
# stays for same-width m < 384 only.
#
# wave247: the f16/bf16 -> f32 cast classes with g > 4 are not all tile-bound.
# Direct rows kernel vs the public entry (tile), min of 3x3, bit exact (ms,
# tile -> rows, cfg): 768x4096 (g = 8) 3.95 -> 2.97 (1.33, m/8 x 512),
# 768x8192 10.18 -> 6.14 (1.66), 768x16384 23.56 -> 12.19 (1.93), 768x1024
# 1.03 -> 0.94 (1.10); g = 16: 1536x4096 17.82 -> 16.02 (1.11, m/8 x 512),
# 1536x16384 78.39 -> 66.29 (1.18), 2560x4096 29.49 -> 26.84 (1.10,
# m/8 x 256), 2560x16384 130.85 -> 108.49 (1.21), 3584x4096 41.08 -> 37.08
# (1.11), 3584x16384 184.41 -> 152.52 (1.21), 4608x4096 52.99 -> 47.37
# (1.12), 5632x8192 135.80 -> 116.04 (1.17), 6656x8192 157.12 -> 138.10
# (1.14), 7680x4096 88.08 -> 78.83 (1.12); g = 32/64: 2048x4096 29.23 ->
# 25.61 (1.14, m/4 x 128), 2048x16384 115.29 -> 105.75 (1.09), 3072x4096
# 39.42 -> 34.70 (1.14), 5120x4096 65.18 -> 57.56 (1.13), 6144x4096 84.93 ->
# 73.09 (1.16), 7168x4096 91.39 -> 79.72 (1.15).  g = 8 above 1024 (1280,
# 1792, 2304, 2816, 3328, 3840) still loses (0.73-0.82 tile -> rows), as do
# 4096 (g = 128, 57.5 vs 68.9) and 8192 (g = 256), so the gate takes only
# g = 16/32/64 and only above 1024.  m = 768 is the one g = 8 class below
# 1024 that wins (the cast tile there is 256x32); 512 (g = 16) keeps the tile
# (3.13 vs 3.41).  Small n loses (768x512 0.60 vs 0.89, 1536x256 0.78 vs 7.75,
# 2048x512 3.54 vs 4.77), so the new classes carry a floor: n >= 1024 for
# 768 and g = 32/64, n >= 2048 for g = 16 (all positive from there: 768x1024
# 1.10, 2560x1024 1.11, 3072x1024 1.14, 5120x1024 1.16, 6144x1024 1.19,
# 7168x1024 1.17, 7680x1024 1.05).  bf16 follows (768x4096 4.18 -> 3.40,
# 2048x4096 28.77 -> 25.38, 3072x4096 39.33 -> 34.64).  The m = 1024 cast
# class moves from 64x256 to 32x256 for n >= 512: 1024x4096 9.66 -> 8.73
# (1.11), 1024x8192 19.35 -> 17.78 (1.09), 1024x2048 4.94 -> 4.41 (1.12),
# 1024x512 1.46 -> 1.37 (1.07), while n = 128/256 keep 64x256 (0.99 vs 1.09).
#
# wave248: (1) the narrowing cast gate above m = 2048.  f32 -> bf16/f16,
# direct rows kernel vs the cast tile (gate off), min of 3x3, bit exact,
# valid n >= 4m shapes (tile -> rows, ms): 2080x8320 38.28 -> 34.67 (1.10),
# 2336x9344 47.91 -> 42.51 (1.13), 3008x12032 79.14 -> 72.87 (1.09),
# 4032x16128 149.51 -> 133.21 (1.12), 4128x16512 152.67 -> 133.20 (1.15),
# 6112x24448 333.58 -> 294.63 (1.13), 8096x32384 598.03 -> 531.41 (1.13);
# n = 16384: 2080 80.33 -> 67.09 (1.20), 3008 115.63 -> 98.58 (1.17),
# 4032 154.73 -> 133.39 (1.16); f16 follows.  g = 16 takes BN = 32 (m/4)
# through m = 6400: 2304x9216 70.11 -> 62.11 (1.13), 3840 196.57 -> 171.66
# (1.15), 4864 317.16 -> 280.62 (1.13), 5376 387.64 -> 353.65 (1.10),
# 5888 463.59 -> 438.75 (1.06), 6400 550.71 -> 527.40 (1.04), then 6912
# only 1.02 and 7424/7936 0.99/0.97, so the class caps at 6400.  g = 32/64
# take BN = 128: 2560x10240 1.08, 3584x14336 1.11, 5632x22528 1.12, 7680
# 1.10, 3072 1.04, 5120 1.06, 7168 1.05.  g = 8 loses (2176x8704 0.79, 2432
# 0.79, 2944 0.81), 2048 (g = 128) 0.82, 4096/6144 (g = 128/256) stay out;
# cap 8192.
# (2) f16/bf16 -> f32 cast g = 16 classes at n = 1024..1792: the wave247
# n = 2048 floor was too high for m >= 4608.  n<2048 cfg: m/8 x 512 at 4608,
# m/8 x 256 above (min of 8-10x3, tile -> rows): 4608x1024 1.03-1.05,
# 4608x1536 1.04-1.07, 5632x1024 1.02-1.07, 6656x1024 1.05-1.09, 7680x1024
# 1.04-1.07, 7680x1536 1.06-1.08.  m = 2560/3584 n=1024..1536 is mixed
# (0.96-1.09 across runs) and m = 1536 unstable (1536x1024 repeated 60x: old
# min 4.38 med 5.25, rows min 4.46 med 5.95), so those keep n >= 2048; n =
# 512/768 keeps the tile (1536x512 0.66, 2560x512 0.71, 2560x768 0.93,
# 1536x768 0.71).  n >= 2048 keeps the wave247 cfg (m/8 x 512 only at 1536).
#
# wave249: the same-width 16-bit gate only took g <= 4; the g = 8 and g = 16
# classes the alias / padded tile serves are not all tile-bound.  Direct rows
# kernel vs the public entry, min of 3x3, bit exact (ms, tile -> rows, cfg):
# g = 8 at m = 1280/1792 and every g = 8 class above 2048 takes m/4 x 64 at
# any n >= 128: 1280x4096 8.46 -> 7.89 (1.07), 1280x8192 16.86 -> 15.65
# (1.08), 1280x16384 34.88 -> 31.87 (1.09), 1792x4096 12.45 -> 11.29 (1.10),
# 1792x16384 52.47 -> 45.45 (1.15), 2304x4096 15.03 -> 13.86 (1.08),
# 2304x16384 67.43 -> 55.67 (1.21), 4864x8192 64.29 -> 58.03 (1.11),
# 6400x16384 186.33 -> 154.14 (1.21), 7936x4096 51.15 -> 46.75 (1.09);
# small n keeps winning (2304x256 1.24 -> 0.78, 4864x128 1.31 -> 0.82,
# 2304x192 1.08 -> 0.77) and so do slabbed cells (2x1280x8192 1.06,
# 2x1792x4096 1.08, 2x2304x4096 1.02, 4x2304x4096 1.02).  m = 768 is the
# exception: the direct kernel only wins at 768x128 (0.33 -> 0.30) while the
# public entry loses 7-11% at 768x1024 / 768x2048 (0.89 / 0.88) and loses
# slabbed (2x768x1024 0.80), so m = 768 stays on the tile; m/4 x 128 was
# 21.6 ms at 2304x4096 where x 64 is 13.9.
# g = 16 (2560, 3584, 4608, 5632, 6656, 7680 above 2048, and 1536): the
# padded tile wins at large n, but rows at m/4 x 32 wins the small-n band
# where the pad copy dominates: 2560x192 1.70 -> 0.92 (1.84), 2560x512 2.67
# -> 2.34 (1.14), 2560x1024 4.83 -> 4.56 (1.06), 4608x256 3.35 -> 2.06
# (1.63), 4608x1024 8.99 -> 7.81 (1.15), 6656x1536 18.19 -> 16.73 (1.09),
# 7680x192 4.40 -> 2.51 (1.75); above 2048 the public entry turns negative at
# n >= 3072 (2560x3072 0.96, 2560x4096 0.95, 6656x4096 0.97) and 2560x2048 is
# borderline (0.95 in the 8x5 repeat), so the cap is n < 2048 for every class.
# m = 1536 wins only below the pad floor (1536x128 1.11, 1536x512 1.15,
# 1536x1536 1.09, 1536x2048 0.93), n < 2048 and slabs == 1 (2x1536x1024
# 0.93); m = 512 (g = 16) wins only at n <= 256 and is left out.  Slabbed
# g = 16 m > 2048 wins (2x5632x1024 1.15, 2x7680x1024 1.12, 4x4608x768 1.21).
# wave250: the n < 2048 cap was too tight for the larger g = 16 shapes.  At
# m >= 4608 the padded tile also loses from n = 2048 through n = 4095; public
# entry interleaved A/B, min of 3x3, bit exact (ms, tile -> rows): 4608x2048
# 16.98 -> 16.05 (1.06), 4608x2176 19.67 -> 16.86 (1.17), 4608x2560 21.37 ->
# 20.12 (1.06), 4608x3584 29.41 -> 28.91 (1.02), 4608x4032 36.18 -> 32.91
# (1.10), 5632x2176 23.09 -> 20.42 (1.13), 6656x2176 26.73 -> 23.88 (1.12),
# 7680x2176 30.49 -> 27.33 (1.12), 7680x3584 46.84 -> 46.28 (1.01); bf16
# 1.05-1.15, src side 1.05-1.15, slabbed 1.05-1.17 (2x4608x2048 1.09,
# 2x4608x2176 1.17, 4x4608x2176 1.17, 2x7680x3584 1.05).  The n = 4096 line
# is flat (1.00) and above it the tile wins again (4608x6144 0.97, 6656x8192
# 0.96), so the band ends at 4096.  m = 2560/3584 do not follow: only
# 2560x2176 / 3584x2176 read 1.08 while 2048 and 2560..3072 are 0.98-1.01, so
# they stay capped at n < 2048.  g = 8 / g <= 4 and cast routing unchanged.
# wave251: the padded tile's destination-store side slows down whenever the
# destination row stride (n elements, 2n bytes, n/32 cache lines) is 64 B
# aligned but not 512 B aligned -- n % 32 == 0 and n % 256 != 0, i.e.
# gcd(n/32, 256) <= 4.  On the m = 2560/3584 g = 16 classes that class loses
# 2-12% from n = 2080 to n = 3200: direct rows kernel (m/4 x 32) vs the public
# entry, min of 4x4, bit exact (ms, tile -> rows): 2560x2080 10.34 -> 9.86
# (1.05), 2560x2112 10.84 -> 9.92 (1.09), 2560x2176 10.83 -> 10.15 (1.07),
# 2560x2368 11.93 -> 11.01 (1.08), 2560x2400 11.92 -> 11.21 (1.06), 2560x2880
# 14.18 -> 13.46 (1.05), 2560x3168 15.40 -> 14.99 (1.03), 2560x3200 15.43 ->
# 14.87 (1.04), 3584x2080 14.16 -> 13.24 (1.07), 3584x2112 14.74 -> 13.26
# (1.11), 3584x2176 14.72 -> 13.71 (1.07), 3584x2368 16.20 -> 14.90 (1.09),
# 3584x2432 16.27 -> 15.22 (1.07), 3584x2880 19.39 -> 18.24 (1.06), 3584x3168
# 21.17 -> 20.35 (1.04), 3584x3200 20.90 -> 20.35 (1.03).  The neighbours stay
# out: n = 2048/2304/2560/2816/3072 (256-multiples, gcd >= 8) read 0.98-1.03
# and n > 3200 falls back to 1.00-1.02 (3232 1.01, 3264 1.02, 3456 1.01-1.03,
# 4128..4224 1.00-1.05, 5152..8320 1.00-1.01), so the band is 2048 <= n <= 3200
# on that residue class.  The same residue class also keeps rows ahead on the
# m >= 4608 g = 16 classes above n = 4096 (4608x4128 1.06, 4608x4224 1.08,
# 4608x5152 1.07, 4608x6272 1.05, 4608x8320 1.07, 4608x8512 1.08, 6656x4128
# 1.06, 6656x6272 1.04, 6656x8320 1.06, 6656x8512 1.07), so that branch has no
# n cap; the 1024-multiples 8192/10240 stay flat (1.01, tile 128x256).
# m = 1536 / 512 (also g = 16) are not touched: the m > 2048 guard keeps them
# out.  Shipped public-entry A/B (old vs new gate, min of 3x3, bit exact, ms):
# 2560x2112 10.97 -> 10.24 (1.07), 2560x2176 10.95 -> 10.55 (1.04), 2560x2400
# 11.94 -> 11.71 (1.02), 3584x2112 14.94 -> 13.75 (1.09), 3584x2176 14.88 ->
# 14.13 (1.05), 3584x2688 18.06 -> 17.41 (1.04), 3584x2880 19.72 -> 18.65
# (1.06), 3584x3200 21.34 -> 20.85 (1.02), 4608x4128 37.50 -> 34.47 (1.09),
# 4608x8320 74.09 -> 69.36 (1.07), 6656x4128 52.31 -> 48.41 (1.08), 6656x8320
# 104.07 -> 97.50 (1.07); bf16 1.02-1.08, src side 1.03-1.08, slabbed 1.02-1.08.
# g = 8 / g <= 4, casts and the other routes unchanged.
# wave252: m = 768 is the one g = 8 class below 1024 that the wave249 gate
# left on the tile.  Its small-n band (96 <= n <= 384, single slab) loses
# 6-20% to the rows launch (BM = m/4, BN = 64): public entry A/B, min of 3x3,
# bit exact (ms, tile -> rows): 768x96 0.340 -> 0.296 (1.15), 768x128 0.335
# -> 0.300 (1.12), 768x160 0.384 -> 0.329 (1.17), 768x192 0.390 -> 0.367
# (1.06), 768x288 0.527 -> 0.428 (1.23), 768x320 0.524 -> 0.476 (1.10),
# 768x384 0.580 -> 0.482 (1.20); odd n follows (100 1.12, 127 1.13, 257 1.14,
# 383 1.09); bf16 1.03-1.20, src side 1.06-1.16.  n = 64/80/95 and n >= 385
# read 0.99-1.02, so the band starts at 96 and ends at 384.  Slabbed m = 768
# stays on the tile (2x768x1024 0.80 in wave249 and the band swings between
# 0.77 and 1.20), hence slabs == 1.  cfg is unchanged (m/4 x 64); g = 8
# m >= 1024, g = 16, casts and the other routes unchanged.
# wave253: the f16/bf16 -> f32 cast g = 16 classes lose 5-38% to the cast tile
# below their old n floor (1024 for m >= 4608, 2048 for m = 2560/3584).  The
# old floor came from wave248's m/8 launch, which gives only 16 programs at
# n = 1024 for m = 2560/3584 (and its public entry swung 0.96-1.09).  BM =
# m/16 doubles the row blocks and stabilises it: public entry interleaved A/B,
# min of 3x3, bit exact (ms, tile -> rows): 2560x576 5.85 -> 5.07 (1.15),
# 2560x640 5.85 -> 5.32 (1.10), 2560x896 7.49 -> 6.43 (1.17), 2560x1088
# 9.19 -> 7.65 (1.20), 2560x1152 9.24 -> 7.95 (1.16), 2560x1408 10.86 -> 9.46
# (1.15), 2560x1664 12.92 -> 11.21 (1.15), 3584x576 7.85 -> 5.93 (1.32),
# 3584x640 7.87 -> 6.48 (1.21), 3584x896 10.03 -> 8.60 (1.17), 3584x1088
# 12.71 -> 10.49 (1.21), 3584x1408 15.30 -> 13.17 (1.16), 3584x1664 17.73 ->
# 15.75 (1.13); m >= 4608: 4608x576 9.90 -> 7.16 (1.38), 4608x896 13.00 ->
# 10.85 (1.20), 5632x576 11.92 -> 9.02 (1.32), 5632x896 15.87 -> 13.39 (1.19),
# 6656x576 13.95 -> 10.33 (1.35), 6656x896 18.55 -> 15.61 (1.19), 7680x576
# 15.94 -> 11.90 (1.34), 7680x896 21.40 -> 17.98 (1.19).  Odd n follows
# (2560x600 1.09, 2560x641 1.25, 2560x1023 1.08, 2560x2047 1.04, 3584x600
# 1.27, 3584x2047 0.99-1.06 across runs); boundary n = 512/560 stays on the
# cast tile (512 1.00/1.01, 560 0.99/1.00) and 3584x512 is 0.27 at BN = 512 if
# forced (16 programs), so the band starts at 576.  bf16 follows (2560x1152
# 1.15, 2560x1408 1.16, 3584x640 1.22, 4608x768 1.08, 6656x896 1.18), src side
# 1.03-1.19, slabbed 1.02-1.08 (2x2560x1024 1.03, 4x2560x1024 1.03, 2x3584x1408
# 1.02, 2x4608x768 1.04); repeated at three allocation offsets the same cells
# read 1.02-1.17.  m = 1536 stays on the tile below 2048 (mixed 0.85-1.05);
# n >= 2048 cfg (m/8 x 256) and all other routes are unchanged.
# wave254: the same g = 16 cast classes still beat the cast tile at n = 560..575
# (BM = m/16).  Public entry interleaved A/B, min of 8x2, bit exact (ms, tile
# -> rows): m = 2560 (BN = 512) 560 4.88 -> 3.93 (1.24), 575 5.53 -> 4.08
# (1.35); m = 3584 (BN = 256) 560 6.73 -> 5.26 (1.28), 575 7.78 -> 5.72
# (1.36); m = 4608 (BN = 256) 560 8.62 -> 6.68 (1.29), 575 9.76 -> 7.15
# (1.37); m = 5632 560 10.43 -> 8.08 (1.29), 575 11.73 -> 8.67 (1.35);
# m = 6656 560 12.23 -> 9.32 (1.31), 575 13.86 -> 10.04 (1.38); m = 7680
# 560 14.08 -> 10.77 (1.31), 575 15.87 -> 11.57 (1.37).  bf16 2560x560 1.21,
# 3584x560 1.27, 4608x560 1.29; src side 1.22 / 1.28 / 1.29.
# In this narrow band BN = 256 beats 512 for m >= 3584 (3584x528 4.99 vs 5.15,
# 5632x528 7.68 vs 8.53, 6656x528 8.89 vs 9.41, 7680x528 10.21 vs 10.70) while
# m = 2560 wants 512 (560 3.93 vs 4.08); m = 4608 reads the same either way
# (6.30 vs 6.35).  The floor is 560, not lower: in the 528..556 cells the rows
# launch is address-sensitive at the public entry (2560x528 reads 0.87 in a
# fresh allocation, 1.04/1.05 after an allocator shift; 544 swings 0.89-1.17
# across runs), while 560..575 never goes below 1.03 in any run (three fresh
# trials each 1.25-1.26 at 2560x560; 1.03-1.28 across all processes).  n = 512
# with BN = 512 collapses (0.24-0.27, 16 programs); 512..559 stay on the tile.
# m = 1536 scan (10 cfgs x 13 n): 128..640 lose 0.09-0.42, 896 / 1024 read
# 0.90-1.06, 1152..2047 swing 0.90-1.19 across runs and configs with no stable
# winner, so m = 1536 keeps n >= 2048.  n >= 576 cfg and all other routes are
# unchanged.
# wave255: the narrowing cast g = 16 band 5376..6400 is thin (1.03-1.10 at
# n = 4m) but stays positive and keeps m/4 x 32; the class above it was
# rejected in wave248 only because m/4 x 32 loses there.  Cfg sweep at n = 4m
# and n = 32768..37120 (min of 2x3, bit exact, tile = gate off): 6400x25600
# m4x32 1.03-1.05, 6400x38400 0.96 -> m4x128 1.03; 6912x27648 m4x32
# 1.01-1.03 -> m8x256 1.08, 6912x32768 1.01 -> 1.13, 6912x36864 0.95 -> 1.08;
# 7424x29696 0.98-1.00 -> 1.09, 7424x32768 1.01 -> 1.14, 7424x37120 0.95 ->
# 1.09; 7936x31744 m4x128 1.03-1.06 but m8x256 0.94, 8448 0.91-0.92, so the
# cap sits at 7424.  Public entry A/B (old gate vs new, min of 3x3, bit
# exact): 5376 1.01, 5888/6400 1.00 (unchanged), 6912 1.08-1.13, 7424
# 1.09-1.14; boundary 6912x27647 (n < 4m), 7936x31744, 8448x33792 stay tile
# (1.00); f16 follows.  Rule: g == 16 gate m <= 7424; cfg above 6400 is
# (m/8, 256).
def _t2d_rows16_ok(m, n, esz=2, desz=2, slabs=1):
    """16-bit rows gate: m % 32 == 0 in [96, 8192], g <= 4 (<= 2 below 384)
    plus wave249's g = 8 and g = 16 same-width classes; wave267 adds
    the 2^29 pad-cliff band (g = 16, 1536..3584, single slab) and
    wave268 adds g = 32 at m = 3072 on the same cliff; wave285 adds the
    cast g = 64 class above the cap, wave290 raises it through m = 2^20,
    wave291 opens its narrow n (>= 16) and slabbed arms and wave292 the
    below-cap g = 64 band (33 <= n <= 240 or n >= 544), wave286 the cast
    g = 16 class, wave287 the cast g = 32 class, wave293 raises its cap
    through m = 2^25, wave294 raises the cast g = 64 cap through m = 2^25
    (narrow cfg BN 16 on n < 32 or n % 8 == 0), wave295 raises it again
    through m = 2^26 and wave296 through m = 2^27 (64-bit kernel offsets
    above 2^31 - 1 elements), wave288 the cast g = 128 class."""
    if m < 96 or m % 32:
        return False
    g = _t2d_rows_g(m, esz)
    if m > _T2D_ROWS16_M_MAX:
        # wave278: the same-width g = 8 class also runs above the old cap
        # (see _T2D_ROWS16_G8_HIGH_M_MAX)
        if (desz == 2 and g == 8 and m <= _T2D_ROWS16_G8_HIGH_M_MAX
                and n >= 128):
            return True
        # wave285: cast g = 64 continues above the cap (see
        # _T2D_ROWS16_CAST_G64_M_MAX); wave291 opens n >= 16 and slabs
        # 1..4, wave294 raises the cap through m = 2^25, wave295
        # raises it again through m = 2^26 and wave296 through m = 2^27
        if (desz == 4 and g == 64 and slabs <= 4
                and m <= _T2D_ROWS16_CAST_G64_M_MAX and n >= 16):
            return True
        # wave287: cast g = 32 continues above the cap (see
        # _T2D_ROWS16_CAST_G32_M_MAX)
        if (desz == 4 and g == 32 and slabs == 1
                and m <= _T2D_ROWS16_CAST_G32_M_MAX and n >= 32):
            return True
        # wave288: cast g = 128 continues above the cap (see
        # _T2D_ROWS16_CAST_G128_M_MAX)
        if (desz == 4 and g == 128 and slabs == 1
                and m <= _T2D_ROWS16_CAST_G128_M_MAX and n >= 16):
            return True
        # wave286: cast g = 16 continues above the cap (see
        # _T2D_ROWS16_CAST_G16_M_MAX)
        return (desz == 4 and g == 16 and slabs == 1
                and m <= _T2D_ROWS16_CAST_G16_M_MAX and n >= 560)
    if desz == 2:
        if g <= (2 if m < 384 else 4):
            return True
        if g == 8 and m >= 1024 and n >= 128:
            return True
        if g == 8 and m == 768 and slabs == 1 and 96 <= n <= 384:
            return True
        if g == 16 and 128 <= n < 2048:
            if m == 1536:
                return slabs == 1
            return m > 2048
        if g == 16 and m >= 4608 and 2048 <= n < 4096:
            return True
        if (g == 16 and m > 2048 and 2048 <= n and n % 32 == 0
                and n % 256 != 0 and (m >= 4608 or n <= 3200)):
            return True
        # wave267: the same-width 16-bit tile crosses the pad-buffer
        # cliff at 2^29 elements (1 GiB f16 scratch, the same
        # 1 GiB - 128 KiB byte line as f32; see _T2D_PAD16_CLIFF).
        # Fresh-process public-entry A/B (tile -> rows, bit exact,
        # ns/elem): 1536x342400 3.27 -> 2.12 (1.54x), 2560x207168
        # 3.24 -> 2.09 (1.55), 2560x207056 3.21 -> 2.15 (1.49),
        # 3584x148480 2.98 -> 2.29 (1.30).  Pad-under neighbours stay
        # fast on the tile (1536x342336 1.66, 3584x148368 1.79) and
        # rows loses on them; m >= 4608 tiles read 2.4-2.6 ns/elem and
        # rows only ties there (4608 1.04, 7680 1.01), g = 32 loses
        # (1024 0.95, 5120 0.92, 7168 0.92) apart from 3072 1.15, so
        # the band is g = 16, 1536 <= m <= 3584, single slab.
        if (slabs == 1 and g == 16 and 1536 <= m <= 3584
                and (m * n >= _T2D_PAD16_CLIFF_ELEMS
                     or _t2d_pad_elems(m, n, 2, 2) >= _T2D_PAD16_CLIFF)):
            return True
        # wave268: g = 32 at m = 3072 crosses the same 2^29 cliff; rows
        # reads 2.8 ns/elem against the tile's 3.0-3.5 (3072x172992 1.16x,
        # 3072x174080 1.09x, 3072x174784 1.22x, 3072x200000 1.15x), while
        # below the cliff the tile is 1.6-1.7 and rows loses (0.59-0.60).
        # Other g = 32 m values lose above it too (1024 0.95, 5120 0.92,
        # 7168 0.92), so only m = 3072 joins.
        if (slabs == 1 and g == 32 and m == 3072
                and (m * n >= _T2D_PAD16_CLIFF_ELEMS
                     or _t2d_pad_elems(m, n, 2, 2) >= _T2D_PAD16_CLIFF)):
            return True
        return False
    if desz != 4:
        return False
    if m == 1024:
        return True
    if g <= 4:
        return True
    if m == 768:
        return n >= 1024
    if g == 64:
        # wave292: below the cap the cast g = 64 class stays on the tile
        # in the middle (the tile 256 x 32 grid is as fast there) and
        # opens only the narrow band and n >= 544 (see the wave292 note
        # on _T2D_ROWS16_CAST_G64_M_MAX)
        return (33 <= n <= 240) or n >= 544
    if g == 32:
        return m > 1024 and n >= 1024
    if g == 16:
        if m <= 1024:
            return False
        if m == 1536:
            return n >= 2048
        return n >= 560
    return False


# wave239: the g >= 16 launches also want four equal row blocks once m >= 768.
# Measured at the public entry, interleaved A/B, min of 15 (ms, shipped -> this
# rule): 768x3072 8.93 -> 8.27 (1.08), 768x8192 23.16 -> 21.51, 1024x8192
# 32.04 -> 31.25 (1.02, BN = 128), 1280x5120 24.09 -> 21.29 (1.13), 1280x8192
# 38.19 -> 33.84, 1536x6144 34.64 -> 31.68 (1.09), 1536x8192 46.65 -> 42.12
# (1.11), 1792x7168 46.90 -> 40.77 (1.15), 1792x8192 53.17 -> 46.57, 2048x8192
# 67.23 -> 61.60 (1.09); slabbed follows: 2x1280x5120 1.13, 2x1536x6144 1.11,
# 2x1792x7168 1.14, 2x2048x8192 1.10.  BN = 128 at g = 32/64 and 64 at
# g = 16/128; BM = m/2 loses (0.58-0.61) and so does m/4 at m = 256/512 (256x8192
# 4.02 -> 8.28, 512x8192 11.11 -> 16.12), so the branch starts at m = 768.
# wave240: g = 16 wants BN = 32, not 64 (that g reads 2 lines per L1 set
# instead of 4).  Public entry, interleaved A/B, min of 15 (ms, BN 64 -> 32):
# 768x3072 8.14 -> 6.53 (1.25), 768x4096 10.77 -> 8.65 (1.25), 768x8192 21.63
# -> 17.77 (1.22), 1280x5120 21.16 -> 16.27 (1.30), 1280x8192 33.69 -> 26.47
# (1.27), 1792x7168 40.68 -> 30.77 (1.32), 1792x8192 46.51 -> 35.51 (1.31);
# slabbed follows: 2x768x3072 1.23, 2x1280x5120 1.31, 2x1792x7168 1.32.
# BN = 16 loses to 32 at every one of these shapes (768x8192 21.79 vs 18.21,
# 1280 33.79 vs 28.20, 1792 39.20 vs 37.63).  g = 32/64 keep 128 (1536x8192
# 41.60 vs 44.04 at 32; 1024x8192 30.32 vs 34.90) and g = 128 keeps 64
# (2048x8192 61.43 vs 66.13).  BM = m/4 wins at every g = 16 shape measured
# and m/8 / m/2 lose (m=1280 32.63/41.07 vs 28.20; 768 22.31/29.94 vs 18.21).
# wave280: after wave278 the 16-bit g = 8 high band keeps BN 64 for n >= 1024,
# but whether BN 16 or BN 64 wins depends on n % 512.  At n % 512 != 0 the
# BN 64 walk reads 1.36-1.57 ns/elem and BN 16 reads 1.05-1.16 (interleaved
# kernel repeats, one process per shape); at n % 512 == 0 BN 16 loses (1536
# 0.91, 2048 0.86, 3072 0.75) and BN 64 stays.  Fresh-process public-entry
# A/B, BN 64 -> BN 16 (ms, bit exact): 65792x1088 1.43 -> 1.10 (1.30x),
# 65792x1280 1.19, 65792x2112 1.27, 65792x4160 1.15, 65792x8000 1.10,
# 131328x1088 1.37, 131328x1280 1.27, 131328x1025 1.35 (masked lanes),
# 33024x1088 1.28, 8448x2112 1.09; aligned n = 1536/2048/4096/16448 stay
# BN 64 (1.00).  n = 1024 is aligned but from m = 65536 up BN 16 is ahead
# (65792x1024 1.11, 131328x1024 1.16, 262912x1024 1.05; below it 41216 and
# 33024 tie, 8448 loses 0.97), so n = 1024 joins at m >= 65536.  Past
# n = 8192 the n % 512 arm fades (8320 1.09, 10304 1.06, 12352 1.04, 14400
# 0.97, 16448 0.91) and stops at 8192.
# wave281: the same-width 16-bit gate interior repeats the wave280 n % 512
# split for the two larger-g classes (kernel repeats, one process per shape,
# min of 3 rounds, ns/elem).  g = 16 (cfg m/4 x 32): from m = 3584 up BN 16
# reads 1.34-1.58 against 1.62-1.70 on n % 512 != 0 (3584x1088 1.53 vs 1.69,
# 4608x1088 1.42 vs 1.66, 5632x1088 1.40 vs 1.65, 6656x1088 1.34 vs 1.63,
# 7680x1088 1.35 vs 1.62, 3584x2112 1.56 vs 1.70, 6656x8000 1.47 vs 1.69,
# 6656x12352 1.64 vs 1.72); n <= 1024 also wins (6656x256 1.33 vs 1.64,
# 6656x512 1.42 vs 1.62, 4608x1024 1.52 vs 1.64, 5632x1024 1.51 vs 1.66,
# 7680x1024 1.42 vs 1.62) and the n % 512 arm fades past 12800 (12928 1.66
# vs 1.71, 13184 1.71 vs 1.72, 14400 1.77 vs 1.73).  Aligned n >= 1536
# stays BN 32 (1536 1.67 vs 1.69, 2048 1.92 vs 1.67, 3072 2.12 vs 1.67,
# 4096 2.71 vs 1.73, 6144 2.26 vs 1.70, 8192 1.87 vs 1.72, 12288 1.97 vs
# 1.72) and m = 1536/2560 stay BN 32 (2560x1088 1.92 vs 1.74, 1536x1088
# 1.84 vs 1.76).  g = 8 (cfg m/4 x 64): from m = 5376 up BN 16 wins on
# n % 512 != 0, 1024 <= n <= 8192 (5376x1088 1.36 vs 1.46, 5376x768 1.35
# vs 1.41, 5376x2112 1.37 vs 1.43, 5888x2112 1.37 vs 1.46, 6400x2112 1.35
# vs 1.48, 6912x1088 1.32 vs 1.48, 7936x1088 1.33 vs 1.46, 7936x2112 1.31
# vs 1.43); m = 4864 is the edge (1088 1.39 vs 1.47 but 768/896 tie and
# 1280 1.45 vs 1.39) so the arm starts at 5376, aligned n stays BN 64
# (7936x1024 1.45 vs 1.41, 2048 1.75 vs 1.41, 4096 2.71 vs 1.44), n < 1024
# stays BN 64 (5376x512 1.44 vs 1.43) and n > 8192 stays BN 64 (6912x10304
# 1.52 vs 1.44).  The high band above 8192 keeps wave280 unchanged.
# wave282: the f16/bf16 -> f32 cast route takes BN 16 too, but the split is
# not n % 512 -- it is per class and holds on aligned and unaligned n alike
# (interleaved kernel grid, one process per shape, min of 3 rounds, ns/elem).
# g = 16, cfg m/8 x 256 (or m/16 x 512 below the old n floor): from m = 3584
# up m/8 x 16 reads 2.11-2.46 against 2.49-2.58 (3584 2.34 vs 2.49, 4608
# 2.11-2.34 vs 2.51-2.54, 5632 2.01-2.26 vs 2.49-2.53, 6656 1.96-2.20 vs
# 2.48-2.53, 7680 1.91-2.17 vs 2.48-2.52), also at n = 560..1024 (4608x560
# 2.09 vs 2.56, 3584x560 2.29 vs 2.52) and out to 61440 (4608x61440 2.39
# vs 2.57); m = 1536/2560 stay on the old cfg (2560x1088 2.70 vs 2.51, 1536
# 2.82 vs 2.60).  n = 32768 and n >= 65528 lose (5632x32768 2.88 vs 2.60,
# 7680x32768 3.00 vs 2.57, 3584x65528 2.86 vs 2.63, 4608x65536 3.37 vs
# 2.59; 32704 2.28 vs 2.59 and 3584x61440 2.42 vs 2.56 still win) so the
# arm stops at n = 61440 and skips n % 32768 == 0.
# wave284: the cast g = 16 BN 16 arm runs to n = 65520; the n = 32768 hole
# is a single point (kernel grid, one process per shape, min of 3 rounds,
# ns/elem, BN 256 -> BN 16): 5632x61440 2.40, 62464 2.31, 63488 2.29,
# 64512 2.27, 65280 2.27, 65472 2.27, 65504 2.35, 65520 2.31 against 2.59;
# 65521 2.50 vs 2.71 and 65524 2.59 vs 2.67 thin / tie, 65528 2.98 vs 2.60
# loses.  m = 4608: 64512 2.38, 65024 2.34, 65280 2.33, 65528 2.97;
# m = 7680: 64512 2.28, 65024 2.26, 65280 2.25, 65528 3.04.  Hole:
# 5632x32768 2.62 vs 2.59, while 32744 2.30, 32752 2.34, 32760 2.34 and
# 32776 2.34 all win, so only n % 32768 == 0 loses.  m = 1536/2560 have no
# BN 16 arm (1536 2.88-3.01 vs 2.54-2.73; 2560 2.61-2.73 vs 2.51-2.59).
# g = 64 keeps BN 128 (6144 2.90-3.08 vs BN 16 3.26-4.56, 2048x1088 3.17 vs
# 3.67, 10240 mixed 3.02-3.21 vs 3.20-3.32); g = 32 holds at 10304 (10496
# 2.73 vs 2.74, 10624 2.73 vs 2.79, 10752 2.81 vs 2.74 mixed, 10944/11264
# lose).
# g = 32, cfg m/4 x 128: m/4 x 16 reads 2.20-2.63 against 2.69-2.89 on
# 3072/5120/7168 (3072x1088 2.31 vs 2.89, 5120x1088 2.20 vs 2.82, 7168x1088
# 2.16 vs 2.85) through n = 10304 (3072x10304 2.73 vs 2.79, 7168 2.68 vs
# 2.73); past it BN 16 loses (11264 2.84 vs 2.79, 7168x10752 2.79 vs 2.73,
# 12288 and 16384 0.93-0.94), so the arm stops at n = 10304.  g <= 4 keeps
# BN 128 (BN 16 5.19 vs 1.54 at 224, 2.26 vs 1.39 at 2432), g = 64 keeps 128
# (2048x1088 3.71 vs 3.15), m = 1024 and m = 768 keep their cfg.
# wave283: (1) the high-band g = 8 n % 512 != 0 arm runs past 8192 through
# n = 12352.  Sequential kernel grid, one process per shape, min of 3 rounds
# (ns/elem, BN 64 -> BN 16): 33024x8320 1.40 -> 1.20, 33024x10304 1.42 ->
# 1.30, 33024x12352 1.43 -> 1.41, 33024x14400 1.43 -> 1.51 (stays BN 64);
# 65792x8320 1.39 -> 1.15, 65792x10304 1.41 -> 1.25, 65792x12352 1.41 ->
# 1.36, 65792x14400 1.43 -> 1.45 (stays BN 64).  Aligned n stays BN 64:
# 33024x6144 1.40 vs 2.10, 7168 1.42 vs 2.30, 8192 1.41 vs 1.74, 8704 1.42
# vs 1.63; 10240/11264/12288 aligned read 1.37-1.42 vs 1.41-1.43 (65792x12288
# 1.35 vs 1.40 mixed, 65792x8192 1.40 vs 1.45) so aligned n is left out.
# (2) the in-gate g = 8 (m >= 5376) BN 16 arm takes n < 1024 as well:
# 5376x256 1.44 -> 1.36, 5376x384 1.42 -> 1.38, 5376x512 1.44 -> 1.37,
# 5376x640 1.39 -> 1.35, 5376x768 1.37 -> 1.36; 6400x512 1.41 -> 1.32,
# 6400x768 1.41 -> 1.32; 6912x512 1.41 -> 1.41, 6912x768 1.41 -> 1.34;
# 7936x640 1.39 -> 1.32, 7936x768 1.40 -> 1.34, 7936x896 1.40 -> 1.32.
# m = 4864 stays BN 64 below the threshold (4864x512 1.41 vs 1.44, 4864x640
# 1.39 vs 1.40, 4864x768 1.41 vs 1.44, 4864x1024 1.42 vs 1.63, 4864x1280
# 1.39 vs 1.44, 4864x4096 1.46 vs 1.54) even though BN 16 edges ahead on
# n % 512 == 64/448 there (1088 1.48 -> 1.40, 1472 1.49 -> 1.42, 2112 1.49
# -> 1.42), which is left for a later wave.
# wave287: the cast g = 32 class (m = 1024 * odd) also opens above the
# cap, through m = 2^22.  Above the cap it takes m/4 x 16 for n <= 4096
# (with no lower bound: 9216x32 21.2 -> 2.62 ns/elem, 64 10.4 -> 2.12,
# 768 3.16 -> 2.22, 1024 3.11 -> 2.22, 4096 3.10 -> 2.36) and m/8 x 16
# for 4096 < n <= 32752, where the BN 16 grid stays under 2048 column
# blocks (kernel grid: 11264 2.39 vs 2.74, 9216 2.46 vs 2.64, 8192 2.40
# vs 2.46, 32752 2.61 vs 2.84; 32753 3.01 vs 2.97, 32768 3.39 vs 2.83).
# Public entry: 4160 1.41, 6144 1.36, 8192 1.28, 11264 1.22, 12288
# 1.37, 16384 1.37, 30720 1.18, 32752 1.41, 32753 1.12, 32768 1.21,
# 65536 1.21.  Past n = 32752
# it keeps m/4 x 128.  The 1 MiB stride window does not touch g = 32:
# 523264x1024 1.45x, 525312x1024 1.44x.
# wave288: the cast g = 128 class (m = 4096 * odd) also opens above
# the cap, through m = 2^21, for n >= 16.  It keeps m/4 x 128 from
# n = 512 up and takes m/4 x 32 below that (see the note on
# _T2D_ROWS16_CAST_G128_M_MAX).
# wave289: the cast g = 16 class above the cap takes m/4 x 16 instead of
# m/8 x 16 on the narrow n arm: public entry A/B (m/8 x 16 -> m/4 x 16,
# min of 2x2, bit exact, ns/elem in parentheses) at m = 8704: 560 1.05
# (1.88 -> 1.79), 1024 1.15-1.25, 2048 1.08, 3072 1.27, 4096 1.18, 4608
# 1.24, 5120 1.23, 6144 1.17, 7168 1.22, 8192 1.19-1.22, 9216 1.19,
# 10240 1.14, 11264 1.05, 12288 0.92, 14336 0.84, 16384 0.72, 32752
# 0.71, 65520 0.77; m = 12800: 8192 1.28, 10240 1.11, 12288 1.00,
# 16384 0.84 (kernel grid); m = 16896: 8192 1.25, 11264 1.07, 12288
# 1.15, 14336 1.00, 16384 1.02; m = 66048: 1024 1.05, 8192 1.37,
# 10240 1.06, 12288 1.05.  So n <= 10240 for every m, and m >= 16384
# through n = 16384 (no loss on any point measured).  The kernel grid
# agrees on the shape of it (8704: 560 1.85 -> 1.75, 1024 1.86 -> 1.77,
# 4160 1.98 -> 1.95, 8192 2.12 -> 2.17, 32752 2.31 -> 3.27, 65520 2.33
# -> 3.23; 12800x16384 2.66 -> 3.17; 16896x8192 2.19 -> 1.99) though
# the public old arm reads wider swings.  8704x4160 is the one public
# point that read flat (1.00) against the kernel grid 1.02.  Deep m
# keeps the win at n = 1024 (131584 1.02, 262656 1.01, 1050112 1.00)
# and at n = 4160 (131584 1.03).  The 1 MiB stride window keeps m/16 x 8
# (524800x1024 and 1048064x1024 unchanged), n > 65520 keeps BN 256
# (m/4 x 16 reads 0.80 there), and the in-gate m <= 8192 class keeps
# m/8 x 16 (wave282).
# wave291: the cast g = 64 class above the cap also opens narrow n
# (>= 16) and slabs 1..4, with m/8 x 32 on n < 512 and m/4 x 128 from
# n = 512 up (see the wave291 note on _T2D_ROWS16_CAST_G64_M_MAX).
# wave292: the same n < 512 cfg serves the below-cap g = 64 narrow band.
def _t2d_rows_cfg(m, esz, desz=None, n=None):
    """(BM, BN) for the rows kernel: keep BN*g/256 at or below 32 lines a set."""
    desz = esz if desz is None else desz
    if esz == 2:
        if desz == 2 and m < 384:
            return (32 if m < 160 else 64), 256
        if desz == 4 and m < 128:
            return 32, 256
        if desz == 4 and m == 1024:
            return (32 if n is not None and n >= 512 else 64), 256
        if desz == 4 and m == 768:
            return m // 8, 512
        if desz == 4 and m > 1024:
            g = _t2d_rows_g(m, esz)
            if g == 32 and n is not None and m > _T2D_ROWS16_M_MAX:
                # wave287: above the cap cast g = 32 takes m/4 x 16 for
                # n <= 4096 (no lower bound) and m/8 x 16 through
                # n = 32752 (see the note on _t2d_rows_cfg); wave293
                # keeps it through the raised cap (m/8 x 16 ties)
                if n <= 4096:
                    return m // 4, 16
                if n <= 32752:
                    return m // 8, 16
            if g == 32 and n is not None and 1024 <= n <= 10304:
                # wave282: cast g = 32 takes m/4 x 16 (see the note on
                # _t2d_rows_cfg)
                return m // 4, 16
            if g == 64 and n is not None and n < 512:
                # wave291: cast g = 64 takes m/8 x 32 on narrow n (the
                # m/4 x 128 grid is 4 x 1 programs above the cap); wave292
                # extends the same cfg to the below-cap narrow band;
                # wave294 takes BN 16 where n < 32 or n % 8 == 0 and
                # keeps BN 32 on the ragged tails (see the note on
                # _T2D_ROWS16_CAST_G64_M_MAX)
                return m // 8, (16 if n < 32 or n % 8 == 0 else 32)
            if g in (32, 64):
                return m // 4, 128
            if g == 16:
                # wave286: above the cap a source row stride within 2 KiB
                # of a 1 MiB multiple (m % 2^19 == +-512) collapses both
                # the tile and the m/8 x 16 rows cfg; m/16 x 8 reads
                # 2.0-2.6 ns/elem there
                if m > _T2D_ROWS16_M_MAX:
                    s20 = (2 * m) % (1 << 20)
                    if s20 <= 2048 or s20 >= (1 << 20) - 2048:
                        return m // 16, 8
                    # wave289: above the cap cast g = 16 takes m/4 x 16 on
                    # n <= 10240, and m >= 16384 runs it through n = 16384
                    # (see the note on _t2d_rows_cfg)
                    if (n is not None and 560 <= n
                            and n <= (16384 if m >= 16384 else 10240)):
                        return m // 4, 16
                # wave282: cast g = 16 from m = 3584 up takes m/8 x 16
                # wave284: arm runs to n = 65520 (see the note on
                # _t2d_rows_cfg)
                if (m >= 3584 and n is not None and 560 <= n <= 65520
                        and n % 32768):
                    return m // 8, 16
                if n is not None and m > 1536:
                    lo = 1024 if m >= 4608 else 2048
                    if n < lo:
                        if n < 576:
                            return m // 16, (512 if m <= 2560 else 256)
                        return m // 16, (512 if m <= 4608 else 256)
                if n is not None and n < 2048:
                    return m // 8, (512 if m <= 4608 else 256)
                return m // 8, (512 if m <= 1536 else 256)
            if (g == 128 and n is not None and m > _T2D_ROWS16_M_MAX
                    and n < 512):
                # wave288: above the cap cast g = 128 takes m/4 x 32 for
                # n < 512 (see the note on _t2d_rows_cfg)
                return m // 4, 32
        if desz == 2 and m >= 384:
            g = _t2d_rows_g(m, esz)
            if g == 8 and m > _T2D_ROWS16_M_MAX:
                # wave278: bad-stride windows take BN 8, small n BN 16
                # wave280: n % 512 != 0 (up to n = 8192) and n = 1024 at
                # m >= 65536 take BN 16 too (see the note on _t2d_rows_cfg)
                s = 2 * m
                s19 = s % (1 << 19)
                s20 = s % (1 << 20)
                if (s19 <= 512 or s19 >= (1 << 19) - 512
                        or s20 <= 2048 or s20 >= (1 << 20) - 2048):
                    return (m + 3) // 4, 8
                if n is not None and (n < 1024
                                      or (n <= 12352 and n % 512)
                                      or (n == 1024 and m >= 65536)):
                    return (m + 3) // 4, 16
                return (m + 3) // 4, 64
            if g == 8 and m >= 768:
                # wave281: in-gate g = 8 takes BN 16 on n % 512 != 0 too
                # wave283: and on n < 1024 (see the note on _t2d_rows_cfg)
                if (m >= 5376 and n is not None and n <= 8192
                        and (n < 1024 or n % 512 != 0)):
                    return m // 4, 16
                return m // 4, 64
            if g == 16 and m >= 1536:
                # wave281: g = 16 takes BN 16 from m = 3584 up
                if (m >= 3584 and n is not None
                        and (n <= 1024 or (n <= 12800 and n % 512 != 0))):
                    return m // 4, 16
                return m // 4, 32
        return m // 4, 128
    g = _t2d_rows_g(m, esz)
    if desz == 2:
        if g <= 4:
            return (m // 4, 128) if m >= 128 else (32, 256)
        if g == 16 and 6400 < m <= 7424:
            return m // 8, 256
    if desz == 4 and g <= 4 and m >= 128:
        return (m + 3) // 4, 128
    if desz == 4 and g == 16 and m > 2048:
        if m > _T2D_ROWS32_HIGH_M_MAX:
            if (m * 4) % (1 << 20) in (1024, (1 << 20) - 1024):
                return (m + 7) // 8, 8
            return (m + 3) // 4, 16
        return ((m + 3) // 4 if m <= 2816 else (m + 7) // 8), 32
    # wave279: g = 256 at m = 8192/16384 wants BN 32 instead of 64.  Their
    # 32 KiB / 64 KiB row strides put all 64 lanes of a BN 64 load on the
    # same L1 set (rows 5.10-5.93 ns/elem at m = 8192, 6.65 at 16384x65536);
    # BN 32 reads 4.14-4.40 at m = 16384 and 4.24 at m = 8192.  Fresh-process
    # public-entry A/B, BN 64 -> BN 32 (ms): 8192x32768 1.39 -> 1.14 (1.22;
    # two fresh repeats 1.20/1.22, one earlier process read 1.04 on the old
    # arm), 8192x32769 1.37 -> 1.23 (1.11), 8192x33024 1.32 -> 1.15 (1.15),
    # 8192x36864 1.54 -> 1.28 (1.21), 8192x40000 1.74 -> 1.39 (1.25),
    # 8192x49152 2.30 -> 1.71 (1.35), 8192x65536 3.18 -> 2.28 (1.40);
    # 16384x65536 7.14 -> 4.72 (1.51).  Other g = 256 m keep BN 64
    # (4096/12288/20480/24576/28672 controls 1.00) and the exact 1 MiB
    # window above 20480 keeps BN 8.
    if desz == 4 and g == 256 and m in (8192, 16384):
        return (m + 3) // 4, 32
    if (desz == 4 and g == 256 and m > _T2D_ROWS32_HIGH_M_MAX
            and m % (1 << 18) == 0):
        return (m + 3) // 4, 8
    # wave275: the cliff band above 32512: m/4 x 16 at g = 32, m/4 x 8 at
    # g = 64/128/256.
    if (desz == 4
            and _T2D_ROWS32_CLIFF_M_MAX < m <= _T2D_ROWS32_G16_HIGH_M_MAX
            and g in (32, 64, 128, 256)):
        return (m + 3) // 4, (16 if g == 32 else 8)
    # wave276: the g = 8 class above 4096: m/4 x 16 below n = 12288
    # (m/4 x 64 above), m/4 x 8 for the 512 KiB-multiple stride window
    # above 2^17 (see the gate note).
    if (desz == 4 and _T2D_ROWS32_M_MAX < m <= _T2D_ROWS32_G16_HIGH_M_MAX
            and g == 8):
        if m > (1 << 17) and m % (1 << 17) in (128, (1 << 17) - 128):
            return (m + 3) // 4, 8
        return (m + 3) // 4, (16 if n is not None and n < 12288 else 64)
    if g == 8 and m >= 384:
        return (m + 3) // 4, 64
    if g >= 16 and m >= 768:
        bn = 32 if g == 16 else (128 if g in (32, 64) else 64)
        return (m + 3) // 4, bn
    bn = min(_T2D_ROWS_BN, max(32, _T2D_ROWS_ELEMS // g))
    return (128 if bn < _T2D_ROWS_BN else _T2D_ROWS_BM), bn


def _t2d_fold(slabs, m, n):
    """Fold the column block onto grid axis 0 when the slab axis is too thin.

    wave230 folded only at slabs == 1 because small slabbed tensors lost 1.5-3x
    under the folded grid.  The loss is a per-slab size effect: below ~256 KB a
    slab's folded programs are too small to fill a core.  Measured (ms, old ->
    folded): 2x2048^2 71.3 -> 38.2, 4x1024^2 20.3 -> 19.3, 2x1024x512
    15.2 -> 6.6, 2x512x512 7.2 -> 4.2, 3x2048x512 19.6 -> 13.5, and on the
    losing side 4x512x256 1.10 -> 3.09, 8x512x256 2.01 -> 6.21, 16x256x256
    2.09 -> 6.21, 4x1024x512 11.5 -> 13.5.  So: fold from 1 MiB up, and for
    two slabs also from 256 KiB (the slab axis alone cannot fill 8 cores).
    """
    if slabs == 1:
        return True
    per = m * n
    return per >= (1 << 20) or (slabs <= 2 and per >= (1 << 18))


# wave232: a 2-byte element makes the default TN=32 store only 64 B per
# destination row, half a 128 B line, so every row pays a partial-line write.
# Holding the tile at 8192 elements with TM = m/2 (16 KB of halves) makes the
# store a full line and keeps the working set in L1.  Measured, interleaved,
# min of 9 (ms, shipped -> this rule), f16 and bf16 within 3% of each other:
#   256x8192 7.1 -> 2.9, 256x4096 3.4 -> 1.9, 256x16384 18.4 -> 7.0,
#   128x8192 3.5 -> 1.3, 128x4096 1.8 -> 0.75, 64x16384 3.5 -> 1.0,
#   384x8192 4.9 -> 3.8, 200x3000 2.5 -> 1.0, 255x1025 1.0 -> 0.47.
# The rule stops paying at m = 480 (1.07x) where TM would have to exceed 128,
# ties at 500-511 and collapses at m = 512 (5.6 -> 13.9): the 8192-element
# shape alone does not carry past 384.  wave233 replaces the upper gate with
# the aliasing rule below rather than extending this branch.
# f32 is untouched: its TN=32 store is already a full line and the same rule
# loses 0.5x.
_T2D_16B_ELEMS = 8192

# wave233: past m = 384 the 8192-element tile is not the whole story.  L1d here
# is 64 KB, 4-way, 256 sets, 64 B lines.  A tile holds TN source rows, each
# starting m*2 B further on, so when m is a multiple of 32 the rows land
# m/32 lines apart and TN * gcd(m/32, 256) / 256 of them share one L1 set.
# Measured on n = 8192, interleaved A/B, min of 5-9 (ms, shipped -> this rule):
#   416 5.0 -> 3.3, 448 4.7 -> 3.5, 496 6.7 -> 5.2, 640 7.3 -> 5.9,
#   768 8.2 -> 6.9, 896 11.9 -> 8.1, 1024 31.9 -> 22.5 (1.42x, TN must be 16),
#   1088 18.3 -> 16.6, 1280 19.3 -> 18.1, 1536 35.2 -> 24.9 (1.41x, TN 32),
#   1792 27.4 -> 26.1; small n is no worse (1024x512 2.1 -> 0.9, 2.4x) and the
#   folded slabbed path follows: 2x1024x8192 62.2 -> 44.9, 3x1536x4096 1.46x.
# m = 2048 is the wall (2048/32 = 64 lines, every row of a 64-row tile hits one
# set, 57 ms no matter the tile) and stays on 512x64; 1792 is the measured edge.
# The tile is capped at 256 columns once TN = 64: 512-column tiles lose at 544
# (5.9 vs 5.3) and collapse at m = 2048 (57 -> 70).
_T2D_16B_ALIAS_M = 1792

# wave235: a tall, narrow f32 plane (n <= 512) is not served by the 256x32
# default: the short axis splits into only a few column blocks and the cores
# work on small tiles.  Measured on the board, interleaved A/B, min of 7-9 (ms,
# shipped -> this rule): 3001x117 1.36 -> 0.91 (1024x16), 3001x256 2.40 -> 1.56,
# 3001x512 4.44 -> 3.06, 3001x64 1.01 -> 0.61, 1024x117 0.97 -> 0.58 (512x8),
# 1024x32 0.91 -> 0.33, 1536x256 1.97 -> 1.06 (512x16), 512x117 0.62 -> 0.40
# (256x16), 512x512 1.86 -> 0.90, 4096x117 3.02 -> 2.18 (1024x8), 640x48
# 0.38 -> 0.32, 3001x17 0.86 -> 0.59.  TM is half the highest power of two not
# above m, clamped to 256..1024; TN is 8 when m is a multiple of 1024 and 16
# otherwise (the same L1 set stride that narrows the 16-bit tile above).  The
# n = 512 corner with m a multiple of 1024 keeps the 512x64 tile (the narrow
# tile loses 0.94x at 1024x512, 0.95x at 2048x512, 0.93x at 4096x512).  The
# rule stops at m = 1024 except for m = 512: 640..960 keep 256x32 (640x512
# 0.94 -> 1.12, 768x512 1.11 -> 1.27, 896x256 0.70 -> 0.76) while 512 wins
# 1.6-2.1x at every n.  n > 512 is untouched, as are m < 512 (129x117 and
# 256x117 unchanged), 16-bit, f64, casts and the unfolded slabbed launches.
def _t2d_f32_narrow_tile(m, n):
    tm = min(1024, max(256, 1 << (m.bit_length() - 2)))
    tn = 8 if m % 1024 == 0 else 16
    return tm, min(tn, triton.next_power_of_2(n))


def _t2d_tile(m, n, esz, fold=True, desz=None):
    # The rule is measured on the folded grid.  An unfolded slabbed launch
    # (4x256x2048, 512 Ki a slab) keeps the old tile: 3.35 -> 3.75 ms with it.
    # It also needs the same element width on both sides: a 16-bit load feeding
    # a 32-bit store holds 48 KB of a 8192-element tile and spills (f32 -> f16
    # 256x8192: 4.1 -> 20.7 ms), so casts keep the old tile.
    desz = esz if desz is None else desz
    if esz == 2 and desz == 2 and fold:
        if m <= 384:
            tm = min(128, max(8, triton.next_power_of_2(m) // 2))
            return tm, max(16, min(_T2D_16B_ELEMS // tm,
                                   triton.next_power_of_2(n)))
        if m <= _T2D_16B_ALIAS_M:
            g = gcd(m // 32, 256) if m % 32 == 0 else 1
            # next_power_of_2(n) would round 40 up to a 64-wide tile and lose
            # 14% on a 0.2 ms shape; round down instead when n < 64.
            ncap = (triton.next_power_of_2(n) if n >= 64
                    else max(16, 1 << (int(n).bit_length() - 1)))
            tn = min(64, max(16, 512 // g), ncap)
            # A 64-row tile is wave232's store-width win; below 256 Ki elements
            # the old 32-row tile is as good (400x64: 0.21 vs 0.24 ms) and the
            # grid is too thin to fill the cores either way.
            if tn < 64 or m * n >= (1 << 18):
                tm = 256 if tn == 64 else _T2D_16B_ELEMS // tn
                return min(tm, triton.next_power_of_2(m)), max(16, tn)
    if (esz == 4 and desz == 4 and fold and n <= 512
            and (m >= 1024 or m == 512)
            and not (n == 512 and m % 1024 == 0)):
        return _t2d_f32_narrow_tile(m, n)
    # 512x64 is two f32 registers per lane and spills at 8 bytes an element.
    if m >= 1024 and n >= 512 and esz <= 4:
        return 512, 64
    return min(256, triton.next_power_of_2(m)), min(32, triton.next_power_of_2(n))


# wave237: the f32 tile's load side aliases when the dense source rows are a
# multiple of 16 cache lines apart (g = gcd(m/16, 256) >= 16): every row of the
# (TN, TM) block starts on the same L1 (256 sets) and L2 (4096 sets) sets, and
# the 2-D block reads at 1.8-2.6 GB/s instead of 3.0-3.3.  Padding the source
# rows by 16 f32 (one 64 B line, SM = round_up(m, TM) + 16, an odd line stride
# when g >= 16) and transposing from that copy fixes it.  Measured on the
# board, interleaved, min of 4-5 (ms, shipped tile -> pad copy + padded tile):
#   1024x1024 4.51 -> 3.23 (1.40x), 1024x2048 8.84 -> 6.15, 1536x1536 9.17 ->
#   6.93, 2048x1024 8.85 -> 6.21, 2048x2048 17.35 -> 12.05, 2048x4096 34.4 ->
#   23.9, 2304x8192 75.2 -> 60.2 (1.25x), 2560x2048 20.0 -> 14.9, 3072x3072
#   38.7 -> 26.3, 4096x2048 34.3 -> 23.3, 4096x4096 68.5 -> 46.9 (1.46x),
#   4096x8192 164 -> 99 (1.66x), 8192x8192 405 -> 201 (2.01x), 1024x513
#   3.26 -> 2.45, 1280x513 4.49 -> 3.62, 1280x1024 5.79 -> 4.60,
#   1024x512 2.32 -> 1.81.
# g <= 8 does not repay the pad copy (the rows kernel already breaks even
# there): 1152x2048 7.87 -> 8.60 (0.91x), 1408x1024 4.18 -> 4.69, 1088x2048
# 7.55 -> 8.45, 1056x2048 7.25 -> 8.39, 1040x2048 7.60 -> 8.33, 2176x4096
# 26.3 -> 28.6, 2176x8704 58.1 -> 62.3, 3001x4096 30.3 -> 39.8, 4100x4096
# 47.9 -> 52.8.
# The 256x32 default tile also gains when its rows are 32 lines apart (m =
# 512, g = 32) and n >= 768: 512x768 2.82 -> 1.52, 512x1024 3.77 -> 2.00,
# 512x1536 5.47 -> 2.75 (1.85-1.99x); 512x512 is narrow-n (256x16) and keeps
# its tile, and 768x1024/768x2048 (g = 16) lose 0.90-0.92x.  Slabs, casts,
# 16-bit, f64, the narrow-n tiles and the rows route are untouched.
_T2D_PAD = 16

# wave238: the same pad two-pass pays on folded slabbed f32 planes and on
# 16-bit 2-D planes.  Slabbed f32 (one slab buffer, one launch per slab;
# interleaved A/B, min of 15, ms shipped tile -> pad): 2x4096x4096 138.9 ->
# 99.1 (1.40x), 2x2048x2048 34.7 -> 25.9, 2x1024x1024 8.7 -> 7.3, 4x1024x1024
# 17.2 -> 14.8, 3x1536x4096 71.8 -> 57.8, 2x2048x4096 69.0 -> 50.3,
# 2x4096x2048 67.7 -> 50.1, 2x1024x512 4.5 -> 4.0, 2x2048x512 8.8 -> 6.9,
# 2x1024x513 9.3 -> 5.3, 2x6144x6144 308 -> 216.  Only the 512x64 class
# (g >= 16) is taken: the 256x32 slabbed class loses (4x512x2048 11.8 ->
# 16.1, 2x512x2048 5.8 -> 7.9) and folded/unfolded slabs do not differ.
#
# 16-bit (element 2 B, source row stride m/32 lines): g = gcd(m/32, 256) is
# the L1 set stride again, and the pad is one full 64 B line = 32 halfs
# (round_up(m, TM) + 32 keeps the line stride odd).  Measured interleaved A/B,
# min of 15 (ms, shipped tile -> padded tile):
#   m >= 2048, g >= 16 (512x64 padded tile): 2048x8192 57.5 -> 32.5,
#     4096x8192 114.7 -> 63.6, 8192x8192 232 -> 129, 2560x8192 59.9 -> 39.1,
#     3584x8192 84.0 -> 54.5, 6144x8192 169 -> 98.2, 2048x256 2.14 -> 1.37,
#     2048x192 2.09 -> 1.29, 2048x224 2.11 -> 1.40, 4096x256 4.11 -> 2.36,
#     2048x512 3.74 -> 2.28; 2048x128 ties (1.25 -> 1.24), so n starts at 192.
#     m = 1536 (the 256x32 tile, 48-line stride) only gets 1.02-1.10x and is
#     left on the plain tile; g <= 8 loses: 640x8192 6.1 -> 6.5, 768x8192
#     7.4 -> 7.9, 896x8192 8.6 -> 12.7, 1280x8192 18.0 -> 19.0, 1792x8192
#     25.9 -> 26.7, 2304x8192 35.4 -> 34.8.
#   m = 1024 (shipped 512x16), n >= 2048: 1024x8192 22.3 -> 15.3,
#     1024x4096 11.2 -> 7.7, 1024x2048 5.64 -> 4.06 (1.39x); n = 1792 loses
#     3.14 -> 3.54 and n = 1536 loses 2.95 -> 3.16.
#   m = 512 (shipped 256x32) does not repay the pad at the public entry:
#     512x1024 0.77 -> 1.09 (0.70x), 512x2048 1.35 -> 1.65 (0.82x), 512x8192
#     5.68 -> 5.23 (1.09x), so it stays on the plain tile (a direct-launch
#     probe had shown 512x1024 1.84 -> 1.00, which the public entry did not
#     reproduce).
#   slabs follow the m = 1024 / m >= 2048 classes (2x1024x8192 43.9 -> 30.5,
#     2x2048x4096 57.2 -> 31.4, 4x1024x4096 44.1 -> 31.5, 2x4096x4096 115 ->
#     63.2, 3x2048x4096 85.0 -> 47.1, 2x1024x2048 11.3 -> 8.2); slabbed
#     m = 512 is not taken (2x512x2048 2.68 -> 2.67).
# The 16-bit padded tile is 512x64 for every class taken (within 2% of
# 128x128 on the m >= 1024 shapes measured).
# wave239: the padded 16-bit tile 512x64 is not the only tile.  128x256 (the
# same 64 KB of halves) is 1.02-1.16x faster on the padded source when the
# destination row stride is a multiple of 2 KB (gcd(n/32, 256) >= 32) and
# n >= 2048; at g_n <= 16 it loses badly (1536x2304 0.83, 2048x2560 0.86,
# both g_n <= 16) so those n keep 512x64.  m = 1536 joins at
# n >= 2048 (512x64 1.03-1.07, 128x256 1.07-1.16: 1536x2048 1.07, 1536x3072
# 1.09, 1536x4096 1.10, 1536x5120 1.09, 1536x6144 1.11, 1536x7168 1.12,
# 1536x8192 1.16), and m = 512 at n >= 4096 with g_n >= 32: 512x4096 1.00-1.48,
# 512x5120 1.06, 512x6144 1.08, 512x7168 1.35, 512x8192 1.11-1.41 (bf16 1.30
# at 4096, 1.18 at 8192).  The 512x64 padded tile collapses on m = 512
# (0.36-0.47) and slabbed m = 512 stays plain (2x512x4096 0.95, 2x512x8192
# 1.07).  Already-padded classes gain 128x256 on big n: 2048x8192 1.06-1.08,
# 4096x8192 1.07, 2560x8192 1.07, 1024x8192 1.05, 2048x2048 1.02.
# wave240: after the tile kernel lost tl.trans the slabbed m = 512 class
# wins at n >= 8192 and stays flat below it (public entry, min of 15, ms,
# plain -> padded): 2x512x8192 10.13 -> 8.46 (1.20), 2x512x12288 14.32 ->
# 12.12, 2x512x16384 23.01 -> 15.83 (1.45), earlier run 2x512x8192 9.61 ->
# 8.46, 2x512x16384 25.88 -> 16.12 (1.61), 3x512x8192 20.07 -> 12.81,
# 4x512x8192 25.03 -> 17.07; n = 4096 stays flat and unstable
# (2x512x4096 0.95/1.01/0.98, 3x512x4096 1.42/1.02, 4x512x4096 1.39/0.98)
# so the slabbed branch starts at n = 8192.
_T2D_PAD16 = 32


def _t2d_pad_ok(m, n, esz, desz, fold, slabs, tm, tn):
    if not fold or esz != desz:
        return False
    if esz == 4:
        if m % 16:
            return False
        g = gcd(m * 4 // 64, 256)
        if slabs != 1:
            return tm == 512 and tn == 64 and g >= 16
        if tm == 512 and tn == 64:
            return g >= 16
        return tm == 256 and tn == 32 and g >= 32 and n >= 768
    if esz == 2:
        if m % 32 or gcd(m // 32, 256) < 16:
            return False
        if m >= 2048:
            return n >= 192
        if m in (1024, 1536):
            return n >= 2048
        if m == 512:
            if slabs == 1:
                return n >= 4096 and gcd(n // 32, 256) >= 32
            return n >= 8192 and gcd(n // 32, 256) >= 32
        return False
    return False


# wave241: the f32 padded route also wants 256x128 when the destination row
# stride is a multiple of 2 KB (n % 512 == 0, n >= 1024), the same condition
# wave239 found on the 16-bit padded route.  Public entry, interleaved A/B,
# min of 15 (ms, pad 512x64/256x32 -> pad 256x128): 1024x1024 3.12 -> 3.09,
# 1024x2048 5.92 -> 5.80, 2048x1024 6.08 -> 5.80, 2048x2048 11.67 -> 11.12,
# 2304x8192 51.7 -> 47.7 (1.08x), 3072x3072 24.3 -> 23.8, 4096x4096 43.4 ->
# 41.3 (1.05x), 4096x8192 87.3 -> 83.6 (1.04x), 512x1024 1.94 -> 1.76 (1.11x),
# 512x1536 2.68 -> 2.35 (1.14x), 2x1024x1024 1.02, 2x2048x2048 23.6 -> 22.1
# (1.07x), 2x2048x4096 1.06, 2x4096x4096 1.06, 4x1024x1024 1.01, 3x1536x4096
# 1.04.  Widths that are 128 multiples but not 2 KB rows lose 0.89-0.90x
# (1024x1280, 2048x1280, 2x1024x1280, 1024x1152) and n < 1024 loses 0.64-0.97x
# (1024x512, 1024x513, 2x1024x513, 512x768), so the gate keeps the 512x64 /
# 256x32 tile there.  128x256 was rejected: it loses at n = 513 (0.68) and
# 2x2048x512 (0.61).  Direct kernel sweep (min of 7) shows 256x128 and 128x256
# 1.03-1.08x ahead of 512x64 on the same big shapes.
def _t2d_pad_tile(m, n, esz):
    """Tile of the padded route: 16-bit (wave239), f32 2 KB rows (wave241)."""
    if esz == 2:
        if n >= 2048 and gcd(n // 32, 256) >= 32:
            return (128, 256)
        return (512, 64)
    if esz == 4 and n >= 1024 and n % 512 == 0:
        return (256, 128)
    return None


def _t2d_launch(sp, dp, slabs, m, n):
    """sp: dense (slabs?, N, M); dp: (slabs?, N, M), dense or stride (1, N)."""
    esz = sp.element_size()
    # wave231 measured the rows route on 4-byte elements only: f16 floats at
    # 2048x512 lose 0.67x and at 4096x512 0.79x, while f32 wins 2.0-2.4x on the
    # same shapes.  wave244 adds a separate 16-bit gate for the small-m classes
    # where the 16-bit tile route was slow; wave245 extends it to m up to 8192
    # (g <= 4) and to f16/bf16 -> f32 casts (see _t2d_rows16_ok).  Slabs > 4
    # keep the tile.
    desz = dp.element_size()
    rows = (esz == 4 and _t2d_rows_ok(m, n, esz, desz)) or (
        esz == 2 and desz in (2, 4) and _t2d_rows16_ok(m, n, esz, desz, slabs))
    if rows and slabs <= 4:
        bm, bn = _t2d_rows_cfg(m, esz, desz, n)
        grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
        with torch_device_fn.device(dp.device):
            if slabs == 1:
                copy_t2d_rows_kernel[grid](sp, dp, m, n,
                                           BM=bm, BN=bn,
                                           I64=(m * n > 0x7fffffff))
            else:
                # One launch per slab: a 3-D grid that reads program_id(2)
                # measured up to 15x slower on some shapes, and the slab axis
                # is exactly the one the row kernel does not need.
                for k in range(slabs):
                    copy_t2d_rows_kernel[grid](sp[k], dp[k], m, n,
                                               BM=bm, BN=bn,
                                               I64=(m * n > 0x7fffffff))
        return
    fold = _t2d_fold(slabs, m, n)
    tm, tn = _t2d_tile(m, n, esz, fold, dp.element_size())
    if _t2d_pad_ok(m, n, esz, dp.element_size(), fold, slabs, tm, tn):
        ptm, ptn = _t2d_pad_tile(m, n, esz) or (tm, tn)
        padw = _T2D_PAD16 if esz == 2 else _T2D_PAD
        nt = triton.cdiv(n, ptn)
        mt = triton.cdiv(m, ptm)
        # Round both axes up to the tile.  The masked lanes of the last block
        # still compute an address: on the padded source they must stay inside
        # the buffer (an m = 4096, n = 4100 tail read past the allocation
        # segfaulted inside the spine launcher).  The pad keeps the row stride
        # one 64 B line above a multiple of 16 lines, so the lines stay odd.
        sm = mt * ptm + padw
        pad = torch.empty((nt * ptn, sm), dtype=sp.dtype, device=sp.device)
        with torch_device_fn.device(dp.device):
            if slabs == 1:
                pad[:n, :m].copy_(sp.reshape(n, m))
                copy_t2d_pad_kernel[(nt, mt, 1)](
                    pad, dp, m, n, sm, TM=ptm, TN=ptn,
                    I64=(m * n > 0x7fffffff or n * sm > 0x7fffffff))
            else:
                # One padded slab buffer, one launch per slab: the plane is
                # exactly the padded shape and dp[k] already points at slab k.
                for k in range(slabs):
                    pad[:n, :m].copy_(sp[k])
                    copy_t2d_pad_kernel[(nt, mt, 1)](
                        pad, dp[k], m, n, sm, TM=ptm, TN=ptn,
                        I64=(m * n > 0x7fffffff or n * sm > 0x7fffffff))
        return
    mt, nt = triton.cdiv(m, tm), triton.cdiv(n, tn)
    grid = (nt * slabs, mt, 1) if fold else (slabs, mt, nt)
    with torch_device_fn.device(dp.device):
        copy_t2d_kernel[grid](sp, dp, m, n, nt, TM=tm, TN=tn, FOLD=fold,
                              I64=(slabs * m * n > 0x7fffffff))



def _strided_copy_ok(dst, src):
    if not isinstance(src, torch.Tensor):
        return False
    if dst.layout != torch.strided or src.layout != torch.strided:
        return False
    if dst.device != src.device or dst.shape != src.shape:
        return False
    if dst.dtype not in _STRIDE_DTYPES or src.dtype not in _STRIDE_DTYPES:
        return False
    if (src.dtype, dst.dtype) in _UNSAFE_CASTS:
        return False
    # wave228: the strided kernels now take a view on either side, so exactly one
    # of the two must be dense.  Two strided sides stay on the pointwise path:
    # nothing in the campaign has needed it, and the tiled kernels were only
    # verified with a dense side.
    if src.is_contiguous() == dst.is_contiguous():
        return False
    if dst.is_quantized or src.is_quantized:
        return False
    n = dst.numel()
    if n < 1024 or n > _I32_MAX:
        return False
    if any(s <= 0 for s in dst.stride()):
        return False
    span = sum((s - 1) * st for s, st in zip(dst.shape, dst.stride()))
    if span > _I32_MAX:
        return False
    if not src.is_contiguous():
        # Negative or zero source strides (flips, expand) are not covered by the
        # plans below; the pointwise path keeps them.
        if any(s <= 0 for s in src.stride()):
            return False
        sspan = sum((s - 1) * st for s, st in zip(src.shape, src.stride()))
        if sspan > _I32_MAX:
            return False
    if dst.is_conj() or dst.is_neg() or src.is_conj() or src.is_neg():
        return False
    try:
        if torch._C._is_alias_of(dst, src):
            return False
        if dst._is_zerotensor() or src._is_zerotensor():
            return False
    except Exception:
        return False
    return True


def _strided_copy(dst, src):
    if not _strided_copy_ok(dst, src):
        return False
    if src.is_contiguous():
        plan = _t2d_plan(dst, src)
        if plan is not None:
            _t2d_launch(src, dst, *plan)
            return True
    else:
        plan = _s2d_plan(dst, src)
        if plan is not None:
            m, n = plan
            slabs = dst.numel() // (m * n)
            _t2d_launch(src.transpose(-1, -2), dst, slabs, m, n)
            return True
    plan = _p4_plan(dst, src)
    if plan is not None and _p4_launch(src, dst, *plan):
        return True
    plan = _rows_plan(dst, src)
    if plan is None:
        return False
    rows, w, dw, sw = plan
    nrow = 1
    rshape = []
    dstrs = []
    sstrs = []
    for sz, ds, ss in rows:
        nrow *= sz
        rshape.append(sz)
        dstrs.append(ds)
        sstrs.append(ss)
    block = min(triton.next_power_of_2(w), 4096)
    rpp = max(1, min(16, (nrow + 127) // 128))
    grid = (triton.cdiv(nrow, rpp), triton.cdiv(w, block))
    with torch_device_fn.device(dst.device):
        copy_rows_kernel[grid](src, dst, nrow, w, tuple(rshape), tuple(dstrs),
                               tuple(sstrs), len(rshape), dw, sw,
                               RPP=rpp, BLOCK=block)
    return True


def copy_(dst, src, non_blocking=False):
    pair = _fast_pair(dst, src)
    if pair is not None:
        flat_dst, flat_src = pair
        n = dst.numel()
        with torch_device_fn.device(dst.device):
            copy_direct_kernel[(triton.cdiv(n, _BLOCK),)](flat_src, flat_dst, n, BLOCK=_BLOCK)
        return dst
    if _strided_copy(dst, src):
        return dst
    from flag_gems.ops.copy import copy_ as _generic_copy_

    return _generic_copy_(dst, src, non_blocking)
