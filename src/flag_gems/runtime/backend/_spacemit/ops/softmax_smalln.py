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

"""wave135: softmax family over a SHORT NON-POW2 middle axis (5..31).

Same wall as wave133/134: a non-last softmax whose inner axis is short goes
through the 2-D column walk, and every column of it is a masked 2-D load that
this backend scalarises (~39 ns/lane).  (200, 2560, K) dim=1 costs 155-160 ms
for K = 5/6/7/12/20/24, and the element count does not move it.

pow2 K is already handled by `softmax_smallk` (a [R, K] reshape of a flat
1-D chunk) and K == 3 by `softmax_small3`.  A non-pow2 K cannot reshape (the
1-D tile must be a power of two AND divisible by K), so this module splits the
work by what each pass actually needs.  All four rules below were measured on
the board (probe scripts /tmp/w135_probe.py, /tmp/w135_probe2.py):

  * the REDUCTION passes read a strided 2-D tile [K2, R] (column on the slow
    axis, row on the fast axis, element (c, r) at c + r*K).  One load covers
    every column, the mask is the compile-time `cc < K`, and it runs at
    2.3 GB/s: 4.4 ms for the 10.2 MB slab at K=5 (the whole old call was 156).
    A flat 1-D + lane-mask form is faster still (2.8 ms) but needs one named
    accumulator per column, i.e. a generated kernel per K - not worth it.
    wave136: the orientation flips at K2 >= 32 - `[R, K2]` (each tile row is
    one contiguous K-element run) is 23.1 vs 31.4 ms at K=24, while at K2 = 8
    and 16 `[K2, R]` still wins (K=5 6.9 vs 9.3).
  * the APPLY passes must NOT use the strided tile: a strided *store* costs
    60 ms on that same 10.2 MB (a strided load-only pass is 4.4, so the store
    is the whole bill).  They stream flat and contiguous, and get the
    per-column scalar from a small int16 class table: one BLOCK-wide row
    `cls[i] = (i + shift) % K` picked by `shift = start % K` (a scalar mod),
    then K `tl.where(cls == c, ...)` terms.  wave136 measured the three things
    that decide this pass: (a) an int8 table is a loss - the widening load
    costs more than the doubled bytes (26.2 vs 17.3 ms at K=24); (b) the chain
    length is K (the real columns), not K2 (24 vs 32 terms, 26.2 -> 32.6 the
    other way); (c) bigger chunks win outright: BLOCK 16384 is 14.3 ms at K=24
    against 34.6 at 2048 (147 MB of traffic, floor 10.2 ms), while at K=5 the
    per-outer slab is only 12800 elements and BLOCK 16384 loses to 8192
    (3.6 vs 3.3).  A 2-D [R, K2] apply tile with a broadcast scale vector is
    NOT an option: the masked 2-D store scalarises it to 27-46 ms, and a
    2-D "mask x value" select is worse still (34-665 ms).
  * the forward's max is ONE scalar for the whole call (a flat pass, 1.1 ms),
    not a per-column max.  The shift cancels between numerator and
    denominator, so a shared shift is exact; it only has to keep the sums
    from underflowing, and the host checks the resulting z instead of a
    per-column spread: any z <= 1e-30 (or NaN) falls back to the column walk.
  * one program per outer index for the reductions, and one program per
    (outer, NCH*BLOCK chunk) for the apply: the per-program fixed cost is
    ~7 us, so 2000 single-chunk programs would cost more than the data.

  * wave139 REPLACES the strided reduction tile: a strided row (element
    (c,r) at c + r*K) is at most a 28-byte load whatever the tile shape, so the
    masked tile reads at 2.4-3.2 GB/s and widening/unmasking/orienting it does
    not help (unmasked [R,K2] 1.2, [K2,R] 1.7, a [K2,H,64] one-hot mask matrix
    0.23 GB/s).  The flat stream instead loads _RED_LANES=128 contiguous lanes
    with a step that is a multiple of K, so lane->column stays the constant
    `lanes % K` and one plain accumulate does the whole pass: 2.98 GB/s -> 7.1
    (K=7 f32, 8.9 -> 4.03 ms) and 10.4 GB/s at K=24.  LANES=128 is the
    register-resident width (256 ties, 512 drops to 3.7 GB/s, 1024 to 2.5);
    the per-column split is one K-term `tl.where`/`tl.sum` combine per program.
    Both the backward stats and the forward's sum-exp pass use it.

  * wave140: that 7.1 GB/s was never the ceiling - it is 32-BYTE ALIGNMENT of
    the step.  7.1 GB/s is exactly the K whose step (126, 504 B) is not a
    multiple of 32 B; K = 8/16/24 take step 120 (480 B = 15 x 32 B) and measure
    10.4.  A step that is a multiple of lcm(K, 32/esize) keeps the phase
    invariant and aligns every load: K=5 3.44 -> 2.35 ms, K=6 3.50 -> 2.70,
    K=7 4.11 -> 3.11, K=11 7.03 -> 5.30, K=13 8.42 -> 5.58 (1.30-1.51x).  It
    only pays where the wasted lanes stay under a third of the width (K=9's
    step 72 gives 1.02x, so it keeps the plain step) and it is applied to the
    BACKWARD stats pass only: the forward's sum-exp pass is exp-bound (0.5-0.9
    ns/elem) and gains nothing.  Meanwhile on the apply passes the additive
    `where` chain became a nested one (K-1 selects, no adds): 6-8% off the
    backward apply, where the chain is ~30% of the pass.

  * wave141: for a 16-BIT output the forward's exp is a degree-3 fit of 2^f
    (max rel 1.36e-4 = 0.28 f16 ULP), not the degree-6 fit used for f32
    (1.5e-5).  The store rounds to 4.9e-4 (f16) / 3.9e-3 (bf16) anyway, and the
    apply kernel is 12.60 -> 11.71 ms at (200,2560,24) f16.  Both the forward
    stats (sum-exp) and apply passes take it; the backward has no exp.
    FLAGGEMS_SPACEMIT_SMNX=0 restores degree 6 everywhere (A/B).  The apply
    chunk also goes to 32768 for 16-bit when nc_k still fills it
    (fill >= 0.85: K=23/24/25), which is another 9-15% off the apply.

Gates: inner in 5..31 minus (2, 3, 4, 8, 16), numel >= 65536, n_cols >= 8,
outer >= 2, f32/f16/bf16, contiguous.  Kill switch: FLAGGEMS_SPACEMIT_SMN=0,
and FLAGGEMS_SPACEMIT_SMNF=0 puts the strided reduction tile back (A/B only).
"""

import math
import os

import torch
import triton
import triton.language as tl

from ._dispatch import nested_dispatch
from .fastmath import exp_fast, exp_fast_lo

_KILL = "FLAGGEMS_SPACEMIT_SMN"
_KILL_FLAT = "FLAGGEMS_SPACEMIT_SMNF"
_KILL_W140 = "FLAGGEMS_SPACEMIT_SMNW"
_KILL_EXPLO = "FLAGGEMS_SPACEMIT_SMNX"
_KILL_BLK = "FLAGGEMS_SPACEMIT_SMBK"
_MIN_N = 1 << 16
_KS = frozenset(range(5, 32)) - {8, 16}
_MAX_BLOCK = 1024
_MAX_NP = 16
_RED_R = 32       # rows per strided tile (fallback)
_RED_LANES = 128  # lanes per flat reduction load: 128 is the register-resident width
_Z_FLOOR = 1e-30  # a column sum below this (or NaN) falls back

_CLS = {}


def smn_enabled() -> bool:
    return os.environ.get(_KILL, "1") != "0"


def smnf_enabled() -> bool:
    return os.environ.get(_KILL_FLAT, "1") != "0"


def smnw_enabled() -> bool:
    """wave140 switches (aligned backward step + nested apply chain)."""
    return os.environ.get(_KILL_W140, "1") != "0"


def _nest_flag() -> int:
    return 1 if smnw_enabled() else 0


def _exp_deg(dtype) -> int:
    """wave141: the forward's exp degree, keyed on the OUTPUT dtype.

    16-bit outputs round the result to 4.9e-4 (f16) / 3.9e-3 (bf16) relative,
    so the degree-3 fit (1.36e-4) is below the store's rounding; f32 keeps the
    degree-6 exp_fast.  FLAGGEMS_SPACEMIT_SMNX=0 turns this off (A/B),
    FLAGGEMS_SPACEMIT_EXPLO=4 selects the degree-4 fit.
    """
    if os.environ.get(_KILL_EXPLO, "1") == "0":
        return 6
    if dtype in (torch.float16, torch.bfloat16):
        return int(os.environ.get("FLAGGEMS_SPACEMIT_EXPLO", "3"))
    return 6


def _red_step(k):
    """Largest multiple of k below _RED_LANES: the flat reduction's stride.

    Every load then starts on a multiple of k, so the lane -> column map is the
    constant arange(_RED_LANES) % k and only the final combine splits columns.
    """
    return (_RED_LANES // k) * k


def _red_step_aligned(k, esize):
    """The step for the backward stats pass: as `_red_step`, but 32-B aligned.

    wave140: a load only vectorises across its whole width when it starts on a
    32-byte boundary, and the plain step is a multiple of 8 elements only when
    8 | k (k = 8, 16, 24, 40 ...).  Those K measure 10.4 GB/s on the stats
    stream while K = 5/6/7/11/13/17 sit at 6.0-7.3.  A step that is a multiple
    of lcm(k, 32/esize) keeps the phase invariant AND the alignment: K=5
    3.44 -> 2.35 ms, K=6 3.50 -> 2.70, K=7 4.11 -> 3.11, K=11 7.03 -> 5.30,
    K=13 8.42 -> 5.58.  Below 88 lanes the wasted tail lanes cost more than the
    alignment gains (K=9: 72 gives 1.02x), so keep the plain step there.
    The forward's sum-exp pass stays on the plain step: it is exp-bound and
    gains nothing (K=9/11 lose 5-30% to the extra waste).
    """
    align = 32 // esize
    l = k * align // math.gcd(k, align)
    s = (_RED_LANES // l) * l
    return s if s >= 88 else _red_step(k)


def _inner_of(shape, dim):
    inner = 1
    for s in shape[dim + 1:]:
        inner *= s
    return inner


def _smn_geom(inp, dim):
    d = dim % inp.ndim
    n_cols = inp.shape[d]
    k = _inner_of(inp.shape, d)
    outer = inp.numel() // (n_cols * k)
    return outer, n_cols, k


def _smn_common_ok(inp, dim) -> bool:
    if not smn_enabled() or inp.ndim < 2 or not inp.is_contiguous():
        return False
    if inp.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return False
    if _inner_of(inp.shape, dim % inp.ndim) not in _KS:
        return False
    outer, n_cols, k = _smn_geom(inp, dim)
    if n_cols < 8 or outer < 2 or inp.numel() < _MIN_N:
        return False
    return True


def _cls_table(k, block, dev):
    key = (k, block, str(dev))
    t = _CLS.get(key)
    if t is None:
        s = torch.arange(k, dtype=torch.int32).view(k, 1)
        i = torch.arange(block, dtype=torch.int32).view(1, block)
        # int16, not int8: the widening load (`.to(tl.int32)`) costs more than
        # the doubled table bytes - 26.2 -> 17.3 ms at K=24, BLOCK 8192.
        t = ((i + s) % k).to(torch.int16).contiguous().to(dev)
        _CLS[key] = t
    return t


def _apply_block(nc_k, esize=4):
    """One chunk per program; the table row costs BLOCK*2 bytes per chunk.

    wave136: 16384 above nc_k 8192, 8192 below.  wave141: for 16-bit data a
    32768 chunk also wins while it still fills the slab - fill =
    nc_k / (ceil(nc_k/32768) * 32768) >= 0.85 - measured on K=23/24/25
    (nc_k 58880/61440/64000), both directions and both 16-bit dtypes, 9-15%
    off the apply.  K=9/13/17/31 tie or lose (K=9 at 1 chunk of 23040 is 2.4x
    slower), and f32 always prefers 16384 (K=24: 14.35 vs 18.08).
    """
    if nc_k <= 8192:
        return 8192
    if esize == 2 and os.environ.get(_KILL_BLK, "1") != "0":
        nch = -(-nc_k // 32768)
        if nc_k / (nch * 32768) >= 0.85:
            return 32768
    return 16384


@triton.jit
def _smn_max(X, MB, N, BLOCK: tl.constexpr, NP: tl.constexpr):
    """One scalar maximum for the whole call (shift only has to avoid underflow)."""
    pid = tl.program_id(0)
    lanes = tl.arange(0, BLOCK)
    acc = tl.full([BLOCK], float("-inf"), tl.float32)
    for off in range(pid * BLOCK, N, NP * BLOCK):
        idx = off + lanes
        v = tl.load(X + idx, mask=idx < N, other=float("-inf")).to(tl.float32)
        acc = tl.maximum(acc, v)
    tl.store(MB + pid, tl.max(acc, axis=0))


@triton.jit
def _smn_red_flat(X, G, SB, NC, M0, K: tl.constexpr, K2: tl.constexpr,
                  LANES: tl.constexpr, STEP: tl.constexpr, MODE: tl.constexpr,
                  DEG: tl.constexpr):
    """Column statistics as a flat 1-D stream over the (NC, K) slab.

    Element index o+u of a contiguous slab sits in column (o+u) % K.  With STEP
    a multiple of K every load starts on a phase boundary, so one contiguous
    accumulate carries the constant pattern lanes % K and only the final
    combine splits by column; at most K-1 of LANES lanes are waste.  The strided
    [K2,R] tile this replaces issues 7 useful lanes out of 16 and reads at
    2.4-3.2 GB/s; this runs at 7.1 GB/s f32 and 10.4 GB/s at K=24.

    MODE 0 = sum y*g (softmax backward), MODE 1 = sum exp(x - M0) (log_softmax
    forward).  No log in here: see _sbs_fwd_lsm_lse for why a log poisons a
    vector kernel on this backend.
    """
    pid = tl.program_id(0)
    base = pid * NC * K
    total = NC * K
    lanes = tl.arange(0, LANES)
    acc = tl.zeros([LANES], tl.float32)
    nmain = total - total % STEP
    for o in range(0, nmain, STEP):
        i = o + lanes
        v = tl.load(X + base + i).to(tl.float32)
        if MODE == 0:
            acc += v * tl.load(G + base + i).to(tl.float32)
        else:
            if DEG == 6:
                acc += exp_fast(v - M0, 1)
            else:
                acc += exp_fast_lo(v - M0, DEG)
    if nmain < total:
        i = nmain + lanes
        mk = i < total
        v = tl.load(X + base + i, mask=mk, other=0.0).to(tl.float32)
        if MODE == 0:
            acc += v * tl.load(G + base + i, mask=mk, other=0.0).to(tl.float32)
        else:
            if DEG == 6:
                acc += exp_fast(tl.where(mk, v - M0, -30.0), 1)
            else:
                acc += exp_fast_lo(tl.where(mk, v - M0, -30.0), DEG)
    cls = lanes % K
    cc = tl.arange(0, K2)
    s = tl.zeros([K2], tl.float32)
    for c in tl.static_range(K):
        s += tl.where(cc == c,
                      tl.sum(tl.where((cls == c) & (lanes < STEP), acc, 0.0), axis=0),
                      0.0)
    tl.store(SB + pid * K2 + cc, s)


@triton.jit
def _smn_fwd_sum(X, ZB, NC, M0, K: tl.constexpr, K2: tl.constexpr, R: tl.constexpr,
                 RK: tl.constexpr, DEG: tl.constexpr):
    """z[c] = sum over rows of exp(x - M0), one program per outer index.

    RK picks the tile orientation: [R, K2] (each tile row is one contiguous
    K-element run) wins at K2 >= 32 (23.1 vs 31.4 ms at K=24), [K2, R] wins
    below that (K=5 6.9 vs 9.3).  DEG: wave141 exp degree (3 for 16-bit out).
    """
    pid = tl.program_id(0)
    base = pid * NC * K
    cc = tl.arange(0, K2)
    rows = tl.arange(0, R)
    nfull = NC - NC % R
    if RK:
        acc = tl.zeros([R, K2], tl.float32)
        for r0 in range(0, nfull, R):
            off = (r0 + rows)[:, None] * K + cc[None, :]
            v = tl.load(X + base + off, mask=cc[None, :] < K,
                        other=float("-inf")).to(tl.float32)
            if DEG == 6:
                acc += exp_fast(v - M0, 1)
            else:
                acc += exp_fast_lo(v - M0, DEG)
        if nfull < NC:
            rt = nfull + rows
            mk = (cc[None, :] < K) & (rt[:, None] < NC)
            off = rt[:, None] * K + cc[None, :]
            v = tl.load(X + base + off, mask=mk, other=float("-inf")).to(tl.float32)
            if DEG == 6:
                acc += exp_fast(v - M0, 1)
            else:
                acc += exp_fast_lo(v - M0, DEG)
        tl.store(ZB + pid * K2 + cc, tl.sum(acc, axis=0))
    else:
        acc = tl.zeros([K2, R], tl.float32)
        for r0 in range(0, nfull, R):
            off = cc[:, None] + (r0 + rows)[None, :] * K
            v = tl.load(X + base + off, mask=cc[:, None] < K,
                        other=float("-inf")).to(tl.float32)
            if DEG == 6:
                acc += exp_fast(v - M0, 1)
            else:
                acc += exp_fast_lo(v - M0, DEG)
        if nfull < NC:
            rt = nfull + rows
            mk = (cc[:, None] < K) & (rt[None, :] < NC)
            off = cc[:, None] + rt[None, :] * K
            v = tl.load(X + base + off, mask=mk, other=float("-inf")).to(tl.float32)
            if DEG == 6:
                acc += exp_fast(v - M0, 1)
            else:
                acc += exp_fast_lo(v - M0, DEG)
        tl.store(ZB + pid * K2 + cc, tl.sum(acc, axis=1))


@triton.jit
def _smn_bwd_stats(O, G, SB, NC, K: tl.constexpr, K2: tl.constexpr, R: tl.constexpr,
                   RK: tl.constexpr):
    """s[c] = sum over rows of y*g, one program per outer index."""
    pid = tl.program_id(0)
    base = pid * NC * K
    cc = tl.arange(0, K2)
    rows = tl.arange(0, R)
    nfull = NC - NC % R
    if RK:
        acc = tl.zeros([R, K2], tl.float32)
        for r0 in range(0, nfull, R):
            off = (r0 + rows)[:, None] * K + cc[None, :]
            mk = cc[None, :] < K
            v = tl.load(O + base + off, mask=mk, other=0.0).to(tl.float32)
            v *= tl.load(G + base + off, mask=mk, other=0.0).to(tl.float32)
            acc += v
        if nfull < NC:
            rt = nfull + rows
            mk = (cc[None, :] < K) & (rt[:, None] < NC)
            off = rt[:, None] * K + cc[None, :]
            v = tl.load(O + base + off, mask=mk, other=0.0).to(tl.float32)
            v *= tl.load(G + base + off, mask=mk, other=0.0).to(tl.float32)
            acc += v
        tl.store(SB + pid * K2 + cc, tl.sum(acc, axis=0))
    else:
        acc = tl.zeros([K2, R], tl.float32)
        for r0 in range(0, nfull, R):
            off = cc[:, None] + (r0 + rows)[None, :] * K
            mk = cc[:, None] < K
            v = tl.load(O + base + off, mask=mk, other=0.0).to(tl.float32)
            v *= tl.load(G + base + off, mask=mk, other=0.0).to(tl.float32)
            acc += v
        if nfull < NC:
            rt = nfull + rows
            mk = (cc[:, None] < K) & (rt[None, :] < NC)
            off = cc[:, None] + rt[None, :] * K
            v = tl.load(O + base + off, mask=mk, other=0.0).to(tl.float32)
            v *= tl.load(G + base + off, mask=mk, other=0.0).to(tl.float32)
            acc += v
        tl.store(SB + pid * K2 + cc, tl.sum(acc, axis=1))


@triton.jit
def _smn_apply_fwd(Y, X, CLS, ZB, NC, M0, K: tl.constexpr, K2: tl.constexpr,
                   BLOCK: tl.constexpr, NEST: tl.constexpr, DEG: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    base = pid_m * NC * K
    total = NC * K
    lanes = tl.arange(0, BLOCK)
    idx = pid_c * BLOCK + lanes
    mk = idx < total
    cls = tl.load(CLS + ((pid_c * BLOCK) % K) * BLOCK + lanes).to(tl.int32)
    if NEST:
        # wave140: nested, not additive - K-1 selects and no adds.  The
        # additive chain pays K extra adds per lane; on the backward apply the
        # chain is ~30% of the pass and this takes 6-8% off it (14.86 -> 13.75
        # ms at K=24).
        s = tl.full([BLOCK], 1.0 / tl.load(ZB + pid_m * K2), tl.float32)
        for c in tl.static_range(1, K):
            s = tl.where(cls == c, 1.0 / tl.load(ZB + pid_m * K2 + c), s)
    else:
        s = tl.zeros([BLOCK], tl.float32)
        for c in tl.static_range(K):
            s += tl.where(cls == c, 1.0 / tl.load(ZB + pid_m * K2 + c), 0.0)
    v = tl.load(X + base + idx, mask=mk, other=0.0).to(tl.float32)
    if DEG == 6:
        e = exp_fast(v - M0, 1)
    else:
        e = exp_fast_lo(v - M0, DEG)
    tl.store(Y + base + idx, (e * s).to(Y.dtype.element_ty), mask=mk)


@triton.jit
def _smn_apply_bwd(D, O, G, CLS, SB, NC, K: tl.constexpr, K2: tl.constexpr,
                   BLOCK: tl.constexpr, NEST: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    base = pid_m * NC * K
    total = NC * K
    lanes = tl.arange(0, BLOCK)
    idx = pid_c * BLOCK + lanes
    mk = idx < total
    cls = tl.load(CLS + ((pid_c * BLOCK) % K) * BLOCK + lanes).to(tl.int32)
    if NEST:
        sc = tl.full([BLOCK], tl.load(SB + pid_m * K2), tl.float32)
        for c in tl.static_range(1, K):
            sc = tl.where(cls == c, tl.load(SB + pid_m * K2 + c), sc)
    else:
        sc = tl.zeros([BLOCK], tl.float32)
        for c in tl.static_range(K):
            sc += tl.where(cls == c, tl.load(SB + pid_m * K2 + c), 0.0)
    o = tl.load(O + base + idx, mask=mk, other=0.0).to(tl.float32)
    g = tl.load(G + base + idx, mask=mk, other=0.0).to(tl.float32)
    tl.store(D + base + idx, (o * (g - sc)).to(D.dtype.element_ty), mask=mk)


def _apply_grid(nc_k, block):
    return triton.cdiv(nc_k, block)


def smn_forward(inp, out, dim):
    """Return `out` (softmax over a short non-pow2 middle axis) or None."""
    if not _smn_common_ok(inp, dim):
        return None
    if out.dtype != inp.dtype or not out.is_contiguous():
        return None
    outer, n_cols, k = _smn_geom(inp, dim)
    k2 = 1 << (k - 1).bit_length()
    dev = inp.device
    blk = _apply_block(n_cols * k, inp.element_size())
    deg = _exp_deg(out.dtype)
    mb = torch.empty((_MAX_NP,), dtype=torch.float32, device=dev)
    zb = torch.empty((outer, k2), dtype=torch.float32, device=dev)
    cls = _cls_table(k, blk, dev)
    with nested_dispatch(inp.numel()):
        _smn_max[(_MAX_NP,)](inp, mb, inp.numel(), BLOCK=_MAX_BLOCK, NP=_MAX_NP)
    top = float(mb.max().item())
    with nested_dispatch(inp.numel()):
        if smnf_enabled() and n_cols * k >= 4 * _red_step(k):
            _smn_red_flat[(outer,)](inp, inp, zb, n_cols, top, k, k2,
                                    LANES=_RED_LANES, STEP=_red_step(k), MODE=1,
                                    DEG=deg)
        else:
            _smn_fwd_sum[(outer,)](inp, zb, n_cols, top, k, k2, R=_RED_R,
                                   RK=k2 >= 32, DEG=deg)
    # numpy, not a gemmed reduction: `zb[:, :k].min()` is a STRIDED slice and
    # under use_gems() it reads the wrong elements (probe: true min 5.000346,
    # gemmed strided min 5.005395; on zb it returned 0.0 against a real 24.4),
    # which silently declined this whole forward and left the 162 ms column
    # walk in place.  wave139.
    zmin = float(zb[:, :k].numpy().min())
    if not (zmin > _Z_FLOOR):  # also rejects NaN
        return None
    with nested_dispatch(inp.numel()):
        _smn_apply_fwd[(outer, _apply_grid(n_cols * k, blk))](
            out, inp, cls, zb, n_cols, top, k, k2, BLOCK=blk, NEST=_nest_flag(),
            DEG=deg)
    return out


def smn_backward(grad_output, output, dim, input_dtype, grad_input=None):
    """Return dx for softmax over a short non-pow2 middle axis, or None."""
    if not _smn_common_ok(output, dim):
        return None
    if grad_output.shape != output.shape or grad_output.dtype != output.dtype:
        return None
    if input_dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return None
    g = grad_output.contiguous()
    outer, n_cols, k = _smn_geom(output, dim)
    k2 = 1 << (k - 1).bit_length()
    dev = output.device
    blk = _apply_block(n_cols * k, output.element_size())
    if grad_input is None:
        dx = torch.empty_like(output, dtype=input_dtype)
    else:
        if not grad_input.is_contiguous():
            return None
        dx = grad_input
    sb = torch.empty((outer, k2), dtype=torch.float32, device=dev)
    cls = _cls_table(k, blk, dev)
    # wave140: the backward stats pass takes the 32-B-aligned step (see
    # _red_step_aligned); the forward's sum-exp pass is exp-bound and keeps the
    # plain step.
    step_b = _red_step_aligned(k, output.element_size()) if smnw_enabled() \
        else _red_step(k)
    with nested_dispatch(output.numel()):
        if smnf_enabled() and n_cols * k >= 4 * step_b:
            _smn_red_flat[(outer,)](output, g, sb, n_cols, 0.0, k, k2,
                                    LANES=_RED_LANES, STEP=step_b, MODE=0,
                                    DEG=6)
        else:
            _smn_bwd_stats[(outer,)](output, g, sb, n_cols, k, k2, R=_RED_R,
                                     RK=k2 >= 32)
        _smn_apply_bwd[(outer, _apply_grid(n_cols * k, blk))](
            dx, output, g, cls, sb, n_cols, k, k2, BLOCK=blk, NEST=_nest_flag())
    return dx
