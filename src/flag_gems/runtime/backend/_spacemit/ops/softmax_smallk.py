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

"""wave134: softmax family over a POWER-OF-TWO short middle axis, as a 1-D stream.

Same problem as softmax_small3 (wave133): the 2-D column walk behind
`_softmax_nonlast` runs a masked 2-D load per column and this backend
scalarises it, so (200, 2560, K) dim=1 costs 155 ms for K = 3/4/8/16 - the
element count does not matter.  wave133 solved K == 3 with three lane-mask
accumulators; that needs one named accumulator per column, so it does not
scale to K = 4/8/16 without a block of hand-written kernels.

For a pow2 K there is a cleaner split, all measured on this board:

  * a contiguous 1-D chunk of BLOCK elements covers exactly BLOCK/K rows of the
    slab, so `tl.reshape(v, [R, K])` (row-major, R = BLOCK//K) is a pure view:
    tile column c is slab column c.  One [R, K] accumulator then does the whole
    per-column reduction and `tl.sum/tl.max(acc, axis=0)` yields the K scalars.
    Cost at K=4: 3.55 ms vs 5.85 ms for four lane-mask accumulators, and it is
    the same code for every K.
  * the apply pass must NOT do its per-column select inside a runtime loop: the
    select-derived vector inside `for` costs 35.7 ms against 3.5 ms in
    straight-line code (the wave133 finding, confirmed here).  It is written as
    `exp(reshape(v) - M) * inv[None, :]` with a few chunks unrolled per program.
  * one chunk per program is poison for a different reason: the fixed per-program
    cost is ~7 us, so 2000 single-chunk programs take 15 ms while 400 programs of
    three chunks take 3.5 ms for the same bytes.  Hence NCH = 3, BLOCK = 2048.
  * a gather of the K scalars by lane class (`tl.load(SB + m*K + lanes%K)`) is
    scalarised: 19 ms at K=4, 33 ms at K=8.  Never use it here.

Numerical guard: one scalar shift per call (mathematically identical to a
per-column shift - same shift in numerator and denominator).  The host checks
the spread of the per-column maxima after the max kernel and falls back to the
column walk when a column could underflow, so speed never costs accuracy.

Layout:
  forward:  _smk_fwd_max    one program per outer (loops, [R,K] max tile)
            host: M = max, spread check
            _smk_fwd_sum    one program per outer (loops, [R,K] sum tile)
            _smk_fwd_apply  NCH chunks per program (rescale, no loop)
  backward: _smk_bwd_stats  one program per outer (loops, [R,K] dot tile)
            _smk_bwd_apply  NCH chunks per program (dx = y * (g - s[col]))

Gates: inner in (2, 4, 8, 16), numel >= 65536, n_cols >= 8, f32/f16/bf16,
contiguous.  Kill switch: FLAGGEMS_SPACEMIT_SMK=0.
"""

import os

import torch
import triton
import triton.language as tl

from ._dispatch import nested_dispatch
from .fastmath import exp_fast, exp_fast_lo
from .softmax_smalln import _exp_deg  # wave141: shared 16-bit exp degree

_KILL = "FLAGGEMS_SPACEMIT_SMK"
_MIN_N = 1 << 16
_KS = (2, 4, 8, 16)
_LOOP_BLOCK = 256    # one program per outer index, loops over the slab
_APPLY_BLOCK = 2048  # apply/stat-apply: NCH chunks of this per program
_APPLY_NCH = 3


def _apply_cfg(k, nc_k, dtype=None):
    """wave136: chunk size per inner length.  K >= 4 wants 4 chunks of 4096
    (K=4 fwd 7.58 -> 6.87 / bwd 5.03 -> 4.12; K=16 20.8 -> 17.9 / 14.6 -> 12.1;
    (512,4096,8) 45.9 -> 34.5 / 32.7 -> 22.9); K=2 keeps 2048x3 (4.66 vs 5.94).
    BLOCK 16384 is a loss here (22.9 ms at K=2) - the reshape is [BLOCK//K, K].
    The chunk count is clamped to what the slab needs: at (64,1024,4) the slab is
    one 4096 block per outer, and asking for 4 chunks made three of them fully
    masked (2.02 vs 1.63 ms).

    wave142 (correctness): a 16-bit apply kernel compiled with BLOCK=4096 goes
    silently wrong on its *second* launch in a process - the first
    `stream_threads` programs (rows 0..7 at outer=200, all rows at outer=4)
    compute from a garbage shift vector, then the third launch onwards is clean
    again.  Reproduced on f16 and bf16 at K=4/8/16 for both the forward and the
    backward apply, with and without the stats kernel in between, and with a
    numpy read straight after the launch (so it is real memory, not a lazy read).
    BLOCK=2048 and BLOCK=8192 are clean in the same harness, and f32 at 4096 is
    clean too.  The 16-bit rule below is BLOCK 2048 (K=4) or 8192 (K>=8) with
    NCH = cdiv(nc_k, BLOCK) - one program per outer slab where it fits; measured
    on the public entries (interleaved best-of-5, ms, fwd/bwd): (200,2560,4)
    5.98/3.22 -> 5.33/2.95, (200,2560,8) 10.19/5.43 -> 9.21/4.62, (200,2560,16)
    15.29/8.90 -> 11.99/7.09, (512,4096,8) 29.20/16.70 -> 26.89/14.80; the one
    measured loss is a small slab, (16,1024,16) 1.45/0.57 -> 1.53/0.60.
    `FLAGGEMS_SPACEMIT_SMK4096=1` restores the old block for A/B.

    wave143 (K=2 and the same silent-miscompile family): K=2 was still on the
    wave134 2048x3 chunking, which leaves 2..16 programs per slab once nc_k
    grows.  One program per outer slab - 2048 x cdiv(nc_k, 2048) - measured on
    the public entries (interleaved best-of-5, ms, fwd/bwd): (200,4096,2) f16
    6.79/3.99 -> 5.42/2.97, (200,8192,2) 9.83/5.85 -> 7.03/3.90, (200,16384,2)
    15.29/10.11 -> 9.86/5.79; bf16 the same 20-28%, small-outer shapes
    (4,8192,2) 1.24/0.47 -> 1.20/0.46.  f32 must NOT follow: BLOCK=2048 with
    NCH >= 4 compiles into the same second-launch corruption ((200,4096,2) f32
    dx 5e-8 -> 7.5e-3 on launch 2 at NCH=4, and (200,8192,2) 5.9e-3 at NCH=8),
    while f32 NCH=3 and every 16-bit variant tested stay clean.  The cap of 16
    keeps the static chunk loop bounded on wide slabs.
    `FLAGGEMS_SPACEMIT_SMK2=0` restores the 2048x3 K=2 chunk.

    wave145 (f32 K=2, the wave143 19-24%): BLOCK 4096 is clean for f32 while
    2048 with NCH >= 4 is not, so K=2 f32 takes 4096 x min(4, cdiv(nc_k, 4096))
    - one program per outer slab up to a 4-chunk cap.  Public entries
    (interleaved best-of-5, ms, fwd/bwd): (200,4096,2) 7.13/4.40 -> 6.10/3.38,
    (200,8192,2) 10.45/7.27 -> 8.33/5.78, (200,16384,2) 18.64/12.86 ->
    14.33/9.90 (-14%/-23%, -20%/-20%, -23%/-23%); errors bit-identical to the
    2048 x 3 route.  Stress: 3 fresh processes x 6 launches through the public
    entry are clean on (200,4096,2), (512,4096,2), (200,8192,2), (200,16384,2),
    (4,8192,2); nc_k < 8192 keeps 2048 x 3.
    Fusing stats+apply into ONE launch was measured as the structural
    alternative and rejected: it removes the second-launch hazard by
    construction (no kernel reads a shift vector another launch wrote) and is
    correct in 3/3 fresh processes, but one program per outer is 2.2x slower on
    16-bit ((200,8192,2) f16 bwd 3.74 -> 8.4 ms) and only flat on f32, because
    the apply pass loses the 8x program parallelism the chunked grid provides.
    `FLAGGEMS_SPACEMIT_SMK2F=0` restores 2048 x 3 for K=2 f32.

    wave144 (mechanism, measured): the corruption is neither a launch-count
    rule nor a missing kernel-to-kernel dependency.  A launch is synchronous
    ((200,8192,2) f16 stats launch 2.0 ms, the readback right after 0.03 ms),
    and the same call sequence is wrong in 3 of 3 fresh processes but correct
    in 3 of 3 as soon as ANY extra work sits in the apply's path - a Python
    closure around the launch that touches no data, a 1 ms sleep, a numpy read
    of sb, or an unrelated triton launch all hide it.  The nested dispatch and
    the safe (SPINE_TRITON_FORCE_NESTED_DISPATCH_1D=0) path are both affected.
    The kernel therefore reads a slot whose content is left over from the
    previous launch (host stack or runtime scratch) and the outcome depends on
    the exact launch sequence, which is why one harness reports clean and
    production fails.  Consequence: a config counts as safe only after 3 fresh
    processes x 6 launches through the real public entry, repeated after any
    edit in this file; f32 K=2 therefore stays on 2048 x 3.
    """
    if k == 2 and nc_k >= 8192 and dtype is not None and \
            dtype != torch.float32 and \
            os.environ.get("FLAGGEMS_SPACEMIT_SMK4096", "0") != "1" and \
            os.environ.get("FLAGGEMS_SPACEMIT_SMK2", "1") != "0":
        return 2048, min(16, triton.cdiv(nc_k, 2048))
    if k == 2 and nc_k >= 8192 and dtype == torch.float32 and \
            os.environ.get("FLAGGEMS_SPACEMIT_SMK2F", "1") != "0":
        return 4096, min(4, triton.cdiv(nc_k, 4096))
    if k < 4 or nc_k < 8192:
        return _APPLY_BLOCK, _APPLY_NCH       # unchanged wave134 behaviour
    if dtype is not None and dtype != torch.float32 and \
            os.environ.get("FLAGGEMS_SPACEMIT_SMK4096", "0") != "1":
        blk = 2048 if k == 4 else 8192
        return blk, min(8, triton.cdiv(nc_k, blk))
    return 4096, min(4, triton.cdiv(nc_k, 4096))


_MAX_SPREAD = 60.0   # shared-shift guard; f32 underflow starts near 87


def smk_enabled() -> bool:
    return os.environ.get(_KILL, "1") != "0"


def _inner_of(shape, dim):
    inner = 1
    for s in shape[dim + 1:]:
        inner *= s
    return inner


def _smk_geom(inp, dim):
    d = dim % inp.ndim
    n_cols = inp.shape[d]
    k = _inner_of(inp.shape, d)
    outer = inp.numel() // (n_cols * k)
    return outer, n_cols, k


def _smk_common_ok(inp, dim) -> bool:
    if not smk_enabled() or inp.ndim < 2 or not inp.is_contiguous():
        return False
    if inp.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return False
    if _inner_of(inp.shape, dim % inp.ndim) not in _KS:
        return False
    outer, n_cols, k = _smk_geom(inp, dim)
    if n_cols < 8 or inp.numel() < _MIN_N:
        return False
    return True


@triton.jit
def _smk_fwd_max(X, MB, N, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    R: tl.constexpr = BLOCK // K
    base = pid * N * K
    total = N * K
    lanes = tl.arange(0, BLOCK)
    acc = tl.full([R, K], float("-inf"), dtype=tl.float32)
    for off in range(0, total, BLOCK):
        idx = off + lanes
        mk = idx < total
        v = tl.load(X + base + idx, mask=mk, other=float("-inf")).to(tl.float32)
        acc = tl.maximum(acc, tl.reshape(v, [R, K]))
    tl.store(MB + pid * K + tl.arange(0, K), tl.max(acc, axis=0))


@triton.jit
def _smk_fwd_sum(X, SB, M0, N, K: tl.constexpr, BLOCK: tl.constexpr,
                 DEG: tl.constexpr):
    """z[c] = sum over column c of exp(x - M0); M0 is one scalar per launch."""
    pid = tl.program_id(0)
    R: tl.constexpr = BLOCK // K
    base = pid * N * K
    total = N * K
    lanes = tl.arange(0, BLOCK)
    acc = tl.zeros([R, K], dtype=tl.float32)
    for off in range(0, total, BLOCK):
        idx = off + lanes
        mk = idx < total
        v = tl.load(X + base + idx, mask=mk, other=float("-inf")).to(tl.float32)
        if DEG == 6:
            acc += tl.reshape(exp_fast(v - M0, 1), [R, K])
        else:
            acc += tl.reshape(exp_fast_lo(v - M0, DEG), [R, K])
    tl.store(SB + pid * K + tl.arange(0, K), tl.sum(acc, axis=0))


@triton.jit
def _smk_fwd_apply(Y, X, SB, M0, N, K: tl.constexpr, BLOCK: tl.constexpr,
                   NCH: tl.constexpr, DEG: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    R: tl.constexpr = BLOCK // K
    base = pid_m * N * K
    total = N * K
    lanes = tl.arange(0, BLOCK)
    inv = 1.0 / tl.load(SB + pid_m * K + tl.arange(0, K))
    start = pid_c * NCH * BLOCK
    for j in tl.static_range(NCH):
        idx = start + j * BLOCK + lanes
        mk = idx < total
        v = tl.load(X + base + idx, mask=mk, other=0.0).to(tl.float32)
        if DEG == 6:
            e = exp_fast(tl.reshape(v, [R, K]) - M0, 1)
        else:
            e = exp_fast_lo(tl.reshape(v, [R, K]) - M0, DEG)
        t = e * inv[None, :]
        tl.store(Y + base + idx, tl.reshape(t, [BLOCK]).to(Y.dtype.element_ty), mask=mk)


@triton.jit
def _smk_bwd_stats(O, G, SB, N, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    R: tl.constexpr = BLOCK // K
    base = pid * N * K
    total = N * K
    lanes = tl.arange(0, BLOCK)
    acc = tl.zeros([R, K], dtype=tl.float32)
    for off in range(0, total, BLOCK):
        idx = off + lanes
        mk = idx < total
        v = tl.load(O + base + idx, mask=mk, other=0.0).to(tl.float32) * tl.load(
            G + base + idx, mask=mk, other=0.0
        ).to(tl.float32)
        acc += tl.reshape(v, [R, K])
    tl.store(SB + pid * K + tl.arange(0, K), tl.sum(acc, axis=0))


@triton.jit
def _smk_bwd_apply(D, O, G, SB, N, K: tl.constexpr, BLOCK: tl.constexpr, NCH: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    R: tl.constexpr = BLOCK // K
    base = pid_m * N * K
    total = N * K
    lanes = tl.arange(0, BLOCK)
    sc = tl.load(SB + pid_m * K + tl.arange(0, K))
    start = pid_c * NCH * BLOCK
    for j in tl.static_range(NCH):
        idx = start + j * BLOCK + lanes
        mk = idx < total
        o = tl.load(O + base + idx, mask=mk, other=0.0).to(tl.float32)
        g = tl.load(G + base + idx, mask=mk, other=0.0).to(tl.float32)
        t = tl.reshape(o, [R, K]) * (tl.reshape(g, [R, K]) - sc[None, :])
        tl.store(D + base + idx, tl.reshape(t, [BLOCK]).to(D.dtype.element_ty), mask=mk)


def smk_forward(inp, out, dim):
    """Return `out` (softmax over a pow2 short middle axis) or None."""
    if not _smk_common_ok(inp, dim):
        return None
    if out.dtype != inp.dtype or not out.is_contiguous():
        return None
    outer, n_cols, k = _smk_geom(inp, dim)
    blk, nch0 = _apply_cfg(k, n_cols * k, inp.dtype)
    nch = triton.cdiv(n_cols * k, nch0 * blk)
    dev = inp.device
    mb = torch.empty((outer, k), dtype=torch.float32, device=dev)
    sb = torch.empty((outer, k), dtype=torch.float32, device=dev)
    deg = _exp_deg(out.dtype)
    with nested_dispatch(inp.numel()):
        _smk_fwd_max[(outer,)](inp, mb, n_cols, k, BLOCK=_LOOP_BLOCK)
    top = float(mb.max().item())
    spread = top - float(mb.min().item())
    if not (spread <= _MAX_SPREAD):  # also rejects NaN
        return None
    with nested_dispatch(inp.numel()):
        _smk_fwd_sum[(outer,)](inp, sb, top, n_cols, k, BLOCK=_LOOP_BLOCK, DEG=deg)
        _smk_fwd_apply[(outer, nch)](out, inp, sb, top, n_cols, k,
                                     BLOCK=blk, NCH=nch0, DEG=deg)
    return out


def smk_backward(grad_output, output, dim, input_dtype, grad_input=None):
    """Return dx for softmax over a pow2 short middle axis, or None."""
    if not _smk_common_ok(output, dim):
        return None
    if grad_output.shape != output.shape or grad_output.dtype != output.dtype:
        return None
    if input_dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return None
    g = grad_output.contiguous()
    outer, n_cols, k = _smk_geom(output, dim)
    blk, nch0 = _apply_cfg(k, n_cols * k, output.dtype)
    nch = triton.cdiv(n_cols * k, nch0 * blk)
    dev = output.device
    if grad_input is None:
        dx = torch.empty_like(output, dtype=input_dtype)
    else:
        if not grad_input.is_contiguous():
            return None
        dx = grad_input
    sb = torch.empty((outer, k), dtype=torch.float32, device=dev)
    with nested_dispatch(output.numel()):
        _smk_bwd_stats[(outer,)](output, g, sb, n_cols, k, BLOCK=_LOOP_BLOCK)
        _smk_bwd_apply[(outer, nch)](dx, output, g, sb, n_cols, k,
                                     BLOCK=blk, NCH=nch0)
    return dx
