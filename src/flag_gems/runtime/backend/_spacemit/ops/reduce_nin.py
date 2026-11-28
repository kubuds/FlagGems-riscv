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

"""wave147/148/149: copy-free amax / amin / norm over a non-inner axis.

The generic route for a non-last reduce calls dim_compress() first: permute +
contiguous, which under use_gems() runs on this backend's copy kernel at
43 MB/s (wave145/146 measured the same copy for mean and var). The copy alone
then costs more than the whole eager op - (64,1024,1024) f32 dim=1 amax is
2551 ms against eager 157, and (2,512,4096) f32 dim=1 (4 MB!) is 6956 ms
against 6.0.

These kernels read the original layout: one program per (row block, TK column
block), N strided loads of TK contiguous elements, f32 accumulator. TK divides
K on the unmasked kernel; the masked variant masks the tail (K without a
128-wide divisor, e.g. 1000 or 999).

Coverage: contiguous f32/f16/bf16, single dim, ndim >= 2, numel >= 65536,
K >= 2. dim=0 rides the same kernel (M=1, one program per TK column block over
the outer axis). Everything else falls through to the generic implementations.

Tile selection
--------------
wave148: narrow trailing dims, K < 64: half a row per program -
(4,2048,2048,8) f32 dim=2 amax 3699.7 ms generic -> 176.2 with TK=4 (TK=8 was
450, TK=2 260); K=16 takes TK=8 (80.8 vs 114.1 at TK=4), K=24 TK=8 (37.1 vs
55.0), K=12 TK=4 (50.9 vs 71.4 at 8), K=32 TK=16 (177.1 vs 1064.6 at TK=32),
K=40 TK=8-16 (48.7/53.6 vs 90.2 at 32), K=48 TK=16 (37.3 vs 57.5 at 8), K=56
TK=8-16 (67.8/69.6 vs 93.8 at 32).  Hence narrow K uses
clamp(floor_pow2(K/2), 2, 16).

wave149: 16-bit K in [64, 128) takes TK=32, not the full row.  Full row was
172.6 ms at K=64 against 74.3 (TK=32) and 55.0 (TK=16); with the unroll below
TK=32 wins outright (31.6 bf16 / 32.4 f16 against 35.2 at TK=16).  K=96:
TK=32 28.9 vs TK=16 35.0.  K=128 keeps the full row (16.6 vs 31.5 at TK=64).
f32 K=64 keeps the full row (16.9; TK=32 75.4).

Unrolling
---------
wave149: the narrow-K loops were bound by loop overhead - one 8-32 B load per
iteration.  Loading U rows per iteration into a part accumulator is
bit-identical for max/min and strictly more accurate for the sums (two-level
accumulation).  Measured (ms, cur -> best):
(4,2048,2048,8) f32 amax 201 -> 125.5 (U=8), f16 194 -> 88.1 (U=8);
(2,2048,2048,8,4) f16 204 -> 122.8 (U=4); (2,1024,1024,36) 131.9 -> 100.0;
(1,1024,1024,64) f32 16.9 -> 11.1 (U=4), f16 172.6 -> 32.4 (TK=32, U=4);
(4,2048,2048,8) ssq 196.3 -> 113.2 (U=8).
Large tiles do not unroll: (64,1024,1024) TK=1024 f32 max 16.5 -> 74.5 at U=2
and ssq 18.7 -> 77.5; K=128 16-bit max 16.6 -> 27.4 at U=2.  So U=8 for
TK<=8, U=4 for TK<=64, and for TK>=128 U=2 only on 16-bit sums (ssq (1,1024,
512,128) f16 18.2 -> 13.7), U=1 everywhere else.

Long f32 sums
-------------
Single-pass f32 accumulation drifts past the norm contract on long axes
(6.9e-6 relative on (200,40999,3) dim=1 ord=2 against 1.3e-6).  wave149 keeps
the fast route with a two-level accumulator: the unrolled part stays f32 and
the outer accumulator is f64 when N > 4096.  (200,40999,3) 92.6 -> 77.0 ms,
error 7.4e-6 -> 3.7e-8; (64,16384,64) 19.8 -> 13.3 ms, 3.5e-6 -> 5.9e-8;
(4,65536,32) 6.2 -> 5.0 ms.  Exact ops (max/min) never need the f64 carrier.

Kill switch: FLAGGEMS_SPACEMIT_REDNIN=0; FLAGGEMS_SPACEMIT_NINU=0 forces U=1.
"""

import os

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

_FAST_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_MIN_NUMEL = 65536
_MIN_K = 2
_NARROW_K = 64
_NARROW_MAX_TK = 16
# wave149: f32 sums switch the outer accumulator to f64 above this length; the
# f32 inner part is at most U terms, so the drift stays at the rounding floor.
_ACC_OPS = ("ssq", "abssum")
_ACC64_N = 4096


def reduce_nin_enabled() -> bool:
    return os.environ.get("FLAGGEMS_SPACEMIT_REDNIN", "1") != "0"


@triton.jit
def _nin_max_kernel(X, Out, N, K, TK: tl.constexpr, U: tl.constexpr, KM: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    ks = pid_k * TK + tl.arange(0, TK)
    km = ks < K
    base = pid_m * N * K
    acc = tl.full([TK], float("-inf"), tl.float32)
    if U == 1:
        for n in range(0, N):
            if KM:
                v = tl.load(X + base + n * K + ks, mask=km, other=float("-inf")).to(tl.float32)
            else:
                v = tl.load(X + base + n * K + ks).to(tl.float32)
            acc = tl.maximum(acc, v)
    else:
        full = (N // U) * U
        for n0 in range(0, full, U):
            for j in tl.static_range(U):
                if KM:
                    v = tl.load(X + base + (n0 + j) * K + ks, mask=km, other=float("-inf")).to(tl.float32)
                else:
                    v = tl.load(X + base + (n0 + j) * K + ks).to(tl.float32)
                acc = tl.maximum(acc, v)
        for n in range(full, N):
            if KM:
                v = tl.load(X + base + n * K + ks, mask=km, other=float("-inf")).to(tl.float32)
            else:
                v = tl.load(X + base + n * K + ks).to(tl.float32)
            acc = tl.maximum(acc, v)
    if KM:
        tl.store(Out + pid_m * K + ks, acc.to(Out.dtype.element_ty), mask=km)
    else:
        tl.store(Out + pid_m * K + ks, acc.to(Out.dtype.element_ty))


@triton.jit
def _nin_min_kernel(X, Out, N, K, TK: tl.constexpr, U: tl.constexpr, KM: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    ks = pid_k * TK + tl.arange(0, TK)
    km = ks < K
    base = pid_m * N * K
    acc = tl.full([TK], float("inf"), tl.float32)
    if U == 1:
        for n in range(0, N):
            if KM:
                v = tl.load(X + base + n * K + ks, mask=km, other=float("inf")).to(tl.float32)
            else:
                v = tl.load(X + base + n * K + ks).to(tl.float32)
            acc = tl.minimum(acc, v)
    else:
        full = (N // U) * U
        for n0 in range(0, full, U):
            for j in tl.static_range(U):
                if KM:
                    v = tl.load(X + base + (n0 + j) * K + ks, mask=km, other=float("inf")).to(tl.float32)
                else:
                    v = tl.load(X + base + (n0 + j) * K + ks).to(tl.float32)
                acc = tl.minimum(acc, v)
        for n in range(full, N):
            if KM:
                v = tl.load(X + base + n * K + ks, mask=km, other=float("inf")).to(tl.float32)
            else:
                v = tl.load(X + base + n * K + ks).to(tl.float32)
            acc = tl.minimum(acc, v)
    if KM:
        tl.store(Out + pid_m * K + ks, acc.to(Out.dtype.element_ty), mask=km)
    else:
        tl.store(Out + pid_m * K + ks, acc.to(Out.dtype.element_ty))


@triton.jit
def _nin_absmax_kernel(X, Out, N, K, TK: tl.constexpr, U: tl.constexpr, KM: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    ks = pid_k * TK + tl.arange(0, TK)
    km = ks < K
    base = pid_m * N * K
    acc = tl.zeros([TK], dtype=tl.float32)
    if U == 1:
        for n in range(0, N):
            if KM:
                v = tl.load(X + base + n * K + ks, mask=km, other=0.0).to(tl.float32)
            else:
                v = tl.load(X + base + n * K + ks).to(tl.float32)
            acc = tl.maximum(acc, tl.abs(v))
    else:
        full = (N // U) * U
        for n0 in range(0, full, U):
            for j in tl.static_range(U):
                if KM:
                    v = tl.load(X + base + (n0 + j) * K + ks, mask=km, other=0.0).to(tl.float32)
                else:
                    v = tl.load(X + base + (n0 + j) * K + ks).to(tl.float32)
                acc = tl.maximum(acc, tl.abs(v))
        for n in range(full, N):
            if KM:
                v = tl.load(X + base + n * K + ks, mask=km, other=0.0).to(tl.float32)
            else:
                v = tl.load(X + base + n * K + ks).to(tl.float32)
            acc = tl.maximum(acc, tl.abs(v))
    if KM:
        tl.store(Out + pid_m * K + ks, acc.to(Out.dtype.element_ty), mask=km)
    else:
        tl.store(Out + pid_m * K + ks, acc.to(Out.dtype.element_ty))


@triton.jit
def _nin_absmin_kernel(X, Out, N, K, TK: tl.constexpr, U: tl.constexpr, KM: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    ks = pid_k * TK + tl.arange(0, TK)
    km = ks < K
    base = pid_m * N * K
    acc = tl.full([TK], float("inf"), tl.float32)
    if U == 1:
        for n in range(0, N):
            if KM:
                v = tl.load(X + base + n * K + ks, mask=km, other=float("inf")).to(tl.float32)
            else:
                v = tl.load(X + base + n * K + ks).to(tl.float32)
            acc = tl.minimum(acc, tl.abs(v))
    else:
        full = (N // U) * U
        for n0 in range(0, full, U):
            for j in tl.static_range(U):
                if KM:
                    v = tl.load(X + base + (n0 + j) * K + ks, mask=km, other=float("inf")).to(tl.float32)
                else:
                    v = tl.load(X + base + (n0 + j) * K + ks).to(tl.float32)
                acc = tl.minimum(acc, tl.abs(v))
        for n in range(full, N):
            if KM:
                v = tl.load(X + base + n * K + ks, mask=km, other=float("inf")).to(tl.float32)
            else:
                v = tl.load(X + base + n * K + ks).to(tl.float32)
            acc = tl.minimum(acc, tl.abs(v))
    if KM:
        tl.store(Out + pid_m * K + ks, acc.to(Out.dtype.element_ty), mask=km)
    else:
        tl.store(Out + pid_m * K + ks, acc.to(Out.dtype.element_ty))


@triton.jit
def _nin_ssq_kernel(X, Out, N, K, TK: tl.constexpr, U: tl.constexpr, KM: tl.constexpr, ACC64: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    ks = pid_k * TK + tl.arange(0, TK)
    km = ks < K
    base = pid_m * N * K
    if ACC64:
        acc = tl.zeros([TK], dtype=tl.float64)
    else:
        acc = tl.zeros([TK], dtype=tl.float32)
    if U == 1:
        for n in range(0, N):
            if KM:
                v = tl.load(X + base + n * K + ks, mask=km, other=0.0).to(tl.float32)
            else:
                v = tl.load(X + base + n * K + ks).to(tl.float32)
            if ACC64:
                acc += (v * v).to(tl.float64)
            else:
                acc += v * v
    else:
        full = (N // U) * U
        for n0 in range(0, full, U):
            part = tl.zeros([TK], dtype=tl.float32)
            for j in tl.static_range(U):
                if KM:
                    v = tl.load(X + base + (n0 + j) * K + ks, mask=km, other=0.0).to(tl.float32)
                else:
                    v = tl.load(X + base + (n0 + j) * K + ks).to(tl.float32)
                part += v * v
            if ACC64:
                acc += part.to(tl.float64)
            else:
                acc += part
        for n in range(full, N):
            if KM:
                v = tl.load(X + base + n * K + ks, mask=km, other=0.0).to(tl.float32)
            else:
                v = tl.load(X + base + n * K + ks).to(tl.float32)
            if ACC64:
                acc += (v * v).to(tl.float64)
            else:
                acc += v * v
    if KM:
        tl.store(Out + pid_m * K + ks, tl.sqrt(acc).to(Out.dtype.element_ty), mask=km)
    else:
        tl.store(Out + pid_m * K + ks, tl.sqrt(acc).to(Out.dtype.element_ty))


@triton.jit
def _nin_abssum_kernel(X, Out, N, K, TK: tl.constexpr, U: tl.constexpr, KM: tl.constexpr, ACC64: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    ks = pid_k * TK + tl.arange(0, TK)
    km = ks < K
    base = pid_m * N * K
    if ACC64:
        acc = tl.zeros([TK], dtype=tl.float64)
    else:
        acc = tl.zeros([TK], dtype=tl.float32)
    if U == 1:
        for n in range(0, N):
            if KM:
                v = tl.load(X + base + n * K + ks, mask=km, other=0.0).to(tl.float32)
            else:
                v = tl.load(X + base + n * K + ks).to(tl.float32)
            if ACC64:
                acc += tl.abs(v).to(tl.float64)
            else:
                acc += tl.abs(v)
    else:
        full = (N // U) * U
        for n0 in range(0, full, U):
            part = tl.zeros([TK], dtype=tl.float32)
            for j in tl.static_range(U):
                if KM:
                    v = tl.load(X + base + (n0 + j) * K + ks, mask=km, other=0.0).to(tl.float32)
                else:
                    v = tl.load(X + base + (n0 + j) * K + ks).to(tl.float32)
                part += tl.abs(v)
            if ACC64:
                acc += part.to(tl.float64)
            else:
                acc += part
        for n in range(full, N):
            if KM:
                v = tl.load(X + base + n * K + ks, mask=km, other=0.0).to(tl.float32)
            else:
                v = tl.load(X + base + n * K + ks).to(tl.float32)
            if ACC64:
                acc += tl.abs(v).to(tl.float64)
            else:
                acc += tl.abs(v)
    if KM:
        tl.store(Out + pid_m * K + ks, acc.to(Out.dtype.element_ty), mask=km)
    else:
        tl.store(Out + pid_m * K + ks, acc.to(Out.dtype.element_ty))


# ---------------- wave150: argmax / argmin over a non-inner axis -------------
# The generic argmax_kernel walks the reduce axis with a 2-D block load
# (BLOCK_M rows x BLOCK_N stride-K columns) and lands 4-6x slower than eager
# on K3: (64,1024,1024) f32 dim=1 argmax 2247 ms against eager 404, argmin
# 2232.  (8,1024,2048) f32 903 against 119.  The kernels below reuse the
# reduce_nin layout (one program per row x TK contiguous columns, N strided
# loads) and carry an int32 index vector.
#
# The value accumulator must use tl.maximum/tl.minimum: writing it through
# tl.where (the shape the dim0 fold table uses) drops the loop out of vector
# form - 714 ms against 69 at TK=1024 on (64,1024,1024) f32, 205 against 29
# at TK=512.  The index select is the only tl.where left in the loop.
#
# NaN handling matches the generic kernel it replaces (verified on the same
# tensor: both ignore NaN and return the index of the largest non-NaN value).
# A sticky-NaN vector costs 285 ms against 29 here, so the shared gap stays:
# same as the wave16 trailing-dim and wave147 non-inner value routes.
#
# Tile (f32, kernel level, ms): K=1024 TK=512 29.3 against 69.9 at 1024;
# K=2048 TK=1024 63.8 against 71.5 at 2048; K=128 TK=64 4.9 against 5.9;
# K=64 full row 1.9 (U=4) against 7.8 at TK=32; K=32 TK=16 3.4 against 19.4;
# K=16 TK=8 U=4 143 against 394; K=8 TK=4 U=8 295 against 860; K=4 TK=2 370
# against 917.  The index vector halves the tile against the value route and
# K=64 keeps the full row instead of the wave148 half-row rule.


@triton.jit
def _nin_argmax_kernel(X, Out, N, K, TK: tl.constexpr, U: tl.constexpr, KM: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    ks = pid_k * TK + tl.arange(0, TK)
    km = ks < K
    base = pid_m * N * K
    acc = tl.full([TK], float("-inf"), tl.float32)
    idx = tl.zeros([TK], dtype=tl.int32)
    if U == 1:
        for n in range(0, N):
            if KM:
                v = tl.load(X + base + n * K + ks, mask=km, other=float("-inf")).to(tl.float32)
            else:
                v = tl.load(X + base + n * K + ks).to(tl.float32)
            idx = tl.where(v > acc, n, idx)
            acc = tl.maximum(acc, v)
    else:
        full = (N // U) * U
        for n0 in range(0, full, U):
            for j in tl.static_range(U):
                if KM:
                    v = tl.load(X + base + (n0 + j) * K + ks, mask=km, other=float("-inf")).to(tl.float32)
                else:
                    v = tl.load(X + base + (n0 + j) * K + ks).to(tl.float32)
                idx = tl.where(v > acc, n0 + j, idx)
                acc = tl.maximum(acc, v)
        for n in range(full, N):
            if KM:
                v = tl.load(X + base + n * K + ks, mask=km, other=float("-inf")).to(tl.float32)
            else:
                v = tl.load(X + base + n * K + ks).to(tl.float32)
            idx = tl.where(v > acc, n, idx)
            acc = tl.maximum(acc, v)
    if KM:
        tl.store(Out + pid_m * K + ks, idx.to(tl.int64), mask=km)
    else:
        tl.store(Out + pid_m * K + ks, idx.to(tl.int64))


@triton.jit
def _nin_argmin_kernel(X, Out, N, K, TK: tl.constexpr, U: tl.constexpr, KM: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    ks = pid_k * TK + tl.arange(0, TK)
    km = ks < K
    base = pid_m * N * K
    acc = tl.full([TK], float("inf"), tl.float32)
    idx = tl.zeros([TK], dtype=tl.int32)
    if U == 1:
        for n in range(0, N):
            if KM:
                v = tl.load(X + base + n * K + ks, mask=km, other=float("inf")).to(tl.float32)
            else:
                v = tl.load(X + base + n * K + ks).to(tl.float32)
            idx = tl.where(v < acc, n, idx)
            acc = tl.minimum(acc, v)
    else:
        full = (N // U) * U
        for n0 in range(0, full, U):
            for j in tl.static_range(U):
                if KM:
                    v = tl.load(X + base + (n0 + j) * K + ks, mask=km, other=float("inf")).to(tl.float32)
                else:
                    v = tl.load(X + base + (n0 + j) * K + ks).to(tl.float32)
                idx = tl.where(v < acc, n0 + j, idx)
                acc = tl.minimum(acc, v)
        for n in range(full, N):
            if KM:
                v = tl.load(X + base + n * K + ks, mask=km, other=float("inf")).to(tl.float32)
            else:
                v = tl.load(X + base + n * K + ks).to(tl.float32)
            idx = tl.where(v < acc, n, idx)
            acc = tl.minimum(acc, v)
    if KM:
        tl.store(Out + pid_m * K + ks, idx.to(tl.int64), mask=km)
    else:
        tl.store(Out + pid_m * K + ks, idx.to(tl.int64))


# ---------------- wave151: narrow-K arg tile (tree combine) ----------------
# The serial kernel above spends three vector ops per reduce step (compare,
# select, max) and is instruction-bound on narrow K: (4,2048,2048,8) f32
# dim=2 measures 268 ms against 90 ms for the value-only kernel with the same
# loads.  Loading a [U, TK] tile per step and combining it with a
# (value, index) tl.reduce tree cuts the step count per element from three to
# two per row and wins 22-29% across the narrow family (kernel level, ms):
#   (4,2048,2048,8)  K=8  268 -> 208 (U=16, TK=4)
#   (2,40999,3)      K=3    2.42 -> 1.86 (U=8, TK=2 masked)
#   (2,1024,1024,36) K=36 222 -> 157 (U=16, TK=16 masked)
#   (2,1024,1024,32) K=32 105 -> 74 (U=16, TK=16)
# The tail (N % U rows) stays on the serial step.  K=1 stays on the generic
# route (reduce_nin_target requires K >= 2); U=16 was wrong there in the probe
# and this kernel is never selected for it.  `FLAGGEMS_SPACEMIT_ARG_TILE=0`
# restores the serial kernel.
#
# wave152 raises the tile to U=64 and picks TK per dtype in _narrow_arg_tk.
# Public entry, same process interleaved A/B, ms (old -> new): (4,2048,2048,8)
# f32 260.1 -> 236.2, (2,1024,1024,36) 180.8 -> 161.9, (1,1024,1024,56)
# 117.4 -> 103.5, (2,1024,1024,16) 60.8 -> 58.6, f16 K=16 79.9 -> 77.2,
# f16 K=56 114.8 -> 112.1; max(dim) K=56 245.8 -> 217.3.  The 16-bit rule
# stays on the wave151 half-row (K=56 TK=16 111 against TK=8 136).
#
# wave153 negative results, do not retry blindly: (a) a "flat 1-D load then
# tl.reshape([U, K])" kernel is both slower and WRONG on this backend -- with
# a masked contiguous load K=8 U=512 returned 361 ms and mismatched indices,
# K=16 U=1024 matched only at 195 ms against 58 ms for this tile; reshape of a
# loaded vector does not preserve the row-major mapping.  (b) Bigger row
# tiles do not reach the backend's >=8 KB fast grain here: K=8 U=128 236.2 ms
# against U=64 237.2, K=56 U=128 203.9 against 205.0 (0.5%, noise).


@triton.jit
def _argmax_pair(v1, i1, v2, i2):
    # Ties keep the smaller index: on this backend the reduce lowering does not
    # guarantee operand order (an all-equal tile returned its last row with a
    # plain `v2 > v1`), so the index decides ties explicitly.
    gt = (v2 > v1) | ((v2 == v1) & (i2 < i1))
    return tl.maximum(v1, v2), tl.where(gt, i2, i1)


@triton.jit
def _argmin_pair(v1, i1, v2, i2):
    lt = (v2 < v1) | ((v2 == v1) & (i2 < i1))
    return tl.minimum(v1, v2), tl.where(lt, i2, i1)


@triton.jit
def _nin_argtile_kernel(X, Out, N, K, TK: tl.constexpr, U: tl.constexpr,
                        KM: tl.constexpr, MAX: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    ks = pid_k * TK + tl.arange(0, TK)
    km = ks < K
    base = pid_m * N * K
    if MAX:
        acc = tl.full([TK], float("-inf"), tl.float32)
    else:
        acc = tl.full([TK], float("inf"), tl.float32)
    idx = tl.zeros([TK], dtype=tl.int32)
    ni = tl.broadcast_to(tl.arange(0, U)[:, None], (U, TK))
    full = (N // U) * U
    for n0 in range(0, full, U):
        offs = (n0 + tl.arange(0, U))[:, None] * K + ks[None, :]
        if KM:
            if MAX:
                v = tl.load(X + base + offs, mask=km[None, :],
                            other=float("-inf")).to(tl.float32)
            else:
                v = tl.load(X + base + offs, mask=km[None, :],
                            other=float("inf")).to(tl.float32)
        else:
            v = tl.load(X + base + offs).to(tl.float32)
        if MAX:
            cm, ci = tl.reduce((v, ni), 0, _argmax_pair)
            idx = tl.where(cm > acc, n0 + ci, idx)
            acc = tl.maximum(acc, cm)
        else:
            cm, ci = tl.reduce((v, ni), 0, _argmin_pair)
            idx = tl.where(cm < acc, n0 + ci, idx)
            acc = tl.minimum(acc, cm)
    for n in range(full, N):
        if KM:
            if MAX:
                v = tl.load(X + base + n * K + ks, mask=km,
                            other=float("-inf")).to(tl.float32)
            else:
                v = tl.load(X + base + n * K + ks, mask=km,
                            other=float("inf")).to(tl.float32)
        else:
            v = tl.load(X + base + n * K + ks).to(tl.float32)
        if MAX:
            idx = tl.where(v > acc, n, idx)
            acc = tl.maximum(acc, v)
        else:
            idx = tl.where(v < acc, n, idx)
            acc = tl.minimum(acc, v)
    if KM:
        tl.store(Out + pid_m * K + ks, idx.to(tl.int64), mask=km)
    else:
        tl.store(Out + pid_m * K + ks, idx.to(tl.int64))


# op -> (kernel, is_sum)
_KERNELS = {
    "max": (_nin_max_kernel, False),
    "min": (_nin_min_kernel, False),
    "ssq": (_nin_ssq_kernel, True),
    "absmax": (_nin_absmax_kernel, False),
    "absmin": (_nin_absmin_kernel, False),
    "abssum": (_nin_abssum_kernel, True),
}


def _want_tile(k, dtype):
    """Target TK before divisibility: f32 min(K,2048), 16-bit clamp(K/2,256,2048).

    Sweep (ms, (8,4096,4096) f16 dim=1 max): 512 51.0 / 1024 33.1 / 2048 28.2 /
    4096 30.2; (64,1024,1024) f32: 512 27.2 / 1024 16.9.  The 16-bit half-width
    rule is the wave146 mean rule and wins 1024 by 6% at K=1024.

    wave148: narrow K (a trailing dim of 2..31) uses the measured step
    function _narrow_tk - see the module docstring for the sweep.

    wave149: 16-bit K in [64, 128) is a full-row cliff (172.6 ms at K=64) and
    takes a half row, TK=32.
    """
    if k < _NARROW_K:
        return _narrow_tk(k)
    if dtype != torch.float32 and k < 128:
        return 32
    if dtype == torch.float32:
        return min(k, 2048)
    return min(max(k // 2, 256), 2048)


def _narrow_tk(k):
    """Half a row, floored to a power of two, clamped to [2, 16]."""
    want = min(max(k // 2, 2), _NARROW_MAX_TK)
    return 1 << (want.bit_length() - 1)


def _tile(k, dtype):
    """Largest power-of-2 divisor of K not above the target width, >= 32."""
    want = _want_tile(k, dtype)
    tk = 1 << (want.bit_length() - 1)
    floor = 2 if k < _NARROW_K else 32
    while tk > floor and k % tk:
        tk //= 2
    return tk if k % tk == 0 else None


def _masked_tile(k):
    if k < _NARROW_K:
        return _narrow_tk(k)
    tk = 512 if k < 2048 else 1024
    return min(tk, triton.next_power_of_2(k))


def nin_cfg(k, dtype):
    """(TK, masked) for the non-inner route, or None when out of scope."""
    if k < _MIN_K:
        return None
    if k < _NARROW_K:
        tk = _narrow_tk(k)
        return tk, k % tk != 0
    tk = _tile(k, dtype)
    if tk is not None and tk >= 32:
        return tk, False
    return _masked_tile(k), True


def nin_unroll(tk, dtype, is_sum):
    """Rows per iteration (wave149).  See the unrolling section above.

    FLAGGEMS_SPACEMIT_NINU=0 forces one row per iteration (the wave148 shape),
    for A/B and as a rollback for the unrolled loops.
    """
    if os.environ.get("FLAGGEMS_SPACEMIT_NINU", "1") == "0":
        return 1
    if tk <= 8:
        return 8
    if tk <= 64:
        return 4
    if is_sum and dtype != torch.float32:
        return 2
    return 1


def reduce_nin_target(x, dim):
    """(M, N, K) when reducing one axis of a contiguous tensor with K inner
    elements kept contiguous on both sides of the reduced axis."""
    if not reduce_nin_enabled():
        return None
    if not isinstance(x, torch.Tensor) or x.dtype not in _FAST_DTYPES:
        return None
    if not x.is_contiguous() or x.numel() < _MIN_NUMEL:
        return None
    if dim is None:
        return None
    dims = [dim] if isinstance(dim, int) else list(dim)
    if len(dims) != 1 or x.ndim < 2:
        return None
    d = dims[0] % x.ndim
    M = 1
    for s in x.shape[:d]:
        M *= s
    N = x.shape[d]
    if M <= 0 or N <= 1:
        return None
    K = x.numel() // (M * N)
    if K < _MIN_K:
        # K == 1 is a no-op reduce; the generic route handles it.
        return None
    return int(M), int(N), int(K)


def reduce_nin_launch(x, out, op, M, N, K, tk=None, masked=None):
    cfg = nin_cfg(K, x.dtype) if tk is None else (tk, bool(masked))
    if cfg is None:
        return False
    tk, masked = cfg
    kern, is_sum = _KERNELS[op]
    u = nin_unroll(tk, x.dtype, is_sum)
    grid = (M, triton.cdiv(K, tk))
    kwargs = {"TK": tk, "U": u, "KM": masked, "num_warps": 4}
    if is_sum:
        # Long f32 axes: f64 outer accumulator keeps the norm contract.
        kwargs["ACC64"] = bool(x.dtype == torch.float32 and N > _ACC64_N)
    with torch_device_fn.device(x.device):
        kern[grid](x, out, N, K, **kwargs)
    return True


# ---------------- wave150: argument reduction launch ------------------------

_ARG_KERNELS = {
    "argmax": _nin_argmax_kernel,
    "argmin": _nin_argmin_kernel,
}


def _narrow_arg_tk(k, dtype):
    """Tile width for the narrow-K tree tile (wave152 sweep).

    f32 wants a different width from 16-bit.  The measured pattern follows
    K mod 4: values divisible by 4 lose at TK=16 (K=36/40/56/60 take the
    largest power-of-two divisor), values 2 mod 4 take 16 once K >= 18, and
    odd values ramp 2 -> 4 -> 8 -> 16 with K.  Sweep (f32, kernel ms):
      K=56 TK8 102 against TK16 117; K=36 TK4 160 against 166 (TK16 masked);
      K=40 TK8 73 against 86; K=60 TK4 134 against 168; K=44 TK4 100 against
      122; K=26 TK16 114 against TK8 193; K=34 TK16 94 against TK4 196;
      K=33 TK16 94 against TK8 158; K=14 TK8 38 against TK16 106;
      K=10 TK2 30 against TK16 103; K=9 TK4 67 against TK8 70;
      K=5 TK4 21, K=3 TK2 14.  16-bit is the opposite at K=56 (TK16 111
      against TK8 136) and keeps the wave151 half-row rule.
    """
    if dtype != torch.float32:
        return _narrow_tk(k)
    if k % 4 == 0:
        cap = 1 << (max(k // 2, 2).bit_length() - 1)
        return max(2, min(k & -k, cap, _NARROW_MAX_TK))
    if k % 2:
        if k <= 3:
            return 2
        if k <= 7:
            return 4
        return 8 if k <= 31 else 16
    return 2 if k <= 10 else (8 if k <= 14 else 16)


def arg_cfg(k, dtype=torch.float32):
    """(TK, masked, U) for argmax/argmin over a non-inner axis.

    The index vector halves the tile against the value route: half a row for
    K >= 64 but never below 64 wide (K=64 keeps the full row: 1.9 ms against
    7.8 at TK=32), half a row clamped to [2, 16] for K < 64 (wave148 rule) with
    the wave149 unroll.  Sweep numbers in the kernel comment above.

    wave151: K=64 takes U=4 (f32 28.3 -> 26.1 ms; 16-bit 112 -> 110), U=8 is
    worse (41 ms f32).  Narrow K is routed to the tile kernel instead.

    wave152: narrow K picks TK per dtype in _narrow_arg_tk and the tile takes
    U=64 (K=8 big 250 -> 236, K=56 117 -> 102, K=16 60 -> 58, no regression
    in the f32/f16 sweep).  K=64 f32 goes to U=8 (26.3 against 26.9); 16-bit
    keeps U=4 (110 against 110).

    wave153: the 16-bit K=32/36 corner is already at its optimum.  Kernel
    sweep, ms: K=32 f16/bf16 best at TK=16 U=64 (123.5/123.4; TK=8 U=64 154,
    TK=32 U=64 615); K=36 f16/bf16 best at TK=16 U=64 (166.4/166.4; TK=8 187,
    TK=32 292).  U=128 is a tie at K=32 (123.6) and a 1% loss at K=36 (168.8).
    Wider row tiles do not reach a faster regime either: at K=8 the U sweep
    16..2048 bottoms at U=128 (236.2 against 237.2 at 64), at K=56 U=64 205.0
    against U=128 203.9; all within 0.5%.
    """
    if k < _NARROW_K:
        tk = _narrow_arg_tk(k, dtype)
        return tk, k % tk != 0, (8 if tk <= 4 else 4)
    want = min(k // 2, 1024)
    tk = max(1 << (want.bit_length() - 1), 64)
    if k % tk:
        tk = min(1024, 1 << (k.bit_length() - 1))
    if tk == 64 and k == 64:
        return tk, False, (8 if dtype == torch.float32 else 4)
    return tk, k % tk != 0, (2 if tk == 64 else 1)


def reduce_nin_arg_launch(x, out, op, M, N, K, tk=None, masked=None, u=None, num_warps=4):
    """argmax/argmin over a non-inner axis; `out` is an int64 [M, K] view."""
    auto = tk is None
    if auto:
        tk, masked, u = arg_cfg(K, x.dtype)
    if tk < 2:
        return False
    grid = (M, triton.cdiv(K, tk))
    with torch_device_fn.device(x.device):
        if (
            auto
            and K < _NARROW_K
            and N >= 64
            and os.environ.get("FLAGGEMS_SPACEMIT_ARG_TILE", "1") != "0"
        ):
            # wave151/152: tree-combined narrow-K tile (see kernel comment).
            _nin_argtile_kernel[grid](
                x, out, N, K, TK=tk, U=64,
                KM=bool(masked), MAX=(op == "argmax"), num_warps=num_warps,
            )
            return True
        if u is None:
            u = 1
        kern = _ARG_KERNELS[op]
        kern[grid](x, out, N, K, TK=tk, U=u, KM=bool(masked), num_warps=num_warps)
    return True
