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

"""wave147/148: copy-free amax / amin / norm over a non-inner axis.

The generic route for a non-last reduce calls dim_compress() first: permute +
contiguous, which under use_gems() runs on this backend's copy kernel at
43 MB/s (wave145/146 measured the same copy for mean and var). The copy alone
then costs more than the whole eager op - (64,1024,1024) f32 dim=1 amax is
2551 ms against eager 157, and (2,512,4096) f32 dim=1 (4 MB!) is 6956 ms
against 6.0.

These kernels read the original layout: one program per (row block, TK column
block), N strided loads of TK contiguous elements, f32 accumulator. TK divides
K on the unmasked kernel; the _m twins mask the tail (K without a 128-wide
divisor, e.g. 1000 or 999).

Coverage: contiguous f32/f16/bf16, single dim, ndim >= 2, numel >= 65536,
K >= 2. dim=0 rides the same kernel (M=1, one program per TK column block over
the outer axis). Everything else falls through to the generic implementations.

wave148 (a) narrow trailing dims, K < 64: the sweet spot is half a row per
program - (4,2048,2048,8) f32 dim=2 amax 3699.7 ms generic -> 176.2 with TK=4
(TK=8 was 450, TK=2 260); K=16 takes TK=8 (80.8 vs 114.1 at TK=4), K=24 TK=8
(37.1 vs 55.0), K=12 TK=4 (50.9 vs 71.4 at 8), K=32 TK=16 (177.1 vs 1064.6 at
TK=32; f16 213.0 vs 1128.9), K=40 TK=8-16 (48.7/53.6 vs 90.2 at 32), K=48
TK=16 (37.3 vs 57.5 at 8), K=56 TK=8-16 (67.8/69.6 vs 93.8 at 32).  Hence
narrow K uses clamp(floor_pow2(K/2), 2, 16) = the half-row rule.
K >= 64 keeps the wave147 tiers (K=64 f32 full-row is the best of that family;
f16 K=64 is a known 16-bit full-row cliff, left for a later wave).
wave148 (b) ord=1 / +inf / -inf over a non-inner axis: abs-sum / abs-max /
abs-min ride the same skeleton (the last-dim row kernels of wave19 only cover
the inner axis).

f32 sums are single-pass and N-long axes lose accuracy (6.9e-6 relative at
N=40999 against the 1.3e-6 norm contract), so ssq/abssum on f32 fall back to
the generic route when N > 4096.  max/min are exact and take any N.

Kill switch: FLAGGEMS_SPACEMIT_REDNIN=0.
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
# wave148: f32 sums are accumulated in one pass; a long axis drifts past the
# norm contract (measured 6.9e-6 relative on (200,40999,3) dim=1 ord=2, limit
# 1.3e-6).  Exact ops (max/min) are unaffected and keep any N.
_ACC_OPS = ("ssq", "abssum")
_MAX_ACC_N = 4096


def reduce_nin_enabled() -> bool:
    return os.environ.get("FLAGGEMS_SPACEMIT_REDNIN", "1") != "0"


@triton.jit
def _nin_max_kernel(X, Out, N, K, TK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    base = pid_m * N * K + pid_k * TK
    ks = tl.arange(0, TK)
    acc = tl.full([TK], float("-inf"), tl.float32)
    for n in range(0, N):
        acc = tl.maximum(acc, tl.load(X + base + n * K + ks).to(tl.float32))
    tl.store(Out + pid_m * K + pid_k * TK + ks, acc.to(Out.dtype.element_ty))


@triton.jit
def _nin_min_kernel(X, Out, N, K, TK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    base = pid_m * N * K + pid_k * TK
    ks = tl.arange(0, TK)
    acc = tl.full([TK], float("inf"), tl.float32)
    for n in range(0, N):
        acc = tl.minimum(acc, tl.load(X + base + n * K + ks).to(tl.float32))
    tl.store(Out + pid_m * K + pid_k * TK + ks, acc.to(Out.dtype.element_ty))


@triton.jit
def _nin_ssq_kernel(X, Out, N, K, TK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    base = pid_m * N * K + pid_k * TK
    ks = tl.arange(0, TK)
    acc = tl.zeros([TK], dtype=tl.float32)
    for n in range(0, N):
        v = tl.load(X + base + n * K + ks).to(tl.float32)
        acc += v * v
    tl.store(Out + pid_m * K + pid_k * TK + ks, tl.sqrt(acc).to(Out.dtype.element_ty))


@triton.jit
def _nin_max_kernel_m(X, Out, N, K, TK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    ks = pid_k * TK + tl.arange(0, TK)
    km = ks < K
    base = pid_m * N * K
    acc = tl.full([TK], float("-inf"), tl.float32)
    for n in range(0, N):
        v = tl.load(X + base + n * K + ks, mask=km, other=float("-inf")).to(tl.float32)
        acc = tl.maximum(acc, v)
    tl.store(Out + pid_m * K + ks, acc.to(Out.dtype.element_ty), mask=km)


@triton.jit
def _nin_min_kernel_m(X, Out, N, K, TK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    ks = pid_k * TK + tl.arange(0, TK)
    km = ks < K
    base = pid_m * N * K
    acc = tl.full([TK], float("inf"), tl.float32)
    for n in range(0, N):
        v = tl.load(X + base + n * K + ks, mask=km, other=float("inf")).to(tl.float32)
        acc = tl.minimum(acc, v)
    tl.store(Out + pid_m * K + ks, acc.to(Out.dtype.element_ty), mask=km)


@triton.jit
def _nin_ssq_kernel_m(X, Out, N, K, TK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    ks = pid_k * TK + tl.arange(0, TK)
    km = ks < K
    base = pid_m * N * K
    acc = tl.zeros([TK], dtype=tl.float32)
    for n in range(0, N):
        v = tl.load(X + base + n * K + ks, mask=km, other=0.0).to(tl.float32)
        acc += v * v
    tl.store(Out + pid_m * K + ks, tl.sqrt(acc).to(Out.dtype.element_ty), mask=km)


@triton.jit
def _nin_absmax_kernel(X, Out, N, K, TK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    base = pid_m * N * K + pid_k * TK
    ks = tl.arange(0, TK)
    acc = tl.zeros([TK], dtype=tl.float32)
    for n in range(0, N):
        v = tl.load(X + base + n * K + ks).to(tl.float32)
        acc = tl.maximum(acc, tl.abs(v))
    tl.store(Out + pid_m * K + pid_k * TK + ks, acc.to(Out.dtype.element_ty))


@triton.jit
def _nin_absmin_kernel(X, Out, N, K, TK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    base = pid_m * N * K + pid_k * TK
    ks = tl.arange(0, TK)
    acc = tl.full([TK], float("inf"), tl.float32)
    for n in range(0, N):
        v = tl.load(X + base + n * K + ks).to(tl.float32)
        acc = tl.minimum(acc, tl.abs(v))
    tl.store(Out + pid_m * K + pid_k * TK + ks, acc.to(Out.dtype.element_ty))


@triton.jit
def _nin_abssum_kernel(X, Out, N, K, TK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    base = pid_m * N * K + pid_k * TK
    ks = tl.arange(0, TK)
    acc = tl.zeros([TK], dtype=tl.float32)
    for n in range(0, N):
        v = tl.load(X + base + n * K + ks).to(tl.float32)
        acc += tl.abs(v)
    tl.store(Out + pid_m * K + pid_k * TK + ks, acc.to(Out.dtype.element_ty))


@triton.jit
def _nin_absmax_kernel_m(X, Out, N, K, TK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    ks = pid_k * TK + tl.arange(0, TK)
    km = ks < K
    base = pid_m * N * K
    acc = tl.zeros([TK], dtype=tl.float32)
    for n in range(0, N):
        v = tl.load(X + base + n * K + ks, mask=km, other=0.0).to(tl.float32)
        acc = tl.maximum(acc, tl.abs(v))
    tl.store(Out + pid_m * K + ks, acc.to(Out.dtype.element_ty), mask=km)


@triton.jit
def _nin_absmin_kernel_m(X, Out, N, K, TK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    ks = pid_k * TK + tl.arange(0, TK)
    km = ks < K
    base = pid_m * N * K
    acc = tl.full([TK], float("inf"), tl.float32)
    for n in range(0, N):
        v = tl.load(X + base + n * K + ks, mask=km, other=float("inf")).to(tl.float32)
        acc = tl.minimum(acc, tl.abs(v))
    tl.store(Out + pid_m * K + ks, acc.to(Out.dtype.element_ty), mask=km)


@triton.jit
def _nin_abssum_kernel_m(X, Out, N, K, TK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    ks = pid_k * TK + tl.arange(0, TK)
    km = ks < K
    base = pid_m * N * K
    acc = tl.zeros([TK], dtype=tl.float32)
    for n in range(0, N):
        v = tl.load(X + base + n * K + ks, mask=km, other=0.0).to(tl.float32)
        acc += tl.abs(v)
    tl.store(Out + pid_m * K + ks, acc.to(Out.dtype.element_ty), mask=km)


_KERNELS = {
    "max": (_nin_max_kernel, _nin_max_kernel_m),
    "min": (_nin_min_kernel, _nin_min_kernel_m),
    "ssq": (_nin_ssq_kernel, _nin_ssq_kernel_m),
    "absmax": (_nin_absmax_kernel, _nin_absmax_kernel_m),
    "absmin": (_nin_absmin_kernel, _nin_absmin_kernel_m),
    "abssum": (_nin_abssum_kernel, _nin_abssum_kernel_m),
}


def _want_tile(k, dtype):
    """Target TK before divisibility: f32 min(K,2048), 16-bit clamp(K/2,256,2048).

    Sweep (ms, (8,4096,4096) f16 dim=1 max): 512 51.0 / 1024 33.1 / 2048 28.2 /
    4096 30.2; (64,1024,1024) f32: 512 27.2 / 1024 16.9.  The 16-bit half-width
    rule is the wave146 mean rule and wins 1024 by 6% at K=1024.

    wave148: narrow K (a trailing dim of 2..31) uses the measured step
    function _narrow_tk - see the module docstring for the sweep.
    """
    if k < _NARROW_K:
        return _narrow_tk(k)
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
    if op in _ACC_OPS and x.dtype == torch.float32 and N > _MAX_ACC_N:
        # Long f32 sum: the single-pass accumulator is not accurate enough for
        # the norm contract; let the caller take the generic (blocked) route.
        return False
    cfg = nin_cfg(K, x.dtype) if tk is None else (tk, bool(masked))
    if cfg is None:
        return False
    tk, masked = cfg
    kern = _KERNELS[op][1 if masked else 0]
    grid = (M, triton.cdiv(K, tk))
    with torch_device_fn.device(x.device):
        kern[grid](x, out, N, K, TK=tk, num_warps=4)
    return True
