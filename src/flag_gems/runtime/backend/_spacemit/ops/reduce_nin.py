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

"""wave147: copy-free amax / amin / norm over a non-inner axis.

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
K >= 32. dim=0 rides the same kernel (M=1, one program per TK column block over
the outer axis). Everything else falls through to the generic implementations.

Kill switch: FLAGGEMS_SPACEMIT_REDNIN=0.
"""

import os

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

_FAST_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_MIN_NUMEL = 65536
_MIN_K = 32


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


_KERNELS = {
    "max": (_nin_max_kernel, _nin_max_kernel_m),
    "min": (_nin_min_kernel, _nin_min_kernel_m),
    "ssq": (_nin_ssq_kernel, _nin_ssq_kernel_m),
}


def _want_tile(k, dtype):
    """Target TK before divisibility: f32 min(K,2048), 16-bit clamp(K/2,256,2048).

    Sweep (ms, (8,4096,4096) f16 dim=1 max): 512 51.0 / 1024 33.1 / 2048 28.2 /
    4096 30.2; (64,1024,1024) f32: 512 27.2 / 1024 16.9.  The 16-bit half-width
    rule is the wave146 mean rule and wins 1024 by 6% at K=1024.
    """
    if dtype == torch.float32:
        return min(k, 2048)
    return min(max(k // 2, 256), 2048)


def _tile(k, dtype):
    """Largest power-of-2 divisor of K not above the target width, >= 32."""
    want = _want_tile(k, dtype)
    tk = 1 << (want.bit_length() - 1)
    while tk > 32 and k % tk:
        tk //= 2
    return tk if k % tk == 0 else None


def _masked_tile(k):
    tk = 512 if k < 2048 else 1024
    return min(tk, triton.next_power_of_2(k))


def nin_cfg(k, dtype):
    """(TK, masked) for the non-inner route, or None when out of scope."""
    if k < _MIN_K:
        return None
    tk = _tile(k, dtype)
    if tk is not None and tk >= _MIN_K:
        return tk, False
    if k >= _MIN_K:
        return _masked_tile(k), True
    return None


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
    if K < 32:
        # K < 32 (a trailing dim of 8, say) is left to the generic route: the
        # unmasked TK=8 kernel is exact and 7x faster on (4,2048,2048,8) dim=2
        # but not launch-stressed yet.
        return None
    return int(M), int(N), int(K)


def reduce_nin_launch(x, out, op, M, N, K, tk=None, masked=None):
    cfg = nin_cfg(K, x.dtype) if tk is None else (tk, bool(masked))
    if cfg is None:
        return False
    tk, masked = cfg
    kern = _KERNELS[op][1 if masked else 0]
    grid = (M, triton.cdiv(K, tk))
    with torch_device_fn.device(x.device):
        kern[grid](x, out, N, K, TK=tk, num_warps=4)
    return True
