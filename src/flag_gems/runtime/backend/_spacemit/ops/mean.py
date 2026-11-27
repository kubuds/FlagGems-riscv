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
import math
import os

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, libentry
from flag_gems.utils import triton_lang_extension as tle

from flag_gems.ops.mean import mean as _generic_mean

from .mean_fast import mean_mmk_enabled, mean_mmk_launch
from .sum_fast import sum_flat_launch, sum_rows16_launch

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def mean_kernel_1(
    inp,
    mid,
    M,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tle.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    inp_ptrs = inp + offset
    mask = offset < M
    inp_val = tl.load(inp_ptrs, mask=mask, other=0.0)
    sum_val = tl.sum(inp_val, axis=0)
    mid_ptr = mid + pid
    tl.store(mid_ptr, sum_val)


@libentry()
@triton.jit
def mean_kernel_2(mid, out, M, MID_SIZE, BLOCK_MID: tl.constexpr):
    offset = tl.arange(0, BLOCK_MID)
    mid_ptrs = mid + offset
    mask = offset < MID_SIZE
    mid_val = tl.load(mid_ptrs, mask=mask, other=0.0)
    sum_val = tl.sum(mid_val, axis=0) / M
    tl.store(out, sum_val)


def mean(inp, *, dtype=None):
    logger.debug("GEMS_SPACEMIT MEAN")
    M = inp.numel()
    if dtype is None:
        dtype = inp.dtype
    # wave30: 16-bit inputs ride the flat sum carrier (f32 accumulator) and are
    # divided in f32 before the cast - the legacy sqrt-rule path kept f16
    # partials and ran at 5.7 ms per 1M elements (probe295).
    # wave31: this function is now EXPORTED, so aten::mean.default stops at the
    # vendor implementation instead of the generic one (probe303: flat f16 4M
    # 22.16 -> 2.17 ms, bf16 22.13 -> 1.83). f32 stays on the generic kernel
    # (2.10 vs 2.29 through the carrier at 4M, 0.70 vs 0.95 at 1M).
    if (
        inp.is_contiguous()
        and inp.dtype in (torch.float16, torch.bfloat16)
        and M >= 131072
        and mean_mmk_enabled()
    ):
        acc = torch.empty([], dtype=torch.float32, device=inp.device)
        with torch_device_fn.device(inp.device):
            sum_flat_launch(inp, acc, M)
        res = acc / M
        return res if dtype == torch.float32 else res.to(dtype)
    return _generic_mean(inp, dtype=dtype)


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("mean"),
    key=["M", "N"],
)
@triton.jit
def mean_dim_kernel(X, Mean, M, N, TILE_N: tl.constexpr):
    row = tl.program_id(0)
    X = X + row * N
    Mean = Mean + row
    _mean = 0.0

    num_pid_n = tl.cdiv(N, TILE_N)

    x_ptr_desc = tl.make_block_ptr(
        base=X,
        shape=[N],
        strides=[1],
        offsets=[0],
        block_shape=[TILE_N],
        order=[0],
    )

    for off_n in range(0, num_pid_n):
        a = tl.load(
            x_ptr_desc,
            boundary_check=[0],
        )

        _mean += tl.sum(a)

        x_ptr_desc = tl.advance(x_ptr_desc, [TILE_N])

    mean = _mean / N

    tl.store(Mean, mean)


@libentry()
@triton.jit
def mean_dim_kernel_bp(X, Mean, N, TILE_N: tl.constexpr):
    # campaign 1011pm: non-autotuned block-ptr copy for a deterministic
    # short-row route. The autotuner's per-process picks fluctuated on
    # (4096,1024) between ~5.7 and ~8.0 ms; explicit TILE_N=512 measured
    # 5.68 ms vs 8.04 ms for the autotuned path in the same session.
    row = tl.program_id(0)
    X = X + row * N
    Mean = Mean + row
    _mean = 0.0
    num_pid_n = tl.cdiv(N, TILE_N)
    x_ptr_desc = tl.make_block_ptr(
        base=X,
        shape=[N],
        strides=[1],
        offsets=[0],
        block_shape=[TILE_N],
        order=[0],
    )
    for off_n in range(0, num_pid_n):
        a = tl.load(
            x_ptr_desc,
            boundary_check=[0],
        )
        _mean += tl.sum(a)
        x_ptr_desc = tl.advance(x_ptr_desc, [TILE_N])
    mean = _mean / N
    tl.store(Mean, mean)


@libentry()
@triton.jit
def mean_dim_kernel_plain(X, Mean, N, TILE_N: tl.constexpr):
    # campaign 1011am: plain-pointer row kernel; no block_ptr, fixed TILE_N.
    row = tl.program_id(0)
    base = X + row * N
    acc = 0.0
    for c in range(0, N // TILE_N):
        offs = c * TILE_N + tl.arange(0, TILE_N)
        a = tl.load(base + offs)
        acc += tl.sum(a)
    tl.store(Mean + row, acc / N)


@triton.jit
def _mean_nin_kernel(X, Out, N, K, TK: tl.constexpr):
    """wave145: mean over a non-inner axis, no dim_compress copy.

    Column block pid_k of row block pid_m: TK contiguous elements per row, N
    rows, stride K.  TK divides K (caller guarantees it), so there is no mask
    and the load is a straight 1-D vector read of TK*esize bytes.
    """
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    base = pid_m * N * K + pid_k * TK
    ks = tl.arange(0, TK)
    acc = tl.zeros([TK], dtype=tl.float32)
    for n in range(0, N):
        acc += tl.load(X + base + n * K + ks).to(tl.float32)
    tl.store(Out + pid_m * K + pid_k * TK + ks, (acc / N).to(Out.dtype.element_ty))


@triton.jit
def _mean_nin_kernel_m(X, Out, N, K, TK: tl.constexpr):
    """wave147: masked twin of _mean_nin_kernel (K has no 128-wide divisor).

    K=1000/999-class widths used to fall back to dim_compress (43 MB/s copy).
    (16,1000,1000) f32 dim=1 was 2001 ms on the fallback, 5.5 ms here.
    """
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    ks = pid_k * TK + tl.arange(0, TK)
    km = ks < K
    base = pid_m * N * K
    acc = tl.zeros([TK], dtype=tl.float32)
    for n in range(0, N):
        acc += tl.load(X + base + n * K + ks, mask=km, other=0.0).to(tl.float32)
    tl.store(
        Out + pid_m * K + ks, (acc / N).to(Out.dtype.element_ty), mask=km
    )


def _nin_masked_tile(k):
    """(TK) for the masked path: 512 below K=2048, 1024 from there, never wider
    than next_pow2(K)."""
    tk = 512 if k < 2048 else 1024
    return min(tk, triton.next_power_of_2(k))


def _nin_tile(k, dtype):
    """Tile width for _mean_nin_kernel: f32 min(K, 2048); 16-bit
    clamp(K//2, 256, 2048).

    wave146: the flat 1024/512 rule was measured on K=1024 only and is not the
    optimum once the inner width grows - the tile is a straight 1-D read of
    TK*esize bytes, so it needs to scale with K.  Kernel-level ms, (shape, M)
    f32: (16,1024,2048) TK=2048 8.4 vs 1024 13.4; (8,4096,4096) 2048 33.8 vs
    1024 44.4 vs 512 66.5; (32,1024,512) 512 4.4 vs 256 6.8; (64,1024,1024)
    1024 16.9 vs 512 27.9.  16-bit: (8,4096,4096) f16 2048 28.5 vs 1024 33.1
    vs 512 52.2, bf16 28.1; (16,1024,2048) f16 1024 14.3 vs 512 16.0;
    (16,1024,1024) f16 512 3.8 vs 1024 5.1; (64,1024,512) f16 256 7.9 vs 512
    10.0; (64,1024,256) f16 256 5.2 vs 128 5.4.  Falls back to the largest
    power-of-two divisor below the target, then None (dim_compress).
    """
    if dtype == torch.float32:
        target = min(k, 2048)
    else:
        target = min(max(k // 2, 256), 2048)
    tk = 1 << (target.bit_length() - 1)
    while tk >= 128:
        if k % tk == 0:
            return tk
        tk //= 2
    return None


def mean_dim(x, dim, keepdim=False, *, dtype=None):
    logger.debug("GEMS_SPACEMIT MEAN_DIM")

    # wave145: a non-inner reduction (the reduced axis is not the last one)
    # used to pay dim_compress first - a permute + contiguous copy of the whole
    # tensor - and under use_gems() that copy runs on the gems copy kernel at
    # 43 MB/s, which is what made (1024,1024,1024) dim=1 cost 92 s (the same
    # row-sum kernel alone costs 0.46 s on that shape).  The copy-free route is
    # _mean_nin_kernel below: one program per (row block, TK column block), N
    # strided loads of TK contiguous elements, f32 accumulator.  Measured on the
    # public op (interleaved best-of-5, ms): (64,1024,1024) f32 dim=1
    # 5331 -> 16.9, (256,1024,1024) 22479 -> 66.4, (8,4096,4096) 11466 -> 45.1,
    # (4096,4096) dim=0 1455 -> 6.3, (1024,4096) dim=0 366 -> 1.8;
    # f16 1035 -> 14.2, bf16 1040 -> 14.7.  3 fresh processes x 6 launches track
    # numpy fp64.  Do NOT delegate to the generic flag_gems mean_dim instead: its
    # non-inner vec kernel is the same speed class but returned wrong values
    # depending on process history ((64,1024,1024) f32 0/16384 elements wrong in
    # one process, 7.7e-2 absolute in another, 6/6 launches in a third; bf16
    # produced NaN), the wave144 launch-sequence family.
    # `FLAGGEMS_SPACEMIT_MEANNIN=0` restores dim_compress.

    if dtype is None:
        dtype = x.dtype
    if dim is None:
        out = mean(x, dtype=dtype)
        if not keepdim:
            out = out.reshape([1] * x.ndim)
        return out

    shape = list(x.shape)
    dim = [d % x.ndim for d in dim]
    if (
        x.is_contiguous()
        and len(dim) == 1
        and dim[0] != x.ndim - 1
        and os.environ.get("FLAGGEMS_SPACEMIT_MEANNIN", "1") != "0"
    ):
        d0 = dim[0]
        M0 = 1
        for sz in shape[:d0]:
            M0 *= sz
        N0 = shape[d0]
        K0 = x.numel() // (M0 * N0)
        tk = _nin_tile(K0, x.dtype)
        masked = False
        if tk is None and K0 >= 128:
            # wave147: K without a 128-wide divisor gets the masked twin
            # instead of the dim_compress copy.
            tk = _nin_masked_tile(K0)
            masked = True
        if tk is not None and N0 >= 2 and x.numel() >= (1 << 20):
            shape[d0] = 1
            out0 = torch.empty(shape, dtype=dtype, device=x.device)
            with torch_device_fn.device(x.device):
                if masked:
                    _mean_nin_kernel_m[(M0, triton.cdiv(K0, tk))](
                        x, out0, N0, K0, TK=tk
                    )
                else:
                    _mean_nin_kernel[(M0, K0 // tk)](x, out0, N0, K0, TK=tk)
            if not keepdim:
                out0 = out0.squeeze(d0)
            return out0

    x = dim_compress(x, dim)
    N = 1
    for i in dim:
        N *= shape[i]
        shape[i] = 1
    M = x.numel() // N
    # wave30: 16-bit mean_dim rides the sum row carrier (f32 accumulator) and
    # divides by N in f32. The f16 rows stay on the wave5 _MMK kernels: their
    # raw-f16 tl.sum runs at 5.3 GB/s (1.50 ms at 2048^2) while the widening
    # carrier costs 3.0 ms there; bf16 has no native reduce and falls to 13.6 ms
    # on _MMK, so bf16 takes the carrier. M == 1 (flat reduce through
    # mean_dim(dim=[0])) always takes the flat carrier, f16 included.
    if (
        x.dtype in (torch.float16, torch.bfloat16)
        and x.is_contiguous()
        and x.numel() >= 131072
        and mean_mmk_enabled()
    ):
        acc = torch.empty(shape, dtype=torch.float32, device=x.device)
        with torch_device_fn.device(x.device):
            if M == 1:
                sum_flat_launch(x, acc.reshape(1), x.numel())
                handled = True
            else:
                handled = x.dtype == torch.bfloat16 and sum_rows16_launch(
                    x, acc.reshape(M), M, N
                )
            if handled:
                acc = acc / N
                out = acc if dtype == torch.float32 else acc.to(dtype)
                if not keepdim:
                    out = out.squeeze(dim)
                return out
    out = torch.empty(shape, dtype=dtype, device=x.device)
    grid = (M,)
    with torch_device_fn.device(x.device):
        if (
            x.is_contiguous()
            and mean_mmk_enabled()
            and mean_mmk_launch(x, out, M, N)
        ):
            # campaign 1014pm (wave5): multi-row-per-program kernels - the
            # short-row penalty was launch/setup amortization, not the reduce
            # itself; K rows per program gives 1.1x-5.8x over the legacy
            # routes (see mean_fast.py docstring). Kill: MEAN_MMK=0.
            pass
        elif x.is_contiguous() and N >= 2048 and N % 2048 == 0:
            # campaign 1011am: 2048-wide tiles keep tl.sum on the vectorized
            # side of the length-2048 cliff. Measured 1.2-1.3x over the
            # block_ptr loop on long-row shapes; short rows (N <= 1024) stay
            # on the old path (plain was slower there).
            mean_dim_kernel_plain[grid](x, out, N, TILE_N=2048)
        elif x.is_contiguous() and 512 <= N <= 1024 and N % 512 == 0:
            # campaign 1011pm: deterministic TILE_N=512 block_ptr route for
            # short rows (autotuner picks fluctuated, see kernel note).
            mean_dim_kernel_bp[grid](x, out, N, TILE_N=512)
        else:
            mean_dim_kernel[grid](x, out, M, N)
    if not keepdim:
        out = out.squeeze(dim)
    return out


def global_avg_pool(x, _output_size=None):
    return mean_dim(x, dim=[2, 3], keepdim=True)
