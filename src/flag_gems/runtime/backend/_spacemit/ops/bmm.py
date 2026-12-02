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

from flag_gems import runtime
from flag_gems.fused import outer  # noqa: E402
from flag_gems.ops import mul  # noqa: E402
from flag_gems.utils import libentry, libtuner

from .lowp_gemm import LOWP_DTYPES, cast_dtype

logger = logging.getLogger(__name__)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("bmm_spacemit"),
    key=["M", "N", "K"],
)
@triton.jit
def bmm_kernel(
    A,
    B,
    O,
    M,
    N,
    K,
    stride_ab,
    stride_am,
    stride_ak,
    stride_bb,
    stride_bk,
    stride_bn,
    stride_cb,
    stride_cm,
    stride_cn,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    EVEN_K: tl.constexpr,
    TILE_K: tl.constexpr,
    MICRO_M: tl.constexpr,
    MICRO_K: tl.constexpr,
    MICRO_N: tl.constexpr,
    SUB_BLK_K: tl.constexpr,
):
    pidx = tl.program_id(0)
    pidy = tl.program_id(1)
    pid_b = tl.program_id(2)

    pid_m = pidx
    pid_n = pidy

    block_m = pid_m * TILE_M
    block_n = pid_n * TILE_N

    offset_a = pid_b * stride_ab
    offset_b = pid_b * stride_bb
    offset_o = pid_b * stride_cb

    a_ptr = tl.make_block_ptr(
        A + offset_a,
        shape=(M, K),
        strides=(stride_am, stride_ak),
        offsets=(block_m, 0),
        block_shape=(TILE_M, TILE_K),
        order=(1, 0),
    )

    b_ptr = tl.make_block_ptr(
        B + offset_b,
        shape=(K, N),
        strides=(stride_bk, stride_bn),
        offsets=(0, block_n),
        block_shape=(TILE_K, TILE_N),
        order=(1, 0),
    )

    o_ptr = tl.make_block_ptr(
        O + offset_o,
        shape=(M, N),
        strides=(stride_cm, stride_cn),
        offsets=(block_m, block_n),
        block_shape=(TILE_M, TILE_N),
        order=(1, 0),
    )

    if EVEN_K:
        a_descriptor_load = smt.descriptor_load(a_ptr, (0, 0))
        a = smt.view(a_descriptor_load, (0, 0), (TILE_M, TILE_K), (MICRO_M, MICRO_K))
        b_descriptor_load = smt.descriptor_load(b_ptr, (0, 0))
        b = smt.view(b_descriptor_load, (0, 0), (TILE_K, TILE_N), (MICRO_K, MICRO_N))
        acc = smt.dot(a, b)
    else:
        acc = tl.zeros((TILE_M, TILE_N), dtype=A.type.element_ty)
        acc = smt.view(acc, (0, 0), (TILE_M, TILE_N), (MICRO_M, MICRO_N))
        sub_num = (K + SUB_BLK_K - 1) // SUB_BLK_K
        for k in tl.range(0, sub_num):
            a_descriptor_load = smt.descriptor_load(a_ptr, (0, 0))
            a = smt.view(
                a_descriptor_load,
                (0, k * SUB_BLK_K),
                (TILE_M, SUB_BLK_K),
                (MICRO_M, MICRO_K),
            )
            b_descriptor_load = smt.descriptor_load(b_ptr, (0, 0))
            b = smt.view(
                b_descriptor_load,
                (k * SUB_BLK_K, 0),
                (SUB_BLK_K, TILE_N),
                (MICRO_K, MICRO_N),
            )
            acc += smt.dot(a, b)
    acc = smt.view(acc, (0, 0), (TILE_M, TILE_N), (1, 1))

    c = acc.to(o_ptr.dtype.element_ty)

    tl.store(o_ptr, c, boundary_check=(0, 1))


@triton.jit
def bmm_chunked_kernel(
    A,
    B,
    O,
    M,
    N,
    K,
    stride_ab,
    stride_am,
    stride_ak,
    stride_bb,
    stride_bk,
    stride_bn,
    stride_cb,
    stride_cm,
    stride_cn,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    MICRO_M: tl.constexpr,
    MICRO_K: tl.constexpr,
    MICRO_N: tl.constexpr,
):
    """Small-M bmm: fixed small tiles, K walked in TILE_K chunks.

    wave176: the tuned kernel loads the whole K panel per program (TILE_K =
    next_pow2(K)), which is 128x1024 f32 = 512 KB for the wgrad shape and
    leaves the dot pipeline with nothing to overlap.  A 16x64 tile walked in
    256-wide K chunks keeps each panel in TCM and runs 2.07x faster there
    (40.8 -> 19.7 ms on 16x64x576x1024, 61 GFLOPS vs a 122 GFLOPS backend
    peak).  TILE_K always divides K, so no partial chunk reaches the
    descriptor load.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    a_ptr = tl.make_block_ptr(
        A + pid_b * stride_ab,
        shape=(M, K),
        strides=(stride_am, stride_ak),
        offsets=(pid_m * TILE_M, 0),
        block_shape=(TILE_M, TILE_K),
        order=(1, 0),
    )
    b_ptr = tl.make_block_ptr(
        B + pid_b * stride_bb,
        shape=(K, N),
        strides=(stride_bk, stride_bn),
        offsets=(0, pid_n * TILE_N),
        block_shape=(TILE_K, TILE_N),
        order=(1, 0),
    )
    o_ptr = tl.make_block_ptr(
        O + pid_b * stride_cb,
        shape=(M, N),
        strides=(stride_cm, stride_cn),
        offsets=(pid_m * TILE_M, pid_n * TILE_N),
        block_shape=(TILE_M, TILE_N),
        order=(1, 0),
    )

    acc = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)
    acc = smt.view(acc, (0, 0), (TILE_M, TILE_N), (MICRO_M, MICRO_N))
    for _ in tl.range(0, tl.cdiv(K, TILE_K)):
        a_descriptor_load = smt.descriptor_load(a_ptr, (0, 0))
        a = smt.view(a_descriptor_load, (0, 0), (TILE_M, TILE_K), (MICRO_M, MICRO_K))
        b_descriptor_load = smt.descriptor_load(b_ptr, (0, 0))
        b = smt.view(b_descriptor_load, (0, 0), (TILE_K, TILE_N), (MICRO_K, MICRO_N))
        acc += smt.dot(a, b)
        a_ptr = tl.advance(a_ptr, (0, TILE_K))
        b_ptr = tl.advance(b_ptr, (TILE_K, 0))

    acc = smt.view(acc, (0, 0), (TILE_M, TILE_N), (1, 1))
    c = acc.to(o_ptr.dtype.element_ty)
    tl.store(o_ptr, c, boundary_check=(0, 1))


def _bmm_chunk_tiles(A, M, N, K):
    """Tiles for the small-M chunked kernel, or None to keep the tuned one."""
    if os.environ.get("FLAGGEMS_SPACEMIT_BMM_CHUNK", "1") == "0":
        return None
    if A.dtype is not torch.float32 or M > 64 or N < 32 or K < 32:
        return None
    tile_m = 16 if M >= 16 else 8
    tile_n = 64 if N >= 64 else triton.next_power_of_2(N)
    tile_k = triton.next_power_of_2(K)
    if tile_k > 256:
        div = 256
        while div > 32 and K % div:
            div //= 2
        # odd K (e.g. 71) has no power-of-two chunk; one panel like before
        tile_k = div if K % div == 0 else tile_k
    if tile_k == triton.next_power_of_2(K) and N > 2048:
        # no chunking happens and N is wide: the tuned 64/128-wide tile
        # amortizes the per-program B panel better (measured 0.93x here)
        return None
    return tile_m, tile_n, tile_k


def _bmm_chunked(A, B, out, M, N, K, batch, tiles):
    tile_m, tile_n, tile_k = tiles
    grid = (triton.cdiv(M, tile_m), triton.cdiv(N, tile_n), batch)
    bmm_chunked_kernel[grid](
        A,
        B,
        out,
        M,
        N,
        K,
        A.stride(0),
        A.stride(1),
        A.stride(2),
        B.stride(0),
        B.stride(1),
        B.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        TILE_M=tile_m,
        TILE_N=tile_n,
        TILE_K=tile_k,
        MICRO_M=8,
        MICRO_K=32,
        MICRO_N=32,
    )
    return out


def _bmm_lowp(A, B, out=None):
    """f16/bf16 bmm through the f32 packed kernel; smt only lowers f32 tiles."""
    Af = cast_dtype(A, torch.float32)
    Bf = cast_dtype(B, torch.float32)
    Cf = bmm(Af, Bf)
    return cast_dtype(Cf, A.dtype if out is None else out.dtype, out=out)


def bmm(A, B):
    logger.debug("GEMS_SPACEMIT BMM")
    if A.dtype in LOWP_DTYPES or B.dtype in LOWP_DTYPES:
        return _bmm_lowp(A, B)
    batch, M, K = A.shape
    _, _, N = B.shape
    if A.stride(0) > 1 and A.stride(1) > 1:
        A = A.contiguous()
    if B.stride(0) > 1 and B.stride(1) > 1:
        B = B.contiguous()
    out = torch.empty((batch, M, N), dtype=A.dtype, device=A.device)

    if K == 1 and batch == 1:
        vec_a = A[0, :, 0]
        vec_b = B[0, 0, :]
        result = outer(vec_a, vec_b)
        return result.unsqueeze(0)

    if K == 1:
        return mul(A, B)

    tiles = _bmm_chunk_tiles(A, M, N, K)
    if tiles is not None:
        return _bmm_chunked(A, B, out, M, N, K, batch, tiles)

    def grid_fn(meta):
        return (
            triton.cdiv(meta["M"], meta["TILE_M"]),
            triton.cdiv(meta["N"], meta["TILE_N"]),
            batch,
        )

    TILE_K = triton.next_power_of_2(K)
    SUB_BLK_K = min(1024, TILE_K)

    bmm_kernel[grid_fn](
        A,
        B,
        out,
        M,
        N,
        K,
        A.stride(0),
        A.stride(1),
        A.stride(2),
        B.stride(0),
        B.stride(1),
        B.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        TILE_K=TILE_K,
        SUB_BLK_K=SUB_BLK_K,
    )
    return out


def bmm_out(A, B, out):
    logger.debug("GEMS_SPACEMIT BMM_OUT")
    if A.dtype in LOWP_DTYPES or B.dtype in LOWP_DTYPES:
        return _bmm_lowp(A, B, out=out)
    batch, M, K = A.shape
    _, _, N = B.shape
    if A.stride(0) > 1 and A.stride(1) > 1:
        A = A.contiguous()
    if B.stride(0) > 1 and B.stride(1) > 1:
        B = B.contiguous()

    if K == 1 and batch == 1:
        vec_a = A[0, :, 0]
        vec_b = B[0, 0, :]
        result = outer(vec_a, vec_b)
        return result.unsqueeze(0)

    if K == 1:
        return mul(A, B)

    tiles = _bmm_chunk_tiles(A, M, N, K)
    if tiles is not None:
        return _bmm_chunked(A, B, out, M, N, K, batch, tiles)

    def grid_fn(meta):
        return (
            triton.cdiv(meta["M"], meta["TILE_M"]),
            triton.cdiv(meta["N"], meta["TILE_N"]),
            batch,
        )

    TILE_K = triton.next_power_of_2(K)
    SUB_BLK_K = min(1024, TILE_K)

    bmm_kernel[grid_fn](
        A,
        B,
        out,
        M,
        N,
        K,
        A.stride(0),
        A.stride(1),
        A.stride(2),
        B.stride(0),
        B.stride(1),
        B.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        TILE_K=TILE_K,
        SUB_BLK_K=SUB_BLK_K,
    )
    return out
