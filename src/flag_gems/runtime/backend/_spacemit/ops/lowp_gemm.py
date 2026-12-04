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
"""Low-precision GEMM helpers for the spacemit backend.

The smt (packed matrix-engine) kernels only lower f32 tiles: an f16/bf16
launch aborts in spine-opt with exit 134 for every shape.  Instead of a second
kernel family, low-precision matmuls cast both operands to f32 with the copy
kernel below, run the existing f32 packed kernel, then cast the result back.
f32 accumulation is also what torch's CPU f16 matmul does, so the numerics
match the reference.

The cast has to be a Triton kernel: aten::to on a 512x512 f16 tensor costs
3.14 ms on this stack (0.18 ms here), which would dominate the GEMM.
"""

import os

import torch
import triton
import triton.language as tl

LOWP_DTYPES = (torch.float16, torch.bfloat16)


@triton.jit
def _cast_kernel(src_ptr, dst_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(src_ptr + offs, mask=mask, other=0.0)
    tl.store(dst_ptr + offs, x.to(dst_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _cast2d_kernel(src_ptr, dst_ptr, M, N, stride_m, stride_n,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    x = tl.load(src_ptr + rm[:, None] * stride_m + rn[None, :] * stride_n,
                mask=mask, other=0.0)
    tl.store(dst_ptr + rm[:, None] * N + rn[None, :],
             x.to(dst_ptr.dtype.element_ty), mask=mask)


def cast_dtype(src, dtype, out=None):
    """Elementwise cast; 2-D strided sources (e.g. weight.t()) go through a
    2-D kernel, because aten::contiguous costs milliseconds on this stack."""
    if out is None:
        out = torch.empty(src.shape, dtype=dtype, device=src.device)
    elif not out.is_contiguous():
        # Rare: aten out= tensors are contiguous.  Fill through a scratch tensor.
        out.copy_(cast_dtype(src, dtype))
        return out
    if src.is_contiguous():
        n = src.numel()
        if n:
            grid = lambda meta: (triton.cdiv(n, meta["BLOCK"]),)
            _cast_kernel[grid](src, out, n, BLOCK=4096)
        return out
    if src.dim() == 2:
        M, N = src.shape
        if M and N:
            grid = lambda meta: (
                triton.cdiv(M, meta["BLOCK_M"]),
                triton.cdiv(N, meta["BLOCK_N"]),
            )
            _cast2d_kernel[grid](src, out, M, N, src.stride(0), src.stride(1),
                                 BLOCK_M=64, BLOCK_N=64)
        return out
    if (
        src.dim() == 3
        and src.stride(1) == 1
        and src.stride(2) != 1
        and 0 < src.shape[0] <= 1024
        # one launch per sample: only worth it when each sample is big enough
        and src.numel() >= 4096 * src.shape[0]
        and os.environ.get("FLAGGEMS_SPACEMIT_CAST_BATCHED", "1") != "0"
    ):
        # wave182: a batched transpose view (cols.transpose(1, 2) in the lowp
        # bmm path).  aten::contiguous runs at 0.38 GB/s on this stack (147 ms
        # for 16x1024x576 f16); one 2-D cast kernel per sample is 4.3x faster
        # and fills the identical contiguous buffer, so downstream numerics do
        # not change.
        for i in range(src.shape[0]):
            cast_dtype(src[i], dtype, out=out[i])
        return out
    return cast_dtype(src.contiguous(), dtype, out=out)
