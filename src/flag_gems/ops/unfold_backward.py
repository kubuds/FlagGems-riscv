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

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


# unfold_backward is col2im along one dim: grad_out[..., s*step + k, ...] +=
# grad_in[..., s, ..., k]. The window offset k is the only source of
# collisions, so a per-k pass writes pairwise distinct targets and needs no
# atomic: for a fixed k, (before, s, after) all map to distinct positions.
# spine-opt cannot lower tt.atomic_rmw at all, so this replaces the atomic_add
# version (and is not slower: one load-add-store per pass, no contention).


@triton.jit
def _unfold_backward_flat_kernel(
    grad_in_ptr,
    grad_out_ptr,
    Nq,
    prod_after,
    L,
    D,
    size,
    step,
    BLOCK: tl.constexpr,
):
    """General layout: one program handles BLOCK (before, s, after) triples."""
    pid = tl.program_id(0)
    q = (pid * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    mask = q < Nq
    after_lin = q % prod_after
    t1 = q // prod_after
    s = t1 % L
    before = t1 // L
    base_in = q * size
    base_out = (before * D + s * step) * prod_after + after_lin
    for k in range(0, size):
        v = tl.load(grad_in_ptr + base_in + k, mask=mask, other=0)
        t = base_out + k * prod_after
        old = tl.load(grad_out_ptr + t, mask=mask, other=0)
        tl.store(grad_out_ptr + t, old + v, mask=mask)


@triton.jit
def _unfold_backward_last_kernel(
    grad_in_ptr,
    grad_out_ptr,
    L,
    D,
    size,
    step,
    BLOCK: tl.constexpr,
):
    """prod_after == 1 common case: pid(1) is the outer index, no div/mod."""
    s = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    before = tl.program_id(1)
    mask = s < L
    base_in = (before * L + s) * size
    base_out = before * D + s * step
    for k in range(0, size):
        v = tl.load(grad_in_ptr + base_in + k, mask=mask, other=0)
        t = base_out + k
        old = tl.load(grad_out_ptr + t, mask=mask, other=0)
        tl.store(grad_out_ptr + t, old + v, mask=mask)


def unfold_backward(
    grad_in: torch.Tensor, input_sizes, dim: int, size: int, step: int
) -> torch.Tensor:
    logger.debug("GEMS UNFOLD BACKWARD")
    if step <= 0:
        raise ValueError("step must be > 0")

    if not isinstance(input_sizes, (list, tuple)):
        input_sizes = list(input_sizes)
    input_sizes = [int(s) for s in input_sizes]
    ndim = len(input_sizes)
    d = dim % ndim

    D = int(input_sizes[d])
    size = int(size)
    step = int(step)
    L = (D - size) // step + 1

    prod_after = 1
    for s_ in input_sizes[d + 1 :]:
        prod_after *= int(s_)
    before_total = 1
    for s_ in input_sizes[:d]:
        before_total *= int(s_)

    device = grad_in.device
    out_dtype = grad_in.dtype
    grad_out_f32 = torch.zeros(input_sizes, dtype=torch.float32, device=device)

    if grad_in.dtype is not torch.float32:
        grad_in = grad_in.float()
    if not grad_in.is_contiguous():
        grad_in = grad_in.contiguous()
    numel_in = grad_in.numel()
    if numel_in == 0 or size == 0 or L <= 0:
        return (
            grad_out_f32.to(out_dtype) if out_dtype is not torch.float32 else grad_out_f32
        )
    # Bound the walk by the layout implied by input_sizes, never by grad_in's
    # own numel: a caller that hands in a longer buffer must not make the
    # kernel write past grad_out.
    Nq = before_total * L * prod_after
    if numel_in < Nq * size:
        raise ValueError(
            f"unfold_backward: grad has {numel_in} elements, expected at least "
            f"{Nq * size} for input_sizes={input_sizes}, dim={d}, size={size}, step={step}"
        )

    BLOCK = 128
    if prod_after == 1:
        grid = (triton.cdiv(L, BLOCK), before_total)
        _unfold_backward_last_kernel[grid](
            grad_in, grad_out_f32, L, D, size, step, BLOCK=BLOCK
        )
    else:
        grid = (triton.cdiv(Nq, BLOCK),)
        _unfold_backward_flat_kernel[grid](
            grad_in,
            grad_out_f32,
            Nq,
            prod_after,
            L,
            D,
            size,
            step,
            BLOCK=BLOCK,
        )

    if out_dtype is not torch.float32:
        return grad_out_f32.to(out_dtype)
    return grad_out_f32
