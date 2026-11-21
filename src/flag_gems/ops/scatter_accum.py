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
"""Atomic-free accumulate-scatter (scatter reduce add/multiply, scatter_add,
index_add).

spine-opt has no lowering for ``tt.atomic_rmw``: the pointer operand has to be
a ``tts.make_tptr`` value (affine offsets), and every atomic in this file used a
data-dependent offset, so the whole accumulate family failed to compile --
``scatter_(reduce="add")``, ``scatter_add_``, ``index_add_`` and
``gather_backward`` (which is scatter-add on zeros).

The fix here drops atomics entirely instead of looking for a supported form.
View a scatter along ``dim`` as ``(outer, K, inner)`` and iterate ``j`` over the
K axis *inside one program*: for a fixed ``j`` every lane owns a distinct
``(outer, inner)`` slot, so the target offsets of this iteration are pairwise
distinct and a plain load-add-store is race free. Duplicates across different
``j`` are handled by the loop itself, in order, which is exactly the sequential
semantics PyTorch documents for these ops.

Cost: K read-modify-write passes over the out slice instead of one atomic pass.
For the K that matters in training (gather/scatter along a short axis, 2-D
index_add) this is cheaper than the atomics would have been on this backend,
and it is deterministic.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

BLOCK = 256


@libentry()
@triton.jit
def _accum_dim_kernel(
    index_ptr,
    src_ptr,
    out_ptr,
    Nother,
    K,
    inner,
    Cd,
    IDX_1D: tl.constexpr,
    INNER1: tl.constexpr,
    IS_MUL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    pos = (pid * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    mask = pos < Nother
    if INNER1:
        # inner == 1: every lane is one (outer) group, no div/mod in offsets
        src_base = pos * K
        out_base = pos * Cd
    else:
        o = pos // inner
        i = pos - o * inner
        src_base = o * (K * inner) + i
        out_base = o * (Cd * inner) + i
    for j in range(0, K):
        if IDX_1D:
            c = tl.load(index_ptr + j).to(tl.int64)
        else:
            c = tl.load(index_ptr + src_base + j * inner, mask=mask, other=0).to(
                tl.int64
            )
        src_off = src_base + j * inner
        if INNER1:
            tgt = out_base + c
        else:
            tgt = out_base + c * inner
        v = tl.load(src_ptr + src_off, mask=mask, other=0)
        if IS_MUL:
            old = tl.load(out_ptr + tgt, mask=mask, other=1)
            tl.store(out_ptr + tgt, old * v, mask=mask)
        else:
            old = tl.load(out_ptr + tgt, mask=mask, other=0)
            tl.store(out_ptr + tgt, old + v, mask=mask)


def _numel(shape):
    n = 1
    for s in shape:
        n *= s
    return n


def _accum_into(out, dim, index, src, idx_1d, reduce):
    """out is contiguous and modified in place."""
    K = index.numel() if idx_1d else index.shape[dim]
    if K == 0 or out.numel() == 0:
        return
    Cd = out.shape[dim]
    if idx_1d:
        outer = _numel(out.shape[:dim])
        inner = _numel(out.shape[dim + 1 :])
    else:
        outer = _numel(index.shape[:dim])
        inner = _numel(index.shape[dim + 1 :])
    Nother = outer * inner
    if Nother == 0:
        return
    idx_c = index.contiguous()
    src_c = src.contiguous()
    grid = (triton.cdiv(Nother, BLOCK),)
    _accum_dim_kernel[grid](
        idx_c,
        src_c,
        out,
        Nother,
        K,
        inner,
        Cd,
        IDX_1D=idx_1d,
        INNER1=(inner == 1),
        IS_MUL=(reduce == "multiply"),
        BLOCK=BLOCK,
    )


def scatter_accum(inp, dim, index, src, reduce="add", out=None):
    """torch.scatter(inp, dim, index, src, reduce=...) without atomics."""
    logger.debug("GEMS SCATTER_ACCUM")
    if reduce not in ("add", "multiply"):
        raise NotImplementedError(reduce)
    # bf16 is fine here: the atomic path could not do it, plain load-add-store can.
    dim = dim % inp.ndim
    if out is None:
        out = inp.clone()
    # PyTorch allows src larger than index; FlagGems mirrors that with
    # as_strided(index.shape, src.stride()).
    src_strided = src.as_strided(index.shape, src.stride())
    rank = inp.ndim
    # index may be smaller than out on the non-dim axes; the scatter then only
    # touches the coordinate box index describes, and those coordinates are the
    # *index* coordinates, so the flat (outer, K, inner) form needs the box to
    # be dense. Take the box, accumulate in a contiguous copy, write it back.
    narrow = any(index.shape[k] != out.shape[k] for k in range(rank) if k != dim)
    if narrow:
        sl = tuple(
            slice(None) if k == dim else slice(0, index.shape[k]) for k in range(rank)
        )
        box = out[sl]
        tmp = box.contiguous()
        _accum_into(tmp, dim, index, src_strided, False, reduce)
        box.copy_(tmp)
    elif out.is_contiguous():
        _accum_into(out, dim, index, src_strided, False, reduce)
    else:
        tmp = out.contiguous()
        _accum_into(tmp, dim, index, src_strided, False, reduce)
        out.copy_(tmp)
    return out


def scatter_accum_(inp, dim, index, src, reduce="add"):
    return scatter_accum(inp, dim, index, src, reduce=reduce, out=inp)


def index_add_accum(inp, dim, index, src, alpha=1):
    """torch.index_add without atomics (index is 1-D along dim)."""
    logger.debug("GEMS INDEX_ADD_ACCUM")
    dim = dim % inp.ndim
    index = index.contiguous()
    src = src if alpha == 1 else src * alpha
    if inp.is_contiguous():
        _accum_into(inp, dim, index, src, True, "add")
    else:
        tmp = inp.contiguous()
        _accum_into(tmp, dim, index, src, True, "add")
        inp.copy_(tmp)
    return inp


def index_add_accum_out(inp, dim, index, src, alpha=1):
    out = inp.clone()
    index_add_accum(out, dim, index, src, alpha=alpha)
    return out
