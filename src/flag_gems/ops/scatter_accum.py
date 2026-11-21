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

The fix drops atomics entirely instead of looking for a supported form. View a
scatter along ``dim`` as ``(outer, K, inner)`` and iterate ``j`` over the K axis:
for a fixed ``j`` every lane owns a distinct ``(outer, inner)`` slot, so the
target offsets of this iteration are pairwise distinct and a plain
load-add-store is race free. Duplicates across different ``j`` are handled by
the loop itself, in order, which is exactly the sequential semantics PyTorch
documents for these ops.

wave120: the first version flattened ``(outer, inner)`` onto one program axis
and recovered the two with ``//`` and ``%``. PtrAnalysis cannot fold a div/mod
into an affine access ("addptr operand produced by an unsupported operation"),
so every load/store in the kernel was scalarised -- about 39 ns per element.
Putting the inner axis on ``program_id(0)`` and the outer axis on
``program_id(1)`` removes the div/mod, and for the 1-D index case
(``index_add``, ``embedding`` backward) the target row base becomes a scalar
again, so each j is a vectorised load-add-store of a whole row slice:
6.86 -> 0.94 ms at V=4096, D=512, K=1024. The 2-D index case still has a
per-lane target and stays scalar in its out access, but its index/src loads
become affine (1.3-1.4x).

``inner == 1`` (scatter along the last axis) keeps the original kernel: there
the parallelism lives on the outer axis, and lanes must be outer rows, so the
target is per-lane and the access stays scalar either way.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

BLOCK = 256  # outer lanes for the inner == 1 kernel
BLOCK_I = 256  # inner lanes for the (outer, inner) kernels
MAX_GRID_Y = 65535


@libentry()
@triton.jit
def _accum_last_kernel(
    index_ptr,
    src_ptr,
    out_ptr,
    Nother,
    K,
    Cd,
    IDX_1D: tl.constexpr,
    IS_MUL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """inner == 1: one lane per outer row, K in a loop."""
    pid = tl.program_id(0)
    pos = (pid * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    mask = pos < Nother
    src_base = pos * K
    out_base = pos * Cd
    for j in range(0, K):
        if IDX_1D:
            c = tl.load(index_ptr + j).to(tl.int64)
        else:
            c = tl.load(index_ptr + src_base + j, mask=mask, other=0).to(tl.int64)
        v = tl.load(src_ptr + src_base + j, mask=mask, other=0)
        tgt = out_base + c
        if IS_MUL:
            old = tl.load(out_ptr + tgt, mask=mask, other=1)
            tl.store(out_ptr + tgt, old * v, mask=mask)
        else:
            old = tl.load(out_ptr + tgt, mask=mask, other=0)
            tl.store(out_ptr + tgt, old + v, mask=mask)


@libentry()
@triton.jit
def _accum_rows_kernel(
    index_ptr,
    src_ptr,
    out_ptr,
    K,
    inner,
    Cd,
    BLOCK_I: tl.constexpr,
    IS_MUL: tl.constexpr,
):
    """inner > 1, 1-D index: the target row base is a scalar, so each j is a
    vectorised load-add-store of one whole (outer, inner) row slice."""
    pi = tl.program_id(0)
    po = tl.program_id(1)
    i = pi * BLOCK_I + tl.arange(0, BLOCK_I)
    mask = i < inner
    src_base = po * (K * inner) + i
    out_base = po * (Cd * inner) + i
    for j in range(0, K):
        c = tl.load(index_ptr + j).to(tl.int64)
        v = tl.load(src_ptr + src_base + j * inner, mask=mask, other=0)
        tgt = out_base + c * inner
        if IS_MUL:
            old = tl.load(out_ptr + tgt, mask=mask, other=1)
            tl.store(out_ptr + tgt, old * v, mask=mask)
        else:
            old = tl.load(out_ptr + tgt, mask=mask, other=0)
            tl.store(out_ptr + tgt, old + v, mask=mask)


@libentry()
@triton.jit
def _accum_dim2_kernel(
    index_ptr,
    src_ptr,
    out_ptr,
    K,
    inner,
    Cd,
    BLOCK_I: tl.constexpr,
    IS_MUL: tl.constexpr,
):
    """inner > 1, 2-D index: index/src loads are affine, the out access stays
    per-lane (data-dependent row) and is scalarised by PtrAnalysis."""
    pi = tl.program_id(0)
    po = tl.program_id(1)
    i = pi * BLOCK_I + tl.arange(0, BLOCK_I)
    mask = i < inner
    src_base = po * (K * inner) + i
    out_base = po * (Cd * inner) + i
    for j in range(0, K):
        c = tl.load(index_ptr + src_base + j * inner, mask=mask, other=0).to(
            tl.int64
        )
        v = tl.load(src_ptr + src_base + j * inner, mask=mask, other=0)
        tgt = out_base + c * inner
        if IS_MUL:
            old = tl.load(out_ptr + tgt, mask=mask, other=1)
            tl.store(out_ptr + tgt, old * v, mask=mask)
        else:
            old = tl.load(out_ptr + tgt, mask=mask, other=0)
            tl.store(out_ptr + tgt, old + v, mask=mask)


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
    """Fallback: (outer, inner) flattened on one program axis. Kept only for
    outer counts that do not fit a grid axis."""
    pid = tl.program_id(0)
    pos = (pid * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    mask = pos < Nother
    if INNER1:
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


def _block_i(inner):
    if inner >= BLOCK_I:
        return BLOCK_I
    b = 32
    while b < inner:
        b *= 2
    return b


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
    is_mul = reduce == "multiply"
    if inner == 1:
        grid = (triton.cdiv(Nother, BLOCK),)
        _accum_last_kernel[grid](
            idx_c,
            src_c,
            out,
            Nother,
            K,
            Cd,
            IDX_1D=idx_1d,
            IS_MUL=is_mul,
            BLOCK=BLOCK,
        )
        return
    if outer <= MAX_GRID_Y:
        blk = _block_i(inner)
        grid = (triton.cdiv(inner, blk), outer)
        kern = _accum_rows_kernel if idx_1d else _accum_dim2_kernel
        kern[grid](
            idx_c,
            src_c,
            out,
            K,
            inner,
            Cd,
            BLOCK_I=blk,
            IS_MUL=is_mul,
        )
        return
    _accum_dim_kernel[(triton.cdiv(Nother, BLOCK),)](
        idx_c,
        src_c,
        out,
        Nother,
        K,
        inner,
        Cd,
        IDX_1D=idx_1d,
        INNER1=False,
        IS_MUL=is_mul,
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


def index_put_accum_fast(inp, indices, values, accumulate):
    """Handle ``index_put_(accumulate=True)`` when the call is a single 1-D
    index on the leading dim, i.e. exactly ``index_add_(0, idx, values)``.

    The generic index_put kernel accumulates with tl.atomic_add, which
    spine-opt cannot lower, so those calls died in the compiler. This route
    reuses the atomic-free index_add kernel. Returns True when it handled the
    call; False leaves the caller on the original path (multi-dim index lists
    still need a sort/segmented reduction).
    """
    if not accumulate or len(indices) != 1:
        return False
    idx = indices[0]
    if idx is None or idx.ndim != 1 or not inp.is_contiguous():
        return False
    if idx.dtype not in (torch.int64, torch.int32, torch.int16, torch.int8):
        return False
    if idx.numel() == 0:
        return False
    if tuple(values.shape) != (idx.numel(),) + tuple(inp.shape[1:]):
        return False
    arr = idx.detach().cpu().numpy()
    if arr.min() < 0 or arr.max() >= inp.shape[0]:
        raise IndexError("index out of range for index_put_")
    index_add_accum(inp, 0, idx, values)
    return True
