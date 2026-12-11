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

"""Direct-kernel mul fast path for K3 (campaign 2026-10-12 pm).

The common mul implementation dispatches a hand-written kernel with
BLOCK_SIZE=1024 and unconditional masking, which measures ~7.0-7.5 ms for
4M f32 elements on K3 (2.6-3.1 ns/elem).  A direct BLOCK=8192 kernel without
the mask (when n % 8192 == 0) measures ~2.6 ms for the same workload
(1.5x-2.9x faster depending on shape); the masked variant covers the
tail.  The spine-triton nested dispatch path is *slower* for this kernel
(4.2 vs 2.6 ms), so no nested_dispatch is used here.

Numerics: elementwise x*y is bit-identical to the common path (single IEEE
rounding); the nomask variant only removes predicate overhead.

Fast path conditions: both operands tensors, same shape, same dtype in
{float32, float16, int32}, both contiguous, no complex - everything else
falls back to the common implementation (broadcast / scalar / bool / out=).

wave216: true broadcasts (neither operand has the output shape, e.g.
(64,1)x(1,12544)) no longer take the common ND kernel, whose per-element
int64 div/mod address math PtrAnalysis refuses to vectorize.  They run
mul_bcast_row_kernel: one output row per program, so the row index is a
program id and every address addend is either a scalar or the contiguous
column vector.  802816 f16 8.0 -> 0.40 ms end to end (0.35 in the kernel),
the same as a same-shape multiply of that size.

wave217: one program per row still pays the CPU driver's per-program cost on
every row (0.3-0.4 us), which is what made narrow rows -- per-head attention
masks, (B,H,S,D) against (B,H,1,D) with D=64/128 -- crawl at 3-4 GB/s.
mul_bcast_rows_kernel gives each program a group of rows (two groups per
output slab, the flat spot of the grid sweep) and walks it with a runtime
loop -- unrolling the loop compiles 4-8x slower for no run-time gain -- and
hoists the operand that is broadcast along the row dimension.  Same-process
A/B against the generic path: (2,32,1024,128)x(2,32,1,128) f16 77.6 -> 2.1 ms
(40.7 for the wave216 kernel), (65536,1)x(1,128) f16 85.5 -> 1.1 (19.6),
(4,32,512,64)x(4,32,512,1) f16 41.3 -> 3.7 (35.3), (1024,4096)x(1,4096)
40.9 -> 1.3 (2.5), (64,1)x(1,12544) 8.1 -> 0.34 (0.36).  Rows of 64 elements
stay at ~4-6 ms per 4M elements: the backend does not vectorize 128-byte rows
(a plain copy of them is 6.4 GB/s), which is a compiler property, not the
loop's.
"""

import os

import torch
import triton
import triton.language as tl

from flag_gems.ops.mul import mul as _common_mul, mul_ as _common_mul_
from flag_gems.ops.multiply import multiply as _common_multiply
from flag_gems.ops.multiply_ import multiply_ as _common_multiply_

_BLOCK = 8192
_MIN_N = 1 << 16
_FAST_DTYPES = (torch.float32, torch.float16, torch.int32)
# wave162: dtype set for the scalar-operand kernel (same-shape keeps _FAST_DTYPES)
_SCALAR_A_DTYPES = (torch.float32, torch.float16, torch.bfloat16, torch.int32)


def _fast_enabled() -> bool:
    """Fast path kill switches: FLAGGEMS_SPACEMIT_MUL_FAST=0 (this kernel only)
    or FLAGGEMS_SPACEMIT_NESTED=0 (global campaign "pure official" mode)."""
    return (
        os.environ.get("FLAGGEMS_SPACEMIT_MUL_FAST", "1") != "0"
        and os.environ.get("FLAGGEMS_SPACEMIT_NESTED", "1") != "0"
    )


@triton.jit
def mul_fast_kernel(x_ptr, y_ptr, o_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(x_ptr + offs)
    b = tl.load(y_ptr + offs)
    tl.store(o_ptr + offs, a * b)


@triton.jit
def mul_fast_kernel_masked(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    a = tl.load(x_ptr + offs, mask=m)
    b = tl.load(y_ptr + offs, mask=m)
    tl.store(o_ptr + offs, a * b, mask=m)


def _mul_launch(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    n = out.numel()
    if n == 0:
        return
    grid = (triton.cdiv(n, _BLOCK),)
    if n % _BLOCK == 0:
        mul_fast_kernel[grid](x, y, out, BLOCK=_BLOCK)
    else:
        mul_fast_kernel_masked[grid](x, y, out, n, BLOCK=_BLOCK)


def _fast_ok(a, b) -> bool:
    return (
        isinstance(a, torch.Tensor)
        and isinstance(b, torch.Tensor)
        and a.shape == b.shape
        and a.dtype == b.dtype
        and a.dtype in _FAST_DTYPES
        and a.is_contiguous()
        and b.is_contiguous()
        and a.numel() >= _MIN_N
        and a.device == b.device
    )


# wave161: a 0-dim tensor operand is a wrapped number for promotion, but the
# common implementation still runs it through pointwise_dynamic's broadcast
# machinery (rank-2 i64 addptr refused by PtrAnalysis): mul 16.8M f32 + 0-dim
# 153.3 ms against 7.1 for aten, 27.0 for the common path with a Python float.
# This kernel multiplies by the scalar directly.
@triton.jit
def mul_scalar_kernel(x_ptr, o_ptr, v, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(o_ptr + offs, tl.load(x_ptr + offs) * v)


@triton.jit
def mul_scalar_kernel_masked(x_ptr, o_ptr, v, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(o_ptr + offs, tl.load(x_ptr + offs, mask=m) * v, mask=m)


_SCT_DTYPES = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
)


def _py_scalar(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _one_elem_tensor(v) -> bool:
    """A rank>=1 tensor with one element, e.g. shape (1,) or (1,1,1,1).

    0-dim tensors are wrapped numbers for torch's promotion rules and are
    handled by the gates below.  A rank>=1 one-element tensor broadcasts the
    same way but is *not* a wrapped number: it takes part in promotion
    normally, so the product has to stay in the tensor operand's dtype (the
    caller checks that with torch.result_type).
    """
    return isinstance(v, torch.Tensor) and v.dim() > 0 and v.numel() == 1


def _scalar_ok(a, b) -> bool:
    if not (
        isinstance(a, torch.Tensor)
        # wave162: bf16 joins the scalar path only; the same-shape path keeps
        # _FAST_DTYPES.  bf16 x bf16 is exact in f32, so the f32 product and
        # one round to bf16 give aten's bits, and the generic mul is off by
        # 211k of 1M for a mixed 0-dim scalar anyway.
        and a.dtype in _SCALAR_A_DTYPES
        and a.is_contiguous()
        and a.numel() >= _MIN_N
    ):
        return False
    if isinstance(b, torch.Tensor):
        if b.numel() != 1 or b.dtype not in _SCT_DTYPES:
            return False
        # int tensor x float 0-dim stays int under wrapped-number promotion;
        # keep the dtype change (if any) on the generic path
        if a.dtype == torch.int32 and b.dtype != torch.int32:
            return False
        # wave215: a (1,)/(1,1,..) operand broadcasts like a scalar but is
        # not a wrapped number -- the product must stay in a.dtype, and the
        # broadcast must not grow past a's rank (in-place mul_ raises there).
        if _one_elem_tensor(b):
            if b.dim() > a.dim() or torch.result_type(a, b) != a.dtype:
                return False
        return True
    # wave162: a Python scalar went to the common mul path at 33.0 ms/16.8M f32
    # (6.7 through this kernel); only float tensors, since int32 x float promotes
    # to a float result the kernel's empty_like output would not carry.
    return _py_scalar(b) and a.dtype in (
        torch.float32,
        torch.float16,
        torch.bfloat16,
    )


def _sct_value(b, dtype, first=False):
    """Python value of the scalar operand for the direct kernel.

    For f16/bf16 tensors torch's two source forms do not agree, and the
    difference is visible whenever the scalar is not representable in the
    tensor dtype (probe w162/6, tensor with inf/65504 and scalar 1e-8):

    * scalar second: the value is consumed at f32 precision
      (mul(f16, 1e-8) leaves inf as inf, 65504 * 0.1 rounds to 6552);
    * scalar first: torch's scalar overload converts to the tensor dtype
      first (mul(1e-8, f16) gives inf * 0 = nan, 65504 * 0.1 rounds to 6548).

    f16 x f16 is exact in f32, so passing the f16-rounded constant still
    rounds once, the same as the f16 kernel.
    """
    if isinstance(b, torch.Tensor):
        v = b.item()
    else:
        v = b
    if first and dtype in (torch.float16, torch.bfloat16):
        return float(torch.tensor(v, dtype=dtype))
    return v


def _scalar_first_ok(a, b) -> bool:
    """A is a scalar (Python number, 0-dim tensor, or a one-element tensor of
    any rank), B is a float tensor on the direct kernel path.

    mul 16.8M f32 with the 0-dim first ran the broadcast pointwise path at
    154.9 ms against 6.7 for the direct kernel (probe w162/3); multiplication
    is commutative, so the tensor-side kernel applies as-is.

    wave215: a (1,)/(1,1,..) first operand hit the same broadcast path
    (mul 802816 f16 14-23 ms against 0.4 for a 0-dim scalar).  It is not a
    wrapped number, so promotion must land on B's dtype.
    """
    if not isinstance(b, torch.Tensor):
        return False
    if not (
        b.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and b.is_contiguous()
        and b.numel() >= _MIN_N
    ):
        return False
    if _py_scalar(a):
        return True
    if not (isinstance(a, torch.Tensor) and a.numel() == 1 and a.dtype in _SCT_DTYPES):
        return False
    if _one_elem_tensor(a):
        if a.dim() > b.dim() or torch.result_type(a, b) != b.dtype:
            return False
    return True


def _mul_scalar_launch(x: torch.Tensor, v, out: torch.Tensor) -> None:
    n = out.numel()
    if n == 0:
        return
    grid = (triton.cdiv(n, _BLOCK),)
    if n % _BLOCK == 0:
        mul_scalar_kernel[grid](x, out, v, BLOCK=_BLOCK)
    else:
        mul_scalar_kernel_masked[grid](x, out, v, n, BLOCK=_BLOCK)


# wave216: true broadcast (neither operand has the output shape).  The common
# path takes mul_broadcast_2d_kernel / mul_generic_nd_kernel, which derive
# every element's address with a runtime int64 div/mod; PtrAnalysis leaves
# those as tt.addptr of arith.divsi and refuses to vectorize the load/store
# (802816 f16: 8.1 ms, 0.1 GB/s).  Here the row index is a program id, so all
# the outer-dimension math is scalar, and the last dimension -- which the
# broadcast keeps at stride 0 or 1 -- stays a contiguous vector.  8.0 -> 0.40
# ms end to end, the same as a same-shape multiply of the same size.
_BCAST_DTYPES = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.float64,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
)
# Below 64 columns the row kernel loses either way -- with one program per row
# the program count costs more than the generic kernel's div/mod ((65536,1)x
# (1,16) f16 15.1 ms against 11.0), and the wave217 row loop cannot vectorize
# a 64-element row anyway.  64 and up wins or ties.
_BCAST_MIN_LAST = 64
_BCAST_MIN_NUMEL = 4096
# A small output with narrow rows does not pay for the per-row launch either:
# (2,4,56,56)x(1,1,56,56) f16 (25088 elements, 8 rows) is 0.74 -> 0.79 ms.
# Keep small narrow outputs on the common path; a wide last dim still routes
# at the size floor ((2,4096)x(1,4096) f16 0.39 -> 0.27).
_BCAST_SMALL_NUMEL = 1 << 15
_BCAST_SMALL_LAST = 1024
# wave217: each program walks a group of rows.  Two groups per output slab was
# the flat spot of the grid sweep on every shape tried -- 2 streams of ~4
# threads fill the eight cores and each stream is long and contiguous, which
# this core's prefetcher likes; 64 programs of 1024 rows is 1.7x slower and
# 8+ groups lose on every shape ((65536,1)x(1,128): 1.05 ms at 2 groups against
# 1.78 at 64, (4,32,512,64)x(4,32,512,1): 3.77 against 35.0).
_BCAST_ROW_GROUPS = 2


def _bcast_strides(shape, stride, out_shape):
    """Operand strides after broadcasting to out_shape (0 where size 1 grows)."""
    offset = len(out_shape) - len(shape)
    result = []
    for i, out_size in enumerate(out_shape):
        j = i - offset
        if j < 0:
            result.append(0)
        else:
            result.append(0 if shape[j] == 1 and out_size != 1 else stride[j])
    return tuple(result)


def _bcast_shape(a, b):
    """Broadcast shape without torch.broadcast_shapes (22 us/call on K3 -- more
    than the common kernel costs for a small tensor).  None when the shapes do
    not broadcast; the common path then raises the proper error."""
    na, nb = a.dim(), b.dim()
    ndim = max(na, nb)
    shape_a = a.shape
    shape_b = b.shape
    out = []
    for i in range(ndim):
        da = shape_a[i - ndim] if i >= ndim - na else 1
        db = shape_b[i - ndim] if i >= ndim - nb else 1
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            return None
    return tuple(out)


def _bcast_layout(a, b):
    """(out_shape, a_stride, b_stride) when the row kernel applies, else None.

    wave215 handled a one-element tensor as a scalar; this covers the real
    broadcasts left over, (64,1)x(1,12544) and friends.  Requirements: both
    operands are tensors of one dtype, the output is at least 2D with 64+
    columns and 4096+ elements, and each operand's last-dim stride is 0
    (broadcast) or 1 (contiguous).  Strided operands, mixed dtypes, tiny and
    small-narrow outputs stay on the common path.
    """
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        return None
    if a.dtype != b.dtype or a.dtype not in _BCAST_DTYPES or a.device != b.device:
        return None
    if a.shape == b.shape:
        return None
    out_shape = _bcast_shape(a, b)
    if out_shape is None:
        return None
    if len(out_shape) < 2 or out_shape[-1] < _BCAST_MIN_LAST:
        return None
    numel = 1
    for size in out_shape:
        numel *= size
    if numel < _BCAST_MIN_NUMEL or numel >= 2**31:
        return None
    if numel < _BCAST_SMALL_NUMEL and out_shape[-1] < _BCAST_SMALL_LAST:
        return None
    a_stride = _bcast_strides(tuple(a.shape), tuple(a.stride()), out_shape)
    b_stride = _bcast_strides(tuple(b.shape), tuple(b.stride()), out_shape)
    if a_stride[-1] not in (0, 1) or b_stride[-1] not in (0, 1):
        return None
    # int32 address math inside the kernel
    for s in a_stride + b_stride:
        if s >= 2**31 or s <= -(2**31):
            return None
    return out_shape, a_stride, b_stride


def _bcast_block(last, itemsize, outer):
    """One block per row when the row fits; 16384 lanes is the sweet spot for
    16/32-bit data, 8192 for 64-bit (16384 spills: (64,1)x(1,12544) f64 0.82
    -> 1.29 ms).  Shrink only when the row grid alone cannot fill the cores."""
    cap = 8192 if itemsize >= 8 else 16384
    blk = min(triton.next_power_of_2(last), cap)
    while blk > 1024 and outer * triton.cdiv(last, blk) < 32:
        blk //= 2
    return blk


@triton.jit
def mul_bcast_rows_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    NROWS,
    SHAPE: tl.constexpr,
    A_STRIDE: tl.constexpr,
    B_STRIDE: tl.constexpr,
    NDIM: tl.constexpr,
    A_SL: tl.constexpr,
    B_SL: tl.constexpr,
    A_STEP: tl.constexpr,
    B_STEP: tl.constexpr,
    RPP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program owns RPP consecutive rows of one output slab.

    grid = (outer slabs, row groups, column blocks).  The leading dims are
    decomposed with scalar div/mod on the program id (constexpr sizes, so they
    fold to shifts for the power-of-two shapes this is for); the row loop is a
    runtime loop -- unrolling it (tl.static_range) is 4-8x slower to compile
    and measured the same at run time.  Per row every address addend is either
    a scalar (A_STEP/B_STEP == 0, or a stride-0 last dim) or the contiguous
    column vector, which is what PtrAnalysis needs to vectorize.

    NROWS is the row count as a runtime argument: with it constexpr the
    compiler folds the loop bound for RPP >= NROWS, fully unrolls the loop and
    the kernel gets 3x slower ((4,32,512,64)x(4,32,512,1): 14.2 ms against
    4.9).
    """
    oidx = tl.program_id(0)
    grp = tl.program_id(1)
    blk = tl.program_id(2)
    last = SHAPE[NDIM - 1]
    cols = blk * BLOCK + tl.arange(0, BLOCK)
    m = cols < last
    rem = oidx
    a_base = 0
    b_base = 0
    for d in tl.static_range(NDIM - 3, -1, -1):
        idx = rem % SHAPE[d]
        rem = rem // SHAPE[d]
        a_base += idx * A_STRIDE[d]
        b_base += idx * B_STRIDE[d]
    # An operand broadcast along the row dim loads its one row vector once:
    # this is the per-head attention mask case, and it is what takes
    # (2,32,1024,128)x(2,32,1,128) f16 from 40.7 to 1.8 ms.
    if A_SL == 1 and A_STEP == 0:
        av = tl.load(a_ptr + a_base + cols, mask=m)
    if B_SL == 1 and B_STEP == 0:
        bv = tl.load(b_ptr + b_base + cols, mask=m)
    r0 = grp * RPP
    obase = oidx * (SHAPE[NDIM - 2] * last) + r0 * last
    n = tl.minimum(NROWS - r0, RPP)
    for i in range(0, n):
        r = r0 + i
        if A_SL == 1:
            if A_STEP == 0:
                a = av
            else:
                a = tl.load(a_ptr + a_base + r * A_STEP + cols, mask=m)
        else:
            a = tl.load(a_ptr + a_base + r * A_STEP)
        if B_SL == 1:
            if B_STEP == 0:
                b = bv
            else:
                b = tl.load(b_ptr + b_base + r * B_STEP + cols, mask=m)
        else:
            b = tl.load(b_ptr + b_base + r * B_STEP)
        tl.store(o_ptr + obase + i * last + cols, a * b, mask=m)


def _bcast_out_layout(a, b, out):
    """(out_shape, a_stride, b_stride) when ``out`` can take the row kernel.

    Same gates as ``_bcast_layout`` plus three checks on the destination:
    exact broadcast shape, contiguous, and a dtype the row kernel can store
    into.  The kernel writes ``out`` as a dense row-major buffer and Triton
    casts on the store, so an out of a different but castable dtype is fine
    (aten computes in the promotion dtype and casts on the store too).

    A destination that aliases an operand is only safe when that operand has
    the very same dense layout and dtype: element i is read before element i
    is written, so in-place is otherwise elementwise; a partial overlap, a
    strided operand or a dtype reinterpretation falls back to the common
    implementation.
    """
    if not isinstance(out, torch.Tensor):
        return None
    lay = _bcast_layout(a, b)
    if lay is None:
        return None
    out_shape = lay[0]
    if tuple(out.shape) != out_shape or not out.is_contiguous():
        return None
    if out.device != a.device:
        return None
    if out.dtype != a.dtype and not torch.can_cast(a.dtype, out.dtype):
        return None
    out_storage = out.untyped_storage().data_ptr()
    for t in (a, b):
        if t.untyped_storage().data_ptr() == out_storage:
            if (
                tuple(t.shape) != out_shape
                or not t.is_contiguous()
                or t.dtype != out.dtype
            ):
                return None
    return lay


def _dense_out_for(t, out) -> bool:
    """``out`` can receive an elementwise store of ``t`` (same shape, castable)."""
    return (
        isinstance(out, torch.Tensor)
        and tuple(out.shape) == tuple(t.shape)
        and out.is_contiguous()
        and out.device == t.device
        and (out.dtype == t.dtype or torch.can_cast(t.dtype, out.dtype))
    )


def _bcast_plan(out_shape, itemsize, numel):
    """(RPP, BLOCK) for one launch.

    BLOCK is a whole row where that fits (_bcast_block keeps its old choice);
    RPP splits the rows into _BCAST_ROW_GROUPS groups, one program each.
    """
    last = out_shape[-1]
    rows = out_shape[-2]
    outer = numel // (rows * last)
    blk = _bcast_block(last, itemsize, rows * outer)
    groups = min(_BCAST_ROW_GROUPS, rows)
    return max(1, -(-rows // groups)), blk


def _mul_bcast_launch(a, b, out, out_shape, a_stride, b_stride) -> None:
    last = out_shape[-1]
    rows = out_shape[-2]
    outer = out.numel() // (rows * last)
    rpp, blk = _bcast_plan(out_shape, out.element_size(), out.numel())
    grid = (outer, triton.cdiv(rows, rpp), triton.cdiv(last, blk))
    mul_bcast_rows_kernel[grid](
        a,
        b,
        out,
        rows,
        SHAPE=out_shape,
        A_STRIDE=a_stride,
        B_STRIDE=b_stride,
        NDIM=len(out_shape),
        A_SL=a_stride[-1],
        B_SL=b_stride[-1],
        A_STEP=a_stride[-2],
        B_STEP=b_stride[-2],
        RPP=rpp,
        BLOCK=blk,
        num_warps=1,
    )


def _mul_out_common(A, B, out):
    """aten.mul.out on the common path, including aten's dtype cast.

    The kernels store the promotion dtype, so an out tensor of a different
    (but castable) dtype -- f32 result into f64, f16, bf16, ... -- is computed
    into a temporary and written with a casting copy.  can_cast mirrors
    aten's rule exactly (checked over all dtype pairs); when it says no, the
    common path raises the dtype error in the usual way.
    """
    result_dtype = torch.result_type(A, B)
    if out.dtype != result_dtype:
        if not torch.can_cast(result_dtype, out.dtype):
            return _common_mul(A, B, out=out)
        result = _common_mul(A, B)
        out.copy_(result)
        return out
    return _common_mul(A, B, out=out)


def mul(A, B, *, out=None):
    if out is not None:
        if _fast_enabled():
            lay = _bcast_out_layout(A, B, out)
            if lay is not None:
                _mul_bcast_launch(A, B, out, *lay)
                return out
            if _fast_ok(A, B) and _dense_out_for(A, out):
                _mul_launch(A, B, out)
                return out
            if _scalar_first_ok(A, B) and _dense_out_for(B, out):
                _mul_scalar_launch(B, _sct_value(A, B.dtype, first=True), out)
                return out
            if _scalar_ok(A, B) and _dense_out_for(A, out):
                _mul_scalar_launch(A, _sct_value(B, A.dtype), out)
                return out
        return _mul_out_common(A, B, out)
    if _fast_enabled():
        if _fast_ok(A, B):
            o = torch.empty_like(A)
            _mul_launch(A, B, o)
            return o
        if _scalar_first_ok(A, B):
            o = torch.empty_like(B)
            _mul_scalar_launch(B, _sct_value(A, B.dtype, first=True), o)
            return o
        if _scalar_ok(A, B):
            o = torch.empty_like(A)
            _mul_scalar_launch(A, _sct_value(B, A.dtype), o)
            return o
        lay = _bcast_layout(A, B)
        if lay is not None:
            o = torch.empty(lay[0], device=A.device, dtype=A.dtype)
            _mul_bcast_launch(A, B, o, *lay)
            return o
    return _common_mul(A, B)


def mul_(A, B):
    if _fast_enabled():
        if _fast_ok(A, B):
            _mul_launch(A, B, A)
            return A
        if _scalar_ok(A, B):
            _mul_scalar_launch(A, _sct_value(B, A.dtype), A)
            return A
        # wave218: true broadcast in place, e.g. x *= mask[..., None, :].
        # The destination is A itself; _bcast_out_layout only accepts it when
        # A is dense and exactly the broadcast shape (aten raises otherwise).
        lay = _bcast_out_layout(A, B, A)
        if lay is not None:
            _mul_bcast_launch(A, B, A, *lay)
            return A
    return _common_mul_(A, B)


def multiply(A, B):
    """torch.multiply alias - route through the same fast path."""
    if _fast_enabled():
        if _fast_ok(A, B):
            o = torch.empty_like(A)
            _mul_launch(A, B, o)
            return o
        if _scalar_first_ok(A, B):
            o = torch.empty_like(B)
            _mul_scalar_launch(B, _sct_value(A, B.dtype, first=True), o)
            return o
        if _scalar_ok(A, B):
            o = torch.empty_like(A)
            _mul_scalar_launch(A, _sct_value(B, A.dtype), o)
            return o
        lay = _bcast_layout(A, B)
        if lay is not None:
            o = torch.empty(lay[0], device=A.device, dtype=A.dtype)
            _mul_bcast_launch(A, B, o, *lay)
            return o
    return _common_multiply(A, B)


def multiply_(A, B):
    if _fast_enabled():
        if _fast_ok(A, B):
            _mul_launch(A, B, A)
            return A
        if _scalar_ok(A, B):
            _mul_scalar_launch(A, _sct_value(B, A.dtype), A)
            return A
        lay = _bcast_out_layout(A, B, A)
        if lay is not None:
            _mul_bcast_launch(A, B, A, *lay)
            return A
    return _common_multiply_(A, B)
