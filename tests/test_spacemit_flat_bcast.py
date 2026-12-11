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

"""Regression tests for the SpacemiT true-broadcast mul row kernels.

A true broadcast -- neither operand has the output shape, e.g.
``(64,1) x (1,12544)`` -- used to take the common ND kernel, which derives
every element's address with a runtime int64 div/mod that PtrAnalysis
refuses to vectorize: 8.1 ms for 802816 f16 against 0.36 for a same-shape
multiply, 40.5 ms for (1024,4096) f16 and 85.2 ms for (65536,1)x(1,128).
wave216 gave every output row its own program; wave217 gives each program a
group of rows (two groups per slab), walks them with a runtime loop and hoists
an operand that is broadcast along the row dimension, which is the per-head
attention-mask case: (2,32,1024,128)x(2,32,1,128) f16 77.6 -> 2.1 ms.

The tests pin four things:

* the routing gates (``_bcast_layout``) accept what the kernels cover and
  reject what they do not: fewer than 64 columns, a strided or negative
  last-dim stride, mixed dtypes, same shapes, tiny outputs;
* the plan (``_bcast_plan``) splits rows into two groups and keeps a whole
  row per block, including the one-row and non-divisible cases;
* the bits match aten for every shape x dtype that does route, including
  NaN / inf / -0.0 payloads, int32, uneven row groups, strided rows and a
  last dim that is not a power of two;
* ``out=`` and in-place ``mul_`` take the same row kernel when the
  destination is dense and exactly the broadcast shape (including a
  destination that aliases an operand), and keep aten's results and error
  behaviour when the destination is strided, aliases a non-dense operand or
  has the wrong shape.

Assertions compare storage words (the f16/bf16 view as int16), not
``allclose``: a multiply has one IEEE rounding and must be bit-exact.
"""

import numpy as np
import pytest


def _spacemit():
    flag_gems = pytest.importorskip("flag_gems")
    if getattr(flag_gems, "vendor_name", None) != "spacemit":
        pytest.skip("SpacemiT backend not active")
    return flag_gems


def _backend_module():
    _spacemit()
    return pytest.importorskip("flag_gems.runtime.backend._spacemit.ops.mul")


def _np_tensor(shape, dt, seed, scale=1.0):
    import torch

    np_dt = {
        torch.float32: np.float32,
        torch.float16: np.float16,
        torch.bfloat16: np.float32,
        torch.int32: np.int32,
    }[dt]
    rng = np.random.default_rng(seed)
    arr = (rng.standard_normal(shape) * scale).astype(np_dt)
    t = torch.from_numpy(arr)
    if dt == torch.int32:
        return (t * 1000).to(torch.int32)
    return t.to(dt) if dt == torch.bfloat16 else t


def _words(t):
    import torch

    if t.dtype == torch.float32:
        return t.view(torch.int32)
    if t.dtype in (torch.float16, torch.bfloat16):
        return t.view(torch.int16)
    return t


def _assert_same(ref, got):
    import torch

    assert got.shape == ref.shape
    assert got.dtype == ref.dtype
    assert torch.equal(_words(ref), _words(got))


# (a shape, b shape): true broadcasts that route through the row kernel.
SHAPES = [
    ((64, 1), (1, 12544)),
    ((1, 12544), (64, 1)),
    ((64, 12544), (64, 1)),
    ((64, 12544), (1, 12544)),
    ((1024, 4096), (1, 4096)),
    ((2, 4096), (1, 4096)),
    ((2048, 1), (1, 2048)),
    ((2, 4, 56, 56), (1, 1, 56, 56)),
    ((2, 4, 56, 56), (1, 4, 1, 1)),
    ((8, 56, 56), (1, 56, 1)),
    ((12544,), (64, 12544)),
]


@pytest.mark.parametrize("shape_pair", SHAPES)
@pytest.mark.parametrize("dt", ["float32", "float16", "bfloat16", "int32"])
def test_bcast_row_matches_aten(shape_pair, dt):
    import torch

    flag_gems = _spacemit()
    shape_a, shape_b = shape_pair
    dtype = getattr(torch, dt)
    a = _np_tensor(shape_a, dtype, 11)
    b = _np_tensor(shape_b, dtype, 12)
    ref = torch.mul(a, b)
    with flag_gems.use_gems():
        got = torch.mul(a, b)
    _assert_same(ref, got)
    # the multiply alias takes the same route
    with flag_gems.use_gems():
        got2 = torch.multiply(a, b)
    _assert_same(ref, got2)


@pytest.mark.parametrize("dt", ["float32", "float16", "bfloat16"])
def test_bcast_row_special_values(dt):
    import torch

    flag_gems = _spacemit()
    dtype = getattr(torch, dt)
    a = torch.ones(64, 1, dtype=dtype)
    b = torch.ones(1, 12544, dtype=dtype)
    a[0, 0] = float("nan")
    a[1, 0] = float("inf")
    a[2, 0] = float("-inf")
    a[3, 0] = -0.0
    a[4, 0] = 1e-8
    b[0, 0] = float("nan")
    b[0, 1] = float("inf")
    b[0, 2] = -0.0
    b[0, 3] = -3.5
    ref = torch.mul(a, b)
    with flag_gems.use_gems():
        got = torch.mul(a, b)
    _assert_same(ref, got)


def test_bcast_row_route_accepts():
    """The kernel's own gate: shapes it must take, with the strides it assumes."""
    import torch

    mod = _backend_module()
    a = torch.empty(64, 1, dtype=torch.float16)
    b = torch.empty(1, 12544, dtype=torch.float16)
    lay = mod._bcast_layout(a, b)
    assert lay is not None
    out_shape, a_stride, b_stride = lay
    assert out_shape == (64, 12544)
    assert a_stride == (1, 0)      # row varies, column broadcast
    assert b_stride == (0, 1)      # column contiguous, row broadcast

    # a rank-1 operand broadcasts over the leading dim
    lay = mod._bcast_layout(torch.empty(12544, dtype=torch.float32),
                            torch.empty(64, 12544, dtype=torch.float32))
    assert lay is not None and lay[1] == (0, 1)

    # exactly at the size floor, with a wide row
    lay = mod._bcast_layout(torch.empty(4, 1, dtype=torch.float32),
                            torch.empty(1, 1024, dtype=torch.float32))
    assert lay is not None


def test_bcast_row_route_rejects_too_narrow():
    """Below 64 columns the per-row program count costs more than div/mod."""
    import torch

    mod = _backend_module()
    for cols in (1, 8, 16, 32, 63):
        a = torch.empty(4096, 1, dtype=torch.float16)
        b = torch.empty(1, cols, dtype=torch.float16)
        assert mod._bcast_layout(a, b) is None
        # and the value is still right through the common path
        ref = torch.mul(a, b)
        with _spacemit().use_gems():
            got = torch.mul(a, b)
        _assert_same(ref, got)


def test_bcast_row_route_rejects_strided_last_dim():
    import torch

    mod = _backend_module()
    a = torch.empty(64, 1, dtype=torch.float16)
    b = torch.empty(1, 25100, dtype=torch.float16)[:, ::2]
    assert b.stride()[-1] == 2
    assert mod._bcast_layout(a, b) is None
    ref = torch.mul(a, b)
    with _spacemit().use_gems():
        got = torch.mul(a, b)
    _assert_same(ref, got)

    # a non-contiguous row stride still routes (only the last dim is fixed)
    rows = torch.empty(128, 25100, dtype=torch.float16)[::2, :]
    assert rows.shape == (64, 25100) and rows.stride() == (50200, 1)
    assert mod._bcast_layout(a, rows) is not None
    ref = torch.mul(a, rows)
    with _spacemit().use_gems():
        got = torch.mul(a, rows)
    _assert_same(ref, got)


def test_bcast_row_route_rejects_mixed_dtype_and_same_shape():
    import torch

    mod = _backend_module()
    a = torch.empty(64, 1, dtype=torch.float16)
    b = torch.empty(1, 12544, dtype=torch.float32)
    assert mod._bcast_layout(a, b) is None
    ref = torch.mul(a, b)
    with _spacemit().use_gems():
        got = torch.mul(a, b)
    _assert_same(ref, got)
    assert got.dtype == torch.float32

    same = torch.empty(64, 12544, dtype=torch.float16)
    assert mod._bcast_layout(same, same) is None


def test_bcast_row_route_rejects_tiny_output():
    import torch

    mod = _backend_module()
    a = torch.empty(16, 1, dtype=torch.float16)
    b = torch.empty(1, 16, dtype=torch.float16)
    assert mod._bcast_layout(a, b) is None
    ref = torch.mul(a, b)
    with _spacemit().use_gems():
        got = torch.mul(a, b)
    _assert_same(ref, got)


def test_bcast_row_route_rejects_small_narrow_output():
    """25088 elements over 8 rows of 56: per-row launch beats the div/mod saved."""
    import torch

    mod = _backend_module()
    a = torch.empty(2, 4, 56, 56, dtype=torch.float16)
    b = torch.empty(1, 1, 56, 56, dtype=torch.float16)
    assert mod._bcast_layout(a, b) is None
    ref = torch.mul(a, b)
    with _spacemit().use_gems():
        got = torch.mul(a, b)
    _assert_same(ref, got)
    # the same element count with one wide row does route
    a2 = torch.empty(4, 1, dtype=torch.float16)
    b2 = torch.empty(1, 6272, dtype=torch.float16)
    assert 4 * 6272 == 25088
    assert mod._bcast_layout(a2, b2) is not None


def test_bcast_row_out_kwarg_uses_row_kernel():
    """out= has a dense destination: the row kernel writes it directly."""
    import torch

    flag_gems = _spacemit()
    mod = _backend_module()
    a = torch.randn(64, 1, dtype=torch.float16)
    b = torch.randn(1, 12544, dtype=torch.float16)
    ref = torch.empty(64, 12544, dtype=torch.float16)
    torch.mul(a, b, out=ref)
    with flag_gems.use_gems():
        got = torch.empty(64, 12544, dtype=torch.float16)
        assert mod._bcast_out_layout(a, b, got) is not None
        torch.mul(a, b, out=got)
    _assert_same(ref, got)


def test_bcast_row_out_kwarg_aliasing_operand():
    """out=a and out=b are elementwise, so the row kernel may write them."""
    import torch

    flag_gems = _spacemit()
    mod = _backend_module()
    a = torch.randn(64, 12544, dtype=torch.float16)
    b = torch.randn(1, 12544, dtype=torch.float16)
    ref = torch.mul(a, b)
    with flag_gems.use_gems():
        x = a.clone()
        assert mod._bcast_out_layout(x, b, x) is not None
        torch.mul(x, b, out=x)
        _assert_same(ref, x)
        y = b.clone().expand(64, 12544)  # not dense: must stay common
        assert mod._bcast_out_layout(a, b, y) is None


def test_bcast_row_out_kwarg_noncontiguous_out():
    """A strided destination is aten's job; the gate must refuse it."""
    import torch

    flag_gems = _spacemit()
    mod = _backend_module()
    a = torch.randn(64, 1, dtype=torch.float16)
    b = torch.randn(1, 12544, dtype=torch.float16)
    ref = torch.mul(a, b)
    with flag_gems.use_gems():
        big = torch.empty(64, 12544 * 2, dtype=torch.float16)
        view = big[:, ::2]
        assert not view.is_contiguous()
        assert mod._bcast_out_layout(a, b, view) is None
        torch.mul(a, b, out=view)
    _assert_same(ref, view)


INPLACE_SHAPES = [
    ((64, 12544), (1, 12544)),
    ((64, 12544), (64, 1)),
    ((4, 32, 512, 64), (4, 32, 512, 1)),
    ((2, 32, 1024, 128), (2, 32, 1, 128)),
]


@pytest.mark.parametrize("shape_pair", INPLACE_SHAPES)
@pytest.mark.parametrize("dt", ["float32", "float16"])
def test_bcast_row_inplace_matches_aten(shape_pair, dt):
    import torch

    flag_gems = _spacemit()
    mod = _backend_module()
    shape_x, shape_y = shape_pair
    dtype = getattr(torch, dt)
    x = _np_tensor(shape_x, dtype, 21)
    y = _np_tensor(shape_y, dtype, 22)
    ref = x.clone()
    ref.mul_(y)
    assert mod._bcast_out_layout(x, y, x) is not None
    with flag_gems.use_gems():
        got = x.clone()
        got.mul_(y)
    _assert_same(ref, got)


def test_bcast_row_inplace_rejects_noncontiguous_destination():
    """x.mul_(y) on a transposed x is legal in aten but not for this kernel."""
    import torch

    flag_gems = _spacemit()
    mod = _backend_module()
    base = torch.randn(12544, 64, dtype=torch.float16)
    x = base.t()
    y = torch.randn(1, 12544, dtype=torch.float16)
    ref = x.clone()
    ref.mul_(y)
    assert mod._bcast_out_layout(x, y, x) is None
    with flag_gems.use_gems():
        got = x.clone()
        got.mul_(y)
    _assert_same(ref, got)


def test_bcast_row_out_wrong_shape_raises():
    """out= with a non-broadcast shape must still raise from aten."""
    import torch

    flag_gems = _spacemit()
    a = torch.randn(64, 1, dtype=torch.float16)
    b = torch.randn(1, 12544, dtype=torch.float16)
    with flag_gems.use_gems():
        with pytest.raises(RuntimeError):
            torch.mul(a, b, out=torch.empty(64, 1, dtype=torch.float16))


def test_bcast_row_out_dtype_cast():
    """out= may be a wider/narrower dtype; aten casts on the store."""
    import torch

    flag_gems = _spacemit()
    a = torch.randn(64, 1, dtype=torch.float16)
    b = torch.randn(1, 12544, dtype=torch.float16)
    for dt in (torch.float32, torch.bfloat16):
        ref = torch.empty(64, 12544, dtype=dt)
        torch.mul(a, b, out=ref)
        with flag_gems.use_gems():
            got = torch.empty(64, 12544, dtype=dt)
            torch.mul(a, b, out=got)
        _assert_same(ref, got)
    # float result into an int destination is aten's error; keep raising.
    with flag_gems.use_gems():
        with pytest.raises(RuntimeError):
            torch.mul(a, b, out=torch.empty(64, 12544, dtype=torch.int32))


def test_bcast_row_scalar_out():
    """aten.mul.Scalar_out shares the entry: same row kernel, same bits."""
    import torch

    flag_gems = _spacemit()
    a = torch.randn(2, 32, 1024, 128, dtype=torch.float16)
    ref = torch.empty_like(a)
    torch.mul(a, 2.5, out=ref)
    with flag_gems.use_gems():
        got = torch.empty_like(a)
        torch.mul(a, 2.5, out=got)
    _assert_same(ref, got)



def test_bcast_row_rank_growth_still_raises():
    """In-place rank growth is aten's error; the gates must not swallow it."""
    import torch

    flag_gems = _spacemit()
    x = torch.randn(64, dtype=torch.float16)
    y = torch.randn(1, 12544, dtype=torch.float16)
    with flag_gems.use_gems():
        with pytest.raises(RuntimeError):
            x.mul_(y)


def test_bcast_row_block_cap():
    """The launch block: one row per block up to 16384 lanes, 8192 for f64."""
    import torch

    mod = _backend_module()
    assert mod._bcast_block(12544, 2, 64) == 16384
    assert mod._bcast_block(4096, 2, 1024) == 4096
    assert mod._bcast_block(128, 2, 65536) == 128
    assert mod._bcast_block(12544, 8, 64) == 8192
    # a two-row output cannot fill the cores with one block per row
    assert mod._bcast_block(4096, 2, 2) == 1024


def test_bcast_shape_matches_torch():
    """The local shape rule must agree with torch.broadcast_shapes."""
    import torch

    mod = _backend_module()
    pairs = [
        ((64, 1), (1, 12544)),
        ((2, 4, 56, 56), (1, 1, 56, 56)),
        ((12544,), (64, 12544)),
        ((3, 1, 5), (1, 3, 5)),
        ((1,), (1, 1)),
        ((2, 3), (3,)),
        ((1, 1), (5, 7)),
        ((2, 1, 3), (1, 4, 1)),
    ]
    for shape_a, shape_b in pairs:
        assert mod._bcast_shape(torch.empty(shape_a), torch.empty(shape_b)) == tuple(
            torch.broadcast_shapes(shape_a, shape_b)
        )
    assert mod._bcast_shape(torch.empty(2, 3), torch.empty(2, 4)) is None
    with pytest.raises(RuntimeError):
        with _spacemit().use_gems():
            torch.empty(2, 3) * torch.empty(2, 4)


def test_bcast_plan_row_groups():
    """Two row groups per slab, whole row per block, one row cannot be split."""
    mod = _backend_module()
    assert mod._bcast_plan((65536, 128), 2, 65536 * 128) == (32768, 128)
    assert mod._bcast_plan((1024, 4096), 2, 1024 * 4096) == (512, 4096)
    assert mod._bcast_plan((64, 12544), 2, 64 * 12544) == (32, 16384)
    assert mod._bcast_plan((2, 32, 1024, 128), 2, 2 * 32 * 1024 * 128) == (512, 128)
    # a single row cannot be split, and its row grid cannot fill the cores, so
    # the block chooser keeps shrinking it to its 1024-lane floor
    assert mod._bcast_plan((1, 4096), 2, 4096) == (1, 1024)
    # an odd row count still yields two groups, the second one shorter
    rpp, _ = mod._bcast_plan((5, 7, 333, 64), 2, 5 * 7 * 333 * 64)
    assert rpp == 167 and 2 * rpp - 333 == 1


# (a shape, b shape) per-head rows: the second-to-last dim broadcasts, which is
# what the kernel hoists, and the row count is not always even.
PER_HEAD = [
    ((2, 4, 256, 64), (2, 4, 1, 64)),
    ((2, 4, 256, 64), (1, 4, 256, 1)),
    ((5, 7, 333, 64), (5, 7, 1, 64)),
    ((2, 3, 129, 128), (2, 3, 1, 128)),
    ((3, 5, 1000, 96), (3, 5, 1, 96)),
    ((2, 3, 512, 128), (1, 1, 512, 128)),
]


@pytest.mark.parametrize("shape_pair", PER_HEAD)
@pytest.mark.parametrize("dt", ["float32", "float16"])
def test_per_head_row_broadcast(shape_pair, dt):
    import torch

    flag_gems = _spacemit()
    dtype = getattr(torch, dt)
    shape_a, shape_b = shape_pair
    a = _np_tensor(shape_a, dtype, 21)
    b = _np_tensor(shape_b, dtype, 22)
    ref = torch.mul(a, b)
    with flag_gems.use_gems():
        got = torch.mul(a, b)
    _assert_same(ref, got)


def test_bcast_rows_strided_row_step():
    """A row step that is not the row length still routes and stays exact."""
    import torch

    flag_gems = _spacemit()
    x = torch.randn(2, 4, 512, 64, dtype=torch.float16)
    a = x[:, :, ::2, :]
    b = torch.randn(2, 4, 1, 64, dtype=torch.float16)
    assert a.shape == (2, 4, 256, 64) and a.stride() == (131072, 32768, 128, 1)
    ref = torch.mul(a, b)
    with flag_gems.use_gems():
        got = torch.mul(a, b)
    _assert_same(ref, got)


def test_bcast_rows_single_row_slab():
    """A one-row output routes, with a single group and no second program."""
    import torch

    flag_gems = _spacemit()
    a = torch.randn(1, 4096, dtype=torch.float32)
    b = torch.randn(1, 1, dtype=torch.float32)
    ref = torch.mul(a, b)
    with flag_gems.use_gems():
        got = torch.mul(a, b)
    _assert_same(ref, got)
