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

"""Regression tests for the SpacemiT broadcast ``where`` kernel (wave157).

Two shapes used to fall back to the generic pointwise path:

* a column-constant condition, ``where(c(N,1), x, y)``: the byte plane had to be
  expanded before the select, because a select driven by a scalar-derived
  predicate runs at ~1.5 GB/s on this backend (11 ms of pure expansion at 16.8M
  elements).  ``_where_nd_kernel`` replaces the select with a bit-select
  ``out = b ^ ((a ^ b) & -c)``, which needs an integer splat instead of a
  predicate splat and is exact for every bit pattern, including NaN payloads
  and -0.0.
* rank-3/4 channel broadcasts, ``where(c(B,1,H,W), x, y)``: no single row
  stride exists, so the (rows, cols) model could not express them.

The kernel folds the trailing output dims into one column block, splits the row
index into up to three levels with per-tensor strides, and walks R rows per
program in a runtime loop (a static unroll of R > ~16 is 5-7x slower here).

Inputs come from numpy: ``torch.randn`` is itself a gems op, so a re-seeded
torch generator does not reproduce a reference run.
"""

import numpy as np
import pytest


def _spacemit():
    flag_gems = pytest.importorskip("flag_gems")
    if getattr(flag_gems, "vendor_name", None) != "spacemit":
        pytest.skip("SpacemiT backend not active")
    return flag_gems


def _np_pair(shape, dt, seed):
    import torch

    np_dt = np.float32 if dt == torch.float32 else np.float16
    rng = np.random.default_rng(seed)
    a = torch.from_numpy(rng.standard_normal(shape).astype(np_dt))
    b = torch.from_numpy(rng.standard_normal(shape).astype(np_dt))
    return a, b


def _assert_bit_equal(ref, got):
    import torch

    assert got.shape == ref.shape
    assert torch.equal(ref.nan_to_num(0.0), got.nan_to_num(0.0))
    assert bool(((ref != ref) == (got != got)).all())


def _run(cases, dtype, seed):
    """Build (cond, x, y) triples, take aten references, then check gems."""
    import torch

    flag_gems = _spacemit()
    built = []
    for cshape, xs, ys in cases:
        x, _ = _np_pair(xs, dtype, seed)
        y, _ = _np_pair(ys, dtype, seed + 1)
        rng = np.random.default_rng(seed + 2)
        c = torch.from_numpy(rng.standard_normal(cshape) > 0)
        built.append((c, x, y, torch.where(c, x, y)))
    with flag_gems.use_gems():
        for c, x, y, ref in built:
            _assert_bit_equal(ref, torch.where(c, x, y))


@pytest.mark.parametrize(
    "shape",
    [
        (4096, 4096),
        (16384, 1024),
        (65536, 256),
        (8192, 64),
        (4096, 100),
        (2048, 2049),
        (16384, 32),
        (65536, 16),
    ],
)
@pytest.mark.parametrize("dt", ["float32", "float16"])
def test_where_column_constant(shape, dt):
    """where(c(N,1), x, y) is bit-exact for any column count."""
    import torch

    dtype = getattr(torch, dt)
    rows, cols = shape
    cases = [
        ((rows, 1), shape, shape),           # strided (N,1) condition
        ((rows, 1), (rows, 1), shape),       # row-constant self -> scalar load
        ((rows, 1), shape, (rows, 1)),       # row-constant other
    ]
    _run(cases, dtype, 41)

    # explicit contiguous (N,1) condition
    c = torch.from_numpy(np.random.default_rng(43).standard_normal((rows, 1)) > 0)
    x, _ = _np_pair(shape, dtype, 44)
    y, _ = _np_pair(shape, dtype, 45)
    ref = torch.where(c, x, y)
    flag_gems = _spacemit()
    with flag_gems.use_gems():
        _assert_bit_equal(ref, torch.where(c.contiguous(), x, y))


@pytest.mark.parametrize("dt", ["float32", "float16"])
def test_where_channel_broadcast_4d(dt):
    """where(c(B,1,H,W), x, y) and the symmetric x/y broadcasts."""
    import torch

    dtype = getattr(torch, dt)
    shape = (2, 64, 64, 64)
    xf, _ = _np_pair(shape, dtype, 46)
    yf, _ = _np_pair(shape, dtype, 47)
    xr, _ = _np_pair((2, 1, 64, 64), dtype, 48)
    yr, _ = _np_pair((2, 1, 64, 64), dtype, 49)
    c_full = xf > 0
    c_row = xr > 0
    cases = [
        (c_row, xf, yf),
        (c_row[:, :1, :1, :1], xf, yf),
        (c_full[:1], xf, yf),
        (c_full, xr, yf),
        (c_full, xf, yr),
        (c_row, xr, yr),
    ]
    refs = [torch.where(c, x, y) for c, x, y in cases]
    flag_gems = _spacemit()
    with flag_gems.use_gems():
        for (c, x, y), ref in zip(cases, refs):
            _assert_bit_equal(ref, torch.where(c, x, y))


@pytest.mark.parametrize("dt", ["float32", "float16"])
def test_where_channel_broadcast_3d(dt):
    """where(c(B,1,N), x, y): narrow rows go through the same kernel."""
    import torch

    dtype = getattr(torch, dt)
    x, _ = _np_pair((8, 256, 256), dtype, 47)
    y, _ = _np_pair((8, 256, 256), dtype, 48)
    c = x > 0
    cases = [(c[:, :1, :], x, y), (c[:, :1, :], x[:, :1, :], y), (c, x[:, :1, :], y)]
    refs = [torch.where(a, b, d) for a, b, d in cases]
    flag_gems = _spacemit()
    with flag_gems.use_gems():
        for (a, b, d), ref in zip(cases, refs):
            _assert_bit_equal(ref, torch.where(a, b, d))


@pytest.mark.parametrize("dt", ["float32", "float16"])
def test_where_special_values(dt):
    """-0.0, inf and NaN payloads survive the bit-select untouched."""
    import torch

    dtype = getattr(torch, dt)
    np_dt = np.float32 if dtype == torch.float32 else np.float16
    cols = [0.0, -0.0, np.inf, -np.inf, np.nan, 1.0, -1.0]
    x = torch.from_numpy(np.tile(np.array(cols, dtype=np_dt), (256, 1)))
    y, _ = _np_pair((256, len(cols)), dtype, 49)
    c = torch.zeros(256, 1, dtype=torch.bool)
    c[::2] = True
    ref = torch.where(c, x, y)
    flag_gems = _spacemit()
    with flag_gems.use_gems():
        got = torch.where(c, x, y)
    _assert_bit_equal(ref, got)
    assert bool((torch.signbit(ref) == torch.signbit(got)).all())


def test_where_nd_out_and_fallbacks(monkeypatch):
    """out= writes the same bits; strided input and the kill switch stay exact."""
    import torch

    x, _ = _np_pair((4096, 4096), torch.float32, 50)
    y, _ = _np_pair((4096, 4096), torch.float32, 51)
    c = torch.from_numpy(np.random.default_rng(52).standard_normal((4096, 1)) > 0)
    ref = torch.where(c, x, y)
    flag_gems = _spacemit()

    out = torch.empty_like(x)
    with flag_gems.use_gems():
        torch.where(c, x, y, out=out)
    _assert_bit_equal(ref, out)

    # transposed operand -> generic path, still correct
    ref2 = torch.where(c, x.t(), y)
    with flag_gems.use_gems():
        _assert_bit_equal(ref2, torch.where(c, x.t(), y))

    # kill switch: the wave156 route must stay correct
    monkeypatch.setenv("FLAGGEMS_SPACEMIT_WHERE_ND", "0")
    with flag_gems.use_gems():
        _assert_bit_equal(ref, torch.where(c, x, y))


@pytest.mark.parametrize(
    "shape",
    [(16384, 32), (65536, 16), (1000, 32), (777, 32), (777, 16)],
)
@pytest.mark.parametrize("dt", ["float32", "float16"])
def test_where_narrow_rows_out(shape, dt):
    """Narrow rows (16-32 columns) take the expanded-condition flat select;
    out= must write the same bits, and the nd kill switch must stay exact."""
    import torch

    dtype = getattr(torch, dt)
    rows, cols = shape
    x, _ = _np_pair(shape, dtype, 53)
    y, _ = _np_pair(shape, dtype, 54)
    c = torch.from_numpy(np.random.default_rng(55).standard_normal((rows, 1)) > 0)
    ref = torch.where(c, x, y)
    flag_gems = _spacemit()
    out = torch.empty_like(x)
    with flag_gems.use_gems():
        torch.where(c, x, y, out=out)
    _assert_bit_equal(ref, out)
    with flag_gems.use_gems():
        _assert_bit_equal(ref, torch.where(c, x, y))


@pytest.mark.parametrize(
    "shape,want_exact",
    [
        ((16384, 32), True),
        ((65536, 16), True),
        ((8192, 64), True),
        ((1000, 32), True),      # 1000 = 8 * 125, exact at R=8
        ((777, 32), False),      # no divisor in range, masks stay
        ((4096, 100), False),    # 100 columns fill a 128-wide block
    ],
)
def test_where_expand_plan(shape, want_exact):
    """wave174: the byte plane drops both masks only when they are provably
    unnecessary (row count divides, column block exact); either plan must
    write the same expanded condition."""
    import torch

    _spacemit()
    from flag_gems.runtime.backend._spacemit.ops import binary_fast as bf

    rows, cols = shape
    rng = np.random.default_rng(rows + cols)
    c = torch.from_numpy(rng.standard_normal((rows, 1)) > 0)
    cu8 = c.view(torch.uint8)
    blk = min(bf._WHERE_BC_BLOCK, 1 << max(0, (cols - 1).bit_length()))
    enr, exact = bf._expand_plan(rows, cols, blk)
    assert exact is want_exact
    if exact:
        assert cols == blk and rows % enr == 0
    else:
        assert cols != blk or rows % enr != 0

    plane = torch.empty((rows, cols), dtype=torch.uint8)
    grid = (rows // enr if exact else -(-rows // enr), -(-cols // blk))
    bf._bcast_row_u8_kernel[grid](
        cu8, plane, 1, cols, rows, enr, BLOCK=blk, EXACT=exact)
    assert torch.equal(plane, c.to(torch.uint8).expand(rows, cols))
