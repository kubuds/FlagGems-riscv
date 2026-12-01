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
"""NaN semantics of the clamp family on the spacemit backend (wave166).

Before this wave every clamp kernel used the backend's plain tl.maximum /
tl.minimum, which lower to fmax/fmin: a NaN input was replaced by the bound
(1M-element battery: every NaN element wrong, in all six entries and both
dtypes).  aten keeps the NaN, so the kernels now use propagate_nan=ALL (the
tensor-bound kernels) or an explicit `where(x != x, x, y)` (the hot scalar
kernels, where ALL cost 31-39% and the select 9-17%).

aten's own NaN *bound* rules differ per entry, and the kernels follow them:
  * scalar clamp(x, min, max) with a NaN bound -> every element NaN
  * scalar clamp(x, min=nan) / clamp(x, max=nan) -> the NaN is ignored and the
    input passes through (std::max / std::min)
  * tensor bounds, clamp_min and clamp_max -> the NaN propagates
The reference is always computed outside ``use_gems``: inside the context it
would take the same fast path.

Signed-zero ties are compared numerically, not bitwise: this build's aten
returns different zero signs for the same values depending on which internal
path the tensor size selects (probe w164/25-26), so no kernel can match both.
"""

import pytest
import torch

import flag_gems

NAN = float("nan")
INF = float("inf")

DTYPES = [torch.float32, torch.float16]


def _bits(t):
    if t.element_size() == 2:
        return t.view(torch.int16)
    return t.view(torch.int32)


def _assert_same(got, ref):
    assert got.shape == ref.shape
    assert got.dtype == ref.dtype
    diff = (_bits(got) != _bits(ref)).flatten()
    if diff.any():
        gv = got.flatten()[diff].to(torch.float32)
        rv = ref.flatten()[diff].to(torch.float32)
        real = ~((gv == 0) & (rv == 0))
        assert not real.any(), (
            f"{int(real.sum())} elements differ (signed zeros excluded)"
        )


def _data(shape, dtype):
    seed = 166
    for s in shape:
        seed = seed * 131 + int(s)
    torch.manual_seed(seed)
    x = torch.randn(*shape, dtype=dtype) * 3
    x.view(-1)[::37] = NAN
    x.view(-1)[1::37] = INF
    x.view(-1)[2::37] = -INF
    return x


# (shape, big enough for the direct kernels? small ones take the generic path)
SHAPES = [(256, 256), (1024, 512), (127, 13), (8, 64, 64), (65536,)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", ["both", "min", "max"])
def test_clamp_nan_input_scalar_bound(shape, dtype, kind):
    x = _data(shape, dtype)
    kw = {"both": {"min": -1.0, "max": 1.0}, "min": {"min": -1.0}, "max": {"max": 1.0}}[kind]
    ref = torch.clamp(x, **kw)
    with flag_gems.use_gems():
        got = torch.clamp(x, **kw)
    _assert_same(got, ref)
    assert int(torch.isnan(got).sum()) == int(torch.isnan(x).sum())


@pytest.mark.parametrize("shape", [(256, 256), (1024, 512), (127, 13)])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", ["both", "min", "max"])
def test_clamp_nan_input_tensor_bound(shape, dtype, kind):
    x = _data(shape, dtype)
    lo = torch.full_like(x, -1.0)
    hi = torch.full_like(x, 1.0)
    kw = {"both": {"min": lo, "max": hi}, "min": {"min": lo}, "max": {"max": hi}}[kind]
    ref = torch.clamp(x, **kw)
    with flag_gems.use_gems():
        got = torch.clamp(x, **kw)
    _assert_same(got, ref)


@pytest.mark.parametrize("shape", [(256, 256), (1024, 512), (127, 13)])
@pytest.mark.parametrize("dtype", DTYPES)
def test_clamp_nan_inside_tensor_bound(shape, dtype):
    x = _data(shape, dtype)
    lo = torch.full_like(x, -1.0)
    hi = torch.full_like(x, 1.0)
    n = x.numel()
    lo.view(-1)[torch.randperm(n)[:11]] = NAN
    hi.view(-1)[torch.randperm(n)[:11]] = NAN
    for kw in ({"min": lo, "max": hi}, {"min": lo}, {"max": hi}):
        ref = torch.clamp(x, **kw)
        with flag_gems.use_gems():
            got = torch.clamp(x, **kw)
        _assert_same(got, ref)


@pytest.mark.parametrize("shape", [(256, 256), (1024, 512), (127, 13)])
@pytest.mark.parametrize("dtype", DTYPES)
def test_clamp_nan_scalar_bound(shape, dtype):
    x = _data(shape, dtype)
    # both bounds: aten turns the whole tensor into NaN
    for kw in ({"min": NAN, "max": 1.0}, {"min": -1.0, "max": NAN}, {"min": NAN, "max": NAN}):
        ref = torch.clamp(x, **kw)
        with flag_gems.use_gems():
            got = torch.clamp(x, **kw)
        _assert_same(got, ref)
        assert bool(torch.isnan(ref).all()) and bool(torch.isnan(got).all())
    # one bound: the NaN bound is ignored, the input passes through
    for kw in ({"min": NAN}, {"max": NAN}):
        ref = torch.clamp(x, **kw)
        with flag_gems.use_gems():
            got = torch.clamp(x, **kw)
        _assert_same(got, ref)
        assert torch.equal(got.view(torch.int16 if dtype == torch.float16 else torch.int32),
                           x.view(torch.int16 if dtype == torch.float16 else torch.int32))


@pytest.mark.parametrize("shape", [(256, 256), (1024, 512), (127, 13)])
@pytest.mark.parametrize("dtype", DTYPES)
def test_clamp_min_max_entry_nan(shape, dtype):
    x = _data(shape, dtype)
    lo = torch.full_like(x, -1.0)
    hi = torch.full_like(x, 1.0)
    pairs = [
        ("clamp_min", lambda: torch.clamp_min(x, -1.0)),
        ("clamp_max", lambda: torch.clamp_max(x, 1.0)),
        ("clamp_min_nan", lambda: torch.clamp_min(x, NAN)),
        ("clamp_max_nan", lambda: torch.clamp_max(x, NAN)),
        ("clamp_min_tens", lambda: torch.clamp_min(x, lo)),
        ("clamp_max_tens", lambda: torch.clamp_max(x, hi)),
    ]
    for label, fn in pairs:
        try:
            ref = fn()
        except RuntimeError:
            pytest.skip(f"aten does not support {label} at {shape}")
        with flag_gems.use_gems():
            got = fn()
        _assert_same(got, ref)


@pytest.mark.parametrize("dtype", DTYPES)
def test_clamp_nan_inplace_and_out(dtype):
    x = _data((1024, 512), dtype)
    ref = torch.clamp(x, -1.0, 1.0)
    with flag_gems.use_gems():
        out = torch.empty_like(x)
        assert torch.clamp(x, -1.0, 1.0, out=out) is out
        y = x.clone()
        assert torch.clamp_(y, -1.0, 1.0) is y
        z = x.clone()
        assert torch.clamp_min_(z, -1.0) is z
    _assert_same(out, ref)
    _assert_same(y, ref)
    _assert_same(z, torch.clamp(x, min=-1.0))


@pytest.mark.parametrize("dtype", DTYPES)
def test_clamp_nan_broadcast_bound(dtype):
    x = _data((512, 256), dtype)
    lo = torch.randn(512, 1, dtype=dtype)
    hi = torch.randn(1, 256, dtype=dtype)
    for kw in ({"min": lo, "max": hi}, {"min": lo}, {"max": hi}):
        ref = torch.clamp(x, **kw)
        with flag_gems.use_gems():
            got = torch.clamp(x, **kw)
        _assert_same(got, ref)
    # a NaN inside the broadcast bound must poison the whole row/column
    lo_bad = lo.clone()
    lo_bad[3] = NAN
    ref = torch.clamp(x, min=lo_bad)
    with flag_gems.use_gems():
        got = torch.clamp(x, min=lo_bad)
    _assert_same(got, ref)
    assert bool(torch.isnan(got[3]).all())


@pytest.mark.parametrize("dtype", DTYPES)
def test_clamp_nan_noncontiguous(dtype):
    x = _data((512, 512), dtype)[:, ::2]
    for kw in ({"min": -1.0, "max": 1.0}, {"min": -1.0}, {"max": 1.0}):
        ref = torch.clamp(x, **kw)
        with flag_gems.use_gems():
            got = torch.clamp(x, **kw)
        _assert_same(got, ref)
