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
"""bf16 joins the clamp fast path on the spacemit backend (wave168).

bf16 -> f32 is lossless, so comparing in f32 sees the same pair of real
numbers, and clamp/max/min return one of the input words: storing that word
back to bf16 rounds nothing.  The f32 kernels are therefore bit-identical for
bf16, and the whole family (scalar bounds, same-shape tensor bounds, broadcast
tensor bounds, in-place) leaves the generic pointwise route (16.8M: t3 43.3 ->
11.1 ms, broadcast 84.8 -> 13.3, scalar min 33.9 -> 6.0, probe w168/8-9).

Reference is computed outside ``use_gems``.  Signed zeros are compared
numerically only: this build's aten flips the zero sign depending on which
internal path the size selects (probe w164/25-26), and the fast kernels match
the generic ones bit for bit regardless.
"""

import os

import pytest
import torch

import flag_gems

NAN = float("nan")
INF = float("inf")
DTYPE = torch.bfloat16
# 65536 is the fast-path floor; 4198400 is not a multiple of the 8192 block
# (masked kernel); 16777216 covers the streaming case.
SHAPES = [(65536,), (1 << 20,), (1024, 1024), (513, 127), (1 << 22) + 4096]


def _bits(t):
    return t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32)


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


def _data(shape, dtype, seed):
    torch.manual_seed(seed)
    if isinstance(shape, int):
        shape = (shape,)
    t = torch.randn(*shape, dtype=dtype) * 3
    f = t.view(-1)
    f[::37] = NAN
    f[1::37] = INF
    f[2::37] = -INF
    f[3::37] = 0.0
    f[4::37] = -0.0
    return t


@pytest.mark.parametrize("shape", SHAPES)
def test_bf16_clamp_tensor_bounds(shape):
    x = _data(shape, DTYPE, 1681)
    lo = _data(shape, DTYPE, 1682)
    hi = _data(shape, DTYPE, 1683)
    ref = torch.clamp(x, lo, hi)
    refmin = torch.clamp(x, min=lo)
    refmax = torch.clamp(x, max=hi)
    refcmin = torch.clamp_min(x, lo)
    refcmax = torch.clamp_max(x, hi)
    with flag_gems.use_gems():
        got = torch.clamp(x, lo, hi)
        gotmin = torch.clamp(x, min=lo)
        gotmax = torch.clamp(x, max=hi)
        gotcmin = torch.clamp_min(x, lo)
        gotcmax = torch.clamp_max(x, hi)
    _assert_same(got, ref)
    _assert_same(gotmin, refmin)
    _assert_same(gotmax, refmax)
    _assert_same(gotcmin, refcmin)
    _assert_same(gotcmax, refcmax)


@pytest.mark.parametrize("shape", SHAPES)
def test_bf16_clamp_scalar_bounds(shape):
    x = _data(shape, DTYPE, 1684)
    for lo, hi in ((-1.0, 1.0), (-1.0, None), (None, 1.0), (-0.0, 0.0), (0.5, 2)):
        ref = torch.clamp(x, lo, hi)
        with flag_gems.use_gems():
            got = torch.clamp(x, lo, hi)
        _assert_same(got, ref)
    refmin = torch.clamp_min(x, -1.0)
    refmax = torch.clamp_max(x, 1.0)
    with flag_gems.use_gems():
        gotmin = torch.clamp_min(x, -1.0)
        gotmax = torch.clamp_max(x, 1.0)
    _assert_same(gotmin, refmin)
    _assert_same(gotmax, refmax)


@pytest.mark.parametrize("dtype", [DTYPE, torch.float32, torch.float16])
def test_clamp_family_regression(dtype):
    """wave168 must not move the f32/f16 numbers (same words, new gate)."""
    shape = (1 << 20,)
    x = _data(shape, dtype, 1685)
    lo = _data(shape, dtype, 1686)
    hi = _data(shape, dtype, 1687)
    ref = torch.clamp(x, lo, hi)
    with flag_gems.use_gems():
        got = torch.clamp(x, lo, hi)
    _assert_same(got, ref)


@pytest.mark.parametrize("kind", ["both", "min", "max"])
def test_bf16_clamp_broadcast_bounds(kind):
    x = _data((4096, 4096), DTYPE, 1688)
    lo = _data((4096, 1), DTYPE, 1689)
    hi = _data((1, 4096), DTYPE, 1690)
    kw = {"both": {"min": lo, "max": hi}, "min": {"min": lo}, "max": {"max": hi}}[kind]
    ref = torch.clamp(x, **kw)
    with flag_gems.use_gems():
        got = torch.clamp(x, **kw)
    _assert_same(got, ref)


def test_bf16_clamp_broadcast_rank3():
    x = _data((64, 512, 512), DTYPE, 1691)
    lo = _data((64, 1, 1), DTYPE, 1692)
    hi = _data((64, 1, 1), DTYPE, 1693)
    ref = torch.clamp(x, lo, hi)
    with flag_gems.use_gems():
        got = torch.clamp(x, lo, hi)
    _assert_same(got, ref)


def test_bf16_clamp_broadcast_flat():
    """A (1,)-shaped bound on a 16.8M flat input goes through _split_flat."""
    x = _data((1 << 24,), DTYPE, 1694)
    lo = _data((1,), DTYPE, 1695)
    hi = _data((1,), DTYPE, 1696)
    ref = torch.clamp(x, lo, hi)
    with flag_gems.use_gems():
        got = torch.clamp(x, lo, hi)
    _assert_same(got, ref)


def test_bf16_clamp_inplace_and_out():
    shape = (1 << 21,)
    x = _data(shape, DTYPE, 1697)
    lo = _data(shape, DTYPE, 1698)
    hi = _data(shape, DTYPE, 1699)
    ref = torch.clamp(x, lo, hi)
    o = torch.empty_like(x)
    with flag_gems.use_gems():
        torch.clamp(x, lo, hi, out=o)
    _assert_same(o, ref)
    xi = x.clone()
    with flag_gems.use_gems():
        xi.clamp_(lo, hi)
    _assert_same(xi, ref)
    xi2 = x.clone()
    with flag_gems.use_gems():
        xi2.clamp_min_(lo)
    _assert_same(xi2, torch.clamp_min(x, lo))


def test_bf16_clamp_generic_corners():
    """Routes that must stay generic and stay correct."""
    shape = (1 << 20,)
    x = _data(shape, DTYPE, 1700)
    # 0-dim tensor bound (bf16 and f32), non-contiguous input, mixed dtype
    b = torch.tensor(1.004, dtype=DTYPE)
    bf = torch.tensor(1.004, dtype=torch.float32)
    ref = torch.clamp(x, max=b)
    with flag_gems.use_gems():
        got = torch.clamp(x, max=b)
    _assert_same(got, ref)
    ref = torch.clamp(x, max=bf)
    with flag_gems.use_gems():
        got = torch.clamp(x, max=bf)
    _assert_same(got, ref)
    xnc = torch.randn(1024, 2048, dtype=DTYPE)[:, ::2]
    ref = torch.clamp(xnc, -1.0, 1.0)
    with flag_gems.use_gems():
        got = torch.clamp(xnc, -1.0, 1.0)
    _assert_same(got, ref)
    # narrow rows stay on the generic route (below the 64-column floor)
    xn = _data((1024, 16), DTYPE, 1701)
    lon = _data((1024, 1), DTYPE, 1702)
    ref = torch.clamp(xn, min=lon)
    with flag_gems.use_gems():
        got = torch.clamp(xn, min=lon)
    _assert_same(got, ref)


def test_bf16_clamp_nan_scalar_bound():
    x = _data((1 << 16,), DTYPE, 1701)
    for args in ((NAN, 1.0), (NAN, None), (None, NAN)):
        ref = torch.clamp(x, *args)
        with flag_gems.use_gems():
            got = torch.clamp(x, *args)
        _assert_same(got, ref)


def test_bf16_clamp_fast_matches_generic():
    """The gate must only change speed: fast and generic agree word for word."""
    shape = (1 << 20,)
    x = _data(shape, DTYPE, 1702)
    lo = _data(shape, DTYPE, 1703)
    hi = _data(shape, DTYPE, 1704)
    os.environ["FLAGGEMS_SPACEMIT_BINARY_FAST"] = "0"
    try:
        with flag_gems.use_gems():
            gen = [
                torch.clamp(x, lo, hi),
                torch.clamp(x, min=lo),
                torch.clamp(x, max=hi),
                torch.clamp(x, -1.0, 1.0),
            ]
    finally:
        os.environ["FLAGGEMS_SPACEMIT_BINARY_FAST"] = "1"
    with flag_gems.use_gems():
        fast = [
            torch.clamp(x, lo, hi),
            torch.clamp(x, min=lo),
            torch.clamp(x, max=hi),
            torch.clamp(x, -1.0, 1.0),
        ]
    for g, f in zip(gen, fast):
        assert (_bits(g) == _bits(f)).all()
