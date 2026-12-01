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
"""0-dim tensor clamp bounds ride the scalar kernel (wave169).

A 0-dim tensor is a wrapped number, so ``clamp(x, min=torch.tensor(v))`` is a
scalar clamp.  The broadcast nd fold answered it correctly but kept 1.5-2.2x
more per-element work (16.8M bf16 both: 26.1 -> 7.7 ms, f16: 26.9 -> 7.5,
f32 x bf16 bound: 20.9 -> 8.5, probe w169/3).

Rounding the bound to the tensor dtype -- what the tensor-bound kernel does --
cannot change the stored result: the input words already sit on the dtype
lattice and rounding is monotone, so ``round(clamp(x, v)) == clamp(x,
round(v))``.  That is why the exact value can be handed to the scalar kernel
(probe w169/2: 3 x 3 dtypes x min/max/both on bit-pattern lattices around each
bound, 0 differing words).

Reference is computed outside ``use_gems``.  Signed zeros compare numerically
only (this build's aten flips the zero sign per internal path, wave164/25-26),
and NaN payloads are compared by position only: the f32 round trip quiets
signalling NaNs, which every pointwise kernel in this backend does.
"""

import pytest
import torch

import flag_gems

NAN = float("nan")
INF = float("inf")
DTS = (torch.float32, torch.float16, torch.bfloat16)
BTS = (torch.float32, torch.float16, torch.bfloat16)
VALS = (0.1, 1.004, -1.004, 3.0, -3.0, 70000.0, -70000.0, 0.0, -0.0)
SHAPES = [(65536,), (1 << 20,), (1024, 1024), (4, 5, 6), (0,), (7,)]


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
        assert not real.any(), f"{int(real.sum())} elements differ (signed zeros excluded)"


def _data(shape, dtype, seed):
    torch.manual_seed(seed)
    t = torch.randn(*shape, dtype=dtype) * 3
    if t.numel() >= 5:
        f = t.view(-1)
        f[::37] = NAN
        f[1::37] = INF
        f[2::37] = -INF
        f[3::37] = 0.0
        f[4::37] = -0.0
    return t


@pytest.mark.parametrize("dt", DTS)
@pytest.mark.parametrize("bt", BTS)
def test_sct0_bounds(dt, bt):
    """float 0-dim bounds of any float dtype, all five entries."""
    x = _data((1 << 20,), dt, 16901)
    for v in VALS:
        b = torch.tensor(v, dtype=bt)
        refmin = torch.clamp(x, min=b)
        refmax = torch.clamp(x, max=b)
        refboth = torch.clamp(x, min=b, max=-b)
        refcmin = torch.clamp_min(x, b)
        refcmax = torch.clamp_max(x, b)
        with flag_gems.use_gems():
            gotmin = torch.clamp(x, min=b)
            gotmax = torch.clamp(x, max=b)
            gotboth = torch.clamp(x, min=b, max=-b)
            gotcmin = torch.clamp_min(x, b)
            gotcmax = torch.clamp_max(x, b)
        _assert_same(gotmin, refmin)
        _assert_same(gotmax, refmax)
        _assert_same(gotboth, refboth)
        _assert_same(gotcmin, refcmin)
        _assert_same(gotcmax, refcmax)


@pytest.mark.parametrize("dt", DTS)
def test_sct0_int_bounds(dt):
    """int 0-dim bounds: exact up to 2**24, past it the generic path keeps it."""
    x = _data((1 << 19,), dt, 16902)
    for v in (3, -3, 0, 1 << 24, (1 << 24) + 1, -(1 << 30)):
        b = torch.tensor(v, dtype=torch.int64)
        refmin = torch.clamp(x, min=b)
        refmax = torch.clamp(x, max=b)
        refcmin = torch.clamp_min(x, b)
        refcmax = torch.clamp_max(x, b)
        with flag_gems.use_gems():
            gotmin = torch.clamp(x, min=b)
            gotmax = torch.clamp(x, max=b)
            gotcmin = torch.clamp_min(x, b)
            gotcmax = torch.clamp_max(x, b)
        _assert_same(gotmin, refmin)
        _assert_same(gotmax, refmax)
        _assert_same(gotcmin, refcmin)
        _assert_same(gotcmax, refcmax)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dt", DTS)
def test_sct0_shapes(shape, dt):
    x = _data(shape, dt, 16903)
    b = torch.tensor(1.004, dtype=torch.float32)
    ref = torch.clamp(x, min=-b, max=b)
    refmin = torch.clamp(x, min=b)
    with flag_gems.use_gems():
        got = torch.clamp(x, min=-b, max=b)
        gotmin = torch.clamp(x, min=b)
    _assert_same(got, ref)
    _assert_same(gotmin, refmin)


@pytest.mark.parametrize("dt", DTS)
def test_sct0_inplace_and_out(dt):
    x = _data((1 << 20,), dt, 16904)
    b = torch.tensor(1.004, dtype=torch.float32)
    b2 = torch.tensor(-1.004, dtype=torch.float16)
    ref = torch.clamp(x, min=b2, max=b)
    o = torch.empty_like(x)
    with flag_gems.use_gems():
        torch.clamp(x, min=b2, max=b, out=o)
    _assert_same(o, ref)
    xi = x.clone()
    with flag_gems.use_gems():
        xi.clamp_(min=b2, max=b)
    _assert_same(xi, ref)
    xi2 = x.clone()
    with flag_gems.use_gems():
        xi2.clamp_min_(b)
    _assert_same(xi2, torch.clamp_min(x, b))
    xi3 = x.clone()
    with flag_gems.use_gems():
        xi3.clamp_max_(b)
    _assert_same(xi3, torch.clamp_max(x, b))


@pytest.mark.parametrize("dt", DTS)
def test_sct0_nan_bound(dt):
    """A NaN 0-dim bound keeps aten's rules: both bounds -> all NaN, one -> pass."""
    x = _data((1 << 18,), dt, 16905)
    b = torch.tensor(NAN, dtype=torch.float32)
    refboth = torch.clamp(x, min=b, max=b)
    refmin = torch.clamp(x, min=b)
    refmax = torch.clamp_max(x, b)
    with flag_gems.use_gems():
        gotboth = torch.clamp(x, min=b, max=b)
        gotmin = torch.clamp(x, min=b)
        gotmax = torch.clamp_max(x, b)
    _assert_same(gotboth, refboth)
    _assert_same(gotmin, refmin)
    _assert_same(gotmax, refmax)


def test_sct0_nan_payload_positions():
    """Signalling NaNs may be quieted, but they must stay NaN in place."""
    ws = list(range(0x7BF0, 0x7C10)) + list(range(0xFC00, 0xFC10))
    ws = [w - 0x10000 if w >= 0x8000 else w for w in ws]
    base = torch.tensor(ws, dtype=torch.int16).view(torch.float16)
    x = base.repeat(2048)
    assert x.numel() >= 65536
    for v in (1.0, 70000.0, INF, -INF):
        b = torch.tensor(v, dtype=torch.float32)
        ref = torch.clamp(x, min=b)
        with flag_gems.use_gems():
            got = torch.clamp(x, min=b)
        assert torch.equal(torch.isnan(got), torch.isnan(ref))
        m = ~torch.isnan(ref)
        assert torch.equal(got[m], ref[m])


def test_sct0_noncontiguous_and_mixed():
    """Routes that stay generic must stay correct (non-contiguous, mixed bound)."""
    x = torch.randn(1024, 2048, dtype=torch.bfloat16)[:, ::2]
    b = torch.tensor(0.5, dtype=torch.float32)
    ref = torch.clamp(x, min=b)
    with flag_gems.use_gems():
        got = torch.clamp(x, min=b)
    assert torch.equal(got, ref)
    x = _data((1 << 20,), torch.bfloat16, 16906)
    lo = _data((1 << 20,), torch.bfloat16, 16907)
    ref = torch.clamp(x, min=lo, max=b)
    with flag_gems.use_gems():
        got = torch.clamp(x, min=lo, max=b)
    _assert_same(got, ref)


@pytest.mark.parametrize("dt", DTS)
def test_sct0_minmax_tensor_overloads(dt):
    """aten::clamp_min.Tensor / clamp_max.Tensor now reach our kernels too."""
    x = _data((1 << 20,), dt, 16911)
    for bt in BTS:
        b = torch.tensor(1.004, dtype=bt)
        for name in ("clamp_min", "clamp_max"):
            fn = getattr(torch, name)
            ref = fn(x, b)
            with flag_gems.use_gems():
                got = fn(x, b)
            _assert_same(got, ref)
    x2 = _data((1024, 1024), dt, 16916)
    t2 = _data((1024, 1024), dt, 16912)
    for name, a, bnd in (("clamp_min", x2, t2), ("clamp_max", x2, t2)):
        fn = getattr(torch, name)
        ref = fn(a, bnd)
        with flag_gems.use_gems():
            got = fn(a, bnd)
        _assert_same(got, ref)
    x3 = _data((4096, 4096), dt, 16918)
    t3 = _data((4096, 1), dt, 16917)
    ref = torch.clamp_min(x3, t3)
    with flag_gems.use_gems():
        got = torch.clamp_min(x3, t3)
    _assert_same(got, ref)
    xi = x.clone()
    t = _data((1 << 20,), dt, 16913)
    with flag_gems.use_gems():
        xi.clamp_min_(t)
    _assert_same(xi, torch.clamp_min(x, t))
    xi2 = x.clone()
    with flag_gems.use_gems():
        xi2.clamp_max_(t)
    _assert_same(xi2, torch.clamp_max(x, t))


@pytest.mark.parametrize("dt", DTS)
def test_sct0_minmax_overload_fast_off(dt):
    """The rollback switch must fall back to a working generic path."""
    import os

    x = _data((1 << 19,), dt, 16914)
    b = torch.tensor(1.004, dtype=torch.float32)
    t = _data((1 << 19,), dt, 16915)
    ref = torch.clamp_min(x, b)
    reft = torch.clamp_max(x, t)
    os.environ["FLAGGEMS_SPACEMIT_BINARY_FAST"] = "0"
    try:
        with flag_gems.use_gems():
            got = torch.clamp_min(x, b)
            gott = torch.clamp_max(x, t)
    finally:
        del os.environ["FLAGGEMS_SPACEMIT_BINARY_FAST"]
    _assert_same(got, ref)
    _assert_same(gott, reft)


@pytest.mark.parametrize("dt", DTS)
def test_sct0_tensor_path_unchanged(dt):
    """Same-shape and broadcast tensor bounds keep their bitwise result."""
    x = _data((4096, 4096), dt, 16908)
    lo = _data((4096, 1), dt, 16909)
    hi = _data((1, 4096), dt, 16910)
    ref = torch.clamp(x, min=lo, max=hi)
    with flag_gems.use_gems():
        got = torch.clamp(x, min=lo, max=hi)
    _assert_same(got, ref)
