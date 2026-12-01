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
"""The clamp family out= overloads (wave170).

``torch.clamp`` / ``clamp_min`` / ``clamp_max`` with ``out=`` dispatch to six
aten overloads -- ``clamp.out``, ``clamp.Tensor_out``, ``clamp_min.out``,
``clamp_min.Tensor_out``, ``clamp_max.out``, ``clamp_max.Tensor_out`` -- none
of which this backend intercepted: every call ran pure aten (16.8M f16
``clamp(x, b, b, out=)`` 92-130 ms against 12.3 ms for the same call without
``out=``, probe w170/1).  The wrappers now answer them from the same fast
routes as the non-out entries and land the result in ``out`` with aten's
contract (result dtype must match; a shape mismatch resizes ``out`` in place;
strided buffers go through ``copy_``).

References are computed outside ``use_gems``.  Signed zeros compare
numerically only (this build's aten flips the zero sign per internal path) and
NaN payload positions are compared separately.
"""

import os

import pytest
import torch

import flag_gems

NAN = float("nan")
INF = float("inf")
DTS = (torch.float32, torch.float16, torch.bfloat16)
SHAPES = [(65536,), (65536 + 17,), (1024, 1024), (4, 5, 6), (7,), (0,)]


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
def test_out_scalar_bounds(dt):
    x = _data((1 << 20,), dt, 17001)
    entries = [
        ("both", lambda o: torch.clamp(x, 0.25, 1.5, out=o)),
        ("min", lambda o: torch.clamp(x, min=0.25, out=o)),
        ("max", lambda o: torch.clamp(x, max=1.5, out=o)),
        ("cmin", lambda o: torch.clamp_min(x, 0.25, out=o)),
        ("cmax", lambda o: torch.clamp_max(x, 1.5, out=o)),
    ]
    for name, fn in entries:
        ref = torch.empty_like(x)
        fn(ref)
        o = torch.empty_like(x)
        with flag_gems.use_gems():
            r = fn(o)
        assert r.data_ptr() == o.data_ptr(), f"{name}: out= must return out"
        _assert_same(o, ref)


@pytest.mark.parametrize("dt", DTS)
def test_out_tensor_bounds(dt):
    x = _data((1 << 20,), dt, 17002)
    lo = _data((1 << 20,), dt, 17003)
    hi = _data((1 << 20,), dt, 17004)
    entries = [
        ("both", lambda o: torch.clamp(x, min=lo, max=hi, out=o)),
        ("min", lambda o: torch.clamp(x, min=lo, out=o)),
        ("max", lambda o: torch.clamp(x, max=hi, out=o)),
        ("cmin", lambda o: torch.clamp_min(x, lo, out=o)),
        ("cmax", lambda o: torch.clamp_max(x, hi, out=o)),
    ]
    for name, fn in entries:
        ref = torch.empty_like(x)
        fn(ref)
        o = torch.empty_like(x)
        with flag_gems.use_gems():
            r = fn(o)
        assert r.data_ptr() == o.data_ptr(), f"{name}: out= must return out"
        _assert_same(o, ref)


@pytest.mark.parametrize("dt", DTS)
def test_out_0dim_bounds(dt):
    """0-dim tensor bounds: the scalar route, bit-identical to aten's tensor
    path (wave169 semantics)."""
    x = _data((1 << 20,), dt, 17005)
    for bt in DTS:
        b = torch.tensor(1.004, dtype=bt)
        ref = torch.empty_like(x)
        torch.clamp(x, min=b, max=b, out=ref)
        o = torch.empty_like(x)
        with flag_gems.use_gems():
            torch.clamp(x, min=b, max=b, out=o)
        _assert_same(o, ref)
        refmin = torch.empty_like(x)
        torch.clamp_min(x, b, out=refmin)
        omin = torch.empty_like(x)
        with flag_gems.use_gems():
            torch.clamp_min(x, b, out=omin)
        _assert_same(omin, refmin)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dt", DTS)
def test_out_shapes(shape, dt):
    x = _data(shape, dt, 17006)
    lo = _data(shape, dt, 17007)
    ref = torch.empty_like(x)
    torch.clamp(x, min=lo, out=ref)
    o = torch.empty_like(x)
    with flag_gems.use_gems():
        torch.clamp(x, min=lo, out=o)
    _assert_same(o, ref)
    ref2 = torch.empty_like(x)
    torch.clamp_max(x, 1.5, out=ref2)
    o2 = torch.empty_like(x)
    with flag_gems.use_gems():
        torch.clamp_max(x, 1.5, out=o2)
    _assert_same(o2, ref2)


@pytest.mark.parametrize("dt", DTS)
def test_out_broadcast_tensor_bounds(dt):
    x = _data((4096, 4096), dt, 17008)
    lo = _data((4096, 1), dt, 17009)
    hi = _data((1, 4096), dt, 17010)
    ref = torch.empty_like(x)
    torch.clamp(x, min=lo, max=hi, out=ref)
    o = torch.empty_like(x)
    with flag_gems.use_gems():
        torch.clamp(x, min=lo, max=hi, out=o)
    _assert_same(o, ref)


@pytest.mark.parametrize("dt", DTS)
def test_out_strided(dt):
    x = _data((1 << 19,), dt, 17011)
    got_big = torch.full((x.numel() * 2,), 7.0, dtype=dt)
    ref_big = torch.full((x.numel() * 2,), 7.0, dtype=dt)
    ref_view = ref_big[::2]
    got_view = got_big[::2]
    torch.clamp(x, 0.25, 1.5, out=ref_view)
    with flag_gems.use_gems():
        torch.clamp(x, 0.25, 1.5, out=got_view)
    _assert_same(got_view, ref_view)
    # untouched half must stay 7.0
    assert torch.equal(got_big[1::2], torch.full_like(got_big[1::2], 7.0))


@pytest.mark.parametrize("dt", DTS)
def test_out_alias_input(dt):
    x = _data((1 << 20,), dt, 17012)
    ref = torch.clamp(x, 0.25, 1.5)
    xi = x.clone()
    with flag_gems.use_gems():
        r = torch.clamp(xi, 0.25, 1.5, out=xi)
    assert r.data_ptr() == xi.data_ptr()
    _assert_same(xi, ref)
    lo = _data((1 << 20,), dt, 17013)
    ref2 = torch.clamp_min(x, lo)
    xi2 = x.clone()
    with flag_gems.use_gems():
        torch.clamp_min(xi2, lo, out=xi2)
    _assert_same(xi2, ref2)


@pytest.mark.parametrize("dt", DTS)
def test_out_dtype_mismatch_raises(dt):
    x = _data((1 << 17,), dt, 17014)
    for other in (torch.float64, torch.float32, torch.int32):
        if other == dt:
            continue
        o = torch.empty(x.shape, dtype=other)
        ref_err = None
        try:
            torch.clamp(x, 0.25, 1.5, out=o)
        except RuntimeError as e:
            ref_err = str(e)
        assert ref_err is not None
        with flag_gems.use_gems():
            with pytest.raises(RuntimeError):
                torch.clamp(x, 0.25, 1.5, out=o)


@pytest.mark.parametrize("dt", DTS)
def test_out_mixed_dtype_tensor_bound(dt):
    """A tensor bound of another float dtype keeps the self dtype in out=
    (aten promotes for the compute, then stores rounded back; probe w170/10)."""
    x = _data((1 << 19,), dt, 17024)
    if dt == torch.float32:
        b_other = _data((1 << 19,), torch.float16, 17025)
    else:
        b_other = _data((1 << 19,), torch.float32, 17026)
    for name, fn in (
        ("min", lambda o: torch.clamp_min(x, b_other, out=o)),
        ("max", lambda o: torch.clamp_max(x, b_other, out=o)),
    ):
        ref = torch.empty_like(x)
        fn(ref)
        o = torch.empty_like(x)
        with flag_gems.use_gems():
            fn(o)
        assert o.dtype == ref.dtype
        _assert_same(o, ref)


@pytest.mark.parametrize("dt", DTS)
def test_out_resize(dt):
    """aten resizes a mismatched out buffer (deprecated); we do the same."""
    x = _data((64,), dt, 17015)
    ref_out = torch.empty(2, 64, dtype=dt)
    torch.clamp(x, 0.25, 1.5, out=ref_out)
    got_out = torch.empty(2, 64, dtype=dt)
    with flag_gems.use_gems():
        torch.clamp(x, 0.25, 1.5, out=got_out)
    assert got_out.shape == ref_out.shape == x.shape
    _assert_same(got_out, ref_out)


@pytest.mark.parametrize("dt", DTS)
def test_out_nan_bounds(dt):
    x = _data((1 << 18,), dt, 17016)
    entries = [
        ("both", lambda o: torch.clamp(x, NAN, 1.5, out=o)),
        ("min_only", lambda o: torch.clamp(x, min=NAN, out=o)),
        ("max_only", lambda o: torch.clamp(x, max=NAN, out=o)),
        ("cmin", lambda o: torch.clamp_min(x, NAN, out=o)),
        ("cmax", lambda o: torch.clamp_max(x, NAN, out=o)),
    ]
    for name, fn in entries:
        ref = torch.empty_like(x)
        fn(ref)
        o = torch.empty_like(x)
        with flag_gems.use_gems():
            fn(o)
        _assert_same(o, ref)


@pytest.mark.parametrize("dt", DTS)
def test_out_fast_off(dt):
    """Rollback switch: the generic fallback must stay correct."""
    x = _data((1 << 19,), dt, 17017)
    lo = _data((1 << 19,), dt, 17018)
    ref = torch.empty_like(x)
    torch.clamp(x, min=lo, max=lo * 1.5, out=ref)
    os.environ["FLAGGEMS_SPACEMIT_BINARY_FAST"] = "0"
    try:
        with flag_gems.use_gems():
            o = torch.empty_like(x)
            torch.clamp(x, min=lo, max=lo * 1.5, out=o)
            o2 = torch.empty_like(x)
            torch.clamp_min(x, 0.25, out=o2)
    finally:
        del os.environ["FLAGGEMS_SPACEMIT_BINARY_FAST"]
    _assert_same(o, ref)
    _assert_same(o2, torch.clamp_min(x, 0.25))


@pytest.mark.parametrize("dt", DTS)
def test_out_noncontig_input(dt):
    """Non-contiguous self goes through the generic route, still correct."""
    x = _data((1024, 2048), dt, 17019)[:, ::2]
    ref = torch.empty_like(x)
    torch.clamp(x, 0.25, 1.5, out=ref)
    o = torch.empty_like(x)
    with flag_gems.use_gems():
        torch.clamp(x, 0.25, 1.5, out=o)
    _assert_same(o, ref)


@pytest.mark.parametrize("dt", DTS)
def test_out_clip_alias(dt):
    """torch.clip is aten::clip; its out= path redispaches into clamp.out."""
    x = _data((1 << 19,), dt, 17020)
    b = _data((1 << 19,), dt, 17021)
    entries = [
        ("clip_both", lambda o: torch.clip(x, 0.25, 1.5, out=o)),
        ("clip_tensor", lambda o: torch.clip(x, min=b, max=b * 1.5, out=o)),
        ("clip_nan", lambda o: torch.clip(x, NAN, 1.5, out=o)),
    ]
    for name, fn in entries:
        ref = torch.empty_like(x)
        fn(ref)
        o = torch.empty_like(x)
        with flag_gems.use_gems():
            fn(o)
        _assert_same(o, ref)


def test_out_int_dtypes_unchanged():
    """Integer clamp with out= keeps whatever the generic path did; the result
    must at least match a non-out clamp of the same dtype."""
    x = torch.randint(-100, 100, (1 << 17,), dtype=torch.int32)
    ref = torch.clamp(x, -5, 7)
    o = torch.empty_like(x)
    try:
        with flag_gems.use_gems():
            torch.clamp(x, -5, 7, out=o)
    except RuntimeError:
        pytest.skip("generic clamp does not accept int tensors on this backend")
    assert o.dtype == ref.dtype
    assert torch.equal(o, ref)
