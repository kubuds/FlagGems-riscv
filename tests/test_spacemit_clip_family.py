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
"""torch.clip is torch.clamp's alias (wave171).

Two things were wrong on this backend before the wave:

* ``aten::clip`` (the Scalar overload) was answered by the generic
  ``flag_gems.ops.clip`` pointwise kernels, which predate the wave166 NaN fix:
  ``torch.clip(x, nan, 1.0)`` turned every element into the bound instead of
  NaN, and 16.8M two-sided clip ran 32-34 ms against 6.6-7.4 through clamp.
* ``aten::clip.Tensor`` / ``aten::clip_.Tensor`` are not registered, but they
  are composite and decompose into ``aten::clamp.Tensor``, so they were already
  on the fast path (probe w171/1: f16 6.6 ms against 85.7 pure aten).  The
  tests pin that route so a future registration change cannot silently lose it.

aten clip and clamp are bit-identical on every bound form (probe w171/2: 42
cases, zero differing bits), so the scalar overload now delegates to the clamp
fast path and the generic module delegates to the generic clamp kernels.
"""

import pytest
import torch

import flag_gems

NAN = float("nan")
INF = float("inf")
DTS = (torch.float32, torch.float16, torch.bfloat16)
SHAPES = [(65536,), (65536 + 17,), (512, 256), (4, 5, 6), (7,), (0,)]


def _bits(t):
    return t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32)


def _assert_same(got, ref, tag=""):
    assert got.shape == ref.shape, tag
    assert got.dtype == ref.dtype, tag
    diff = (_bits(got) != _bits(ref)).flatten()
    if diff.any():
        gv = got.flatten()[diff].to(torch.float32)
        rv = ref.flatten()[diff].to(torch.float32)
        real = ~((gv == 0) & (rv == 0))
        assert not real.any(), tag + f": {int(real.sum())} elements differ"


def _data(shape, dtype, seed):
    torch.manual_seed(seed)
    t = (torch.randn(*shape, dtype=torch.float32) * 3).to(dtype)
    if t.numel() >= 5:
        f = t.view(-1)
        f[::31] = NAN
        f[1::31] = INF
        f[2::31] = -INF
        f[3::31] = 0.0
        f[4::31] = -0.0
    return t


SCALAR_BOUNDS = [
    (0.25, 1.5),
    (-100.0, 100.0),
    (NAN, 1.0),
    (0.0, NAN),
    (NAN, None),
    (None, NAN),
    (None, 1.5),
    (0.25, None),
]


@pytest.mark.parametrize("dt", DTS)
@pytest.mark.parametrize("shape", SHAPES)
def test_clip_scalar_matches_aten(dt, shape):
    x = _data(shape, dt, 17101)
    for lo, hi in SCALAR_BOUNDS:
        ref = torch.clip(x, min=lo, max=hi)
        with flag_gems.use_gems():
            got = torch.clip(x, min=lo, max=hi)
        _assert_same(got, ref, f"{dt} {shape} {lo},{hi}")


@pytest.mark.parametrize("dt", DTS)
def test_clip_matches_clamp_under_gems(dt):
    x = _data((1 << 18,), dt, 17102)
    for lo, hi in [(0.25, 1.5), (NAN, 1.0), (0.0, NAN), (None, 1.5)]:
        with flag_gems.use_gems():
            a = torch.clip(x, min=lo, max=hi)
            b = torch.clamp(x, min=lo, max=hi)
        _assert_same(a, b, f"{dt} {lo},{hi}")


@pytest.mark.parametrize("dt", DTS)
def test_clip_nan_contract(dt):
    x = torch.tensor(
        [NAN, 1.0, -1.0, 0.0, INF, -INF], dtype=torch.float32
    ).to(dt)
    cases = [
        ((NAN, 1.0), [NAN] * 6),
        ((0.0, NAN), [NAN] * 6),
        ((NAN, None), [NAN, 1.0, -1.0, 0.0, INF, -INF]),
        ((None, NAN), [NAN, 1.0, -1.0, 0.0, INF, -INF]),
    ]
    for (lo, hi), want in cases:
        with flag_gems.use_gems():
            got = torch.clip(x, min=lo, max=hi)
        ref = torch.tensor(want, dtype=torch.float32).to(dt)
        _assert_same(got, ref, f"{dt} {lo},{hi}")


@pytest.mark.parametrize("dt", DTS)
def test_clip_inplace(dt):
    x = _data((1 << 18,), dt, 17103)
    for lo, hi in [(0.25, 1.5), (NAN, 1.0), (None, -0.5)]:
        ref = torch.clip(x, min=lo, max=hi)
        with flag_gems.use_gems():
            y = x.clone()
            r = torch.clip_(y, min=lo, max=hi)
        assert r.data_ptr() == y.data_ptr()
        _assert_same(y, ref, f"{dt} {lo},{hi}")


@pytest.mark.parametrize("dt", DTS)
def test_clip_tensor_bounds_composite(dt):
    x = _data((1 << 18,), dt, 17104)
    lo0 = torch.tensor(0.1, dtype=torch.float32)
    hi0 = torch.tensor(0.9, dtype=torch.float32)
    lo = _data((1 << 18,), dt, 17105)
    hi = _data((1 << 18,), dt, 17106)
    lo[3] = NAN
    hi[5] = NAN
    lo2 = _data((256, 1), dt, 17107)
    hi2 = _data((1, 256), dt, 17108)
    x2 = x.reshape(256, 1024)
    x2 = x2[:, :256].contiguous().reshape(256, 256)
    entries = [
        ("0d", lambda: torch.clip(x, min=lo0, max=hi0)),
        ("same", lambda: torch.clip(x, min=lo, max=hi)),
        ("min", lambda: torch.clip(x, min=lo)),
        ("max", lambda: torch.clip(x, max=hi)),
        ("bc", lambda: torch.clip(x2, min=lo2, max=hi2)),
    ]
    for name, fn in entries:
        ref = fn()
        with flag_gems.use_gems():
            got = fn()
        _assert_same(got, ref, f"{dt} {name}")


@pytest.mark.parametrize("dt", DTS)
def test_clip_tensor_out(dt):
    x = _data((1 << 18,), dt, 17109)
    lo = _data((1 << 18,), dt, 17110)
    hi = _data((1 << 18,), dt, 17111)
    for name, fn in [
        ("out_scalar", lambda o: torch.clip(x, 0.25, 1.5, out=o)),
        ("out_tensor", lambda o: torch.clip(x, min=lo, max=hi, out=o)),
    ]:
        ref = torch.empty_like(x)
        fn(ref)
        o = torch.empty_like(x)
        with flag_gems.use_gems():
            r = fn(o)
        assert r.data_ptr() == o.data_ptr(), name
        _assert_same(o, ref, f"{dt} {name}")


@pytest.mark.parametrize("dt", DTS)
def test_clip_tensor_inplace(dt):
    x = _data((1 << 18,), dt, 17112)
    lo = _data((1 << 18,), dt, 17113)
    hi = _data((1 << 18,), dt, 17114)
    ref = torch.clip(x, min=lo, max=hi)
    with flag_gems.use_gems():
        y = x.clone()
        r = torch.clip_(y, min=lo, max=hi)
    assert r.data_ptr() == y.data_ptr()
    _assert_same(y, ref)


def test_clip_noncontiguous_and_empty():
    x = _data((512, 300), torch.float32, 17115).t()
    ref = torch.clip(x, 0.1, 1.0)
    with flag_gems.use_gems():
        got = torch.clip(x, 0.1, 1.0)
    _assert_same(got, ref)
    e = torch.empty(0, dtype=torch.float32)
    ref_e = torch.clip(e, 0.1, 1.0)
    with flag_gems.use_gems():
        got_e = torch.clip(e, 0.1, 1.0)
    _assert_same(got_e, ref_e)


def test_clip_integer_dtypes():
    for dt in (torch.int32, torch.int64, torch.uint8):
        if dt == torch.uint8:
            x = torch.randint(0, 255, (4096,), dtype=dt)
            lo, hi = 3, 200
        else:
            x = torch.randint(-1000, 1000, (4096,), dtype=dt)
            lo, hi = -7, 42
        ref = torch.clip(x, lo, hi)
        with flag_gems.use_gems():
            got = torch.clip(x, lo, hi)
        _assert_same(got, ref, str(dt))


def test_clip_fast_disabled_fallback(monkeypatch):
    x = _data((1 << 18,), torch.float32, 17116)
    ref = torch.clip(x, 0.25, 1.5)
    monkeypatch.setenv("FLAGGEMS_SPACEMIT_BINARY_FAST", "0")
    with flag_gems.use_gems():
        got = torch.clip(x, 0.25, 1.5)
    _assert_same(got, ref)
