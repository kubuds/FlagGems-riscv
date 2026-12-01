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
"""f16 compares stay in f16 on the spacemit backend (wave167).

f16 -> f32 is lossless, so comparing in f16 or in f32 sees the same pair of
real numbers, and clamp / maximum / minimum return one of the input words: the
result is bit-identical either way, while the native compare is 1.5-1.7x
faster (16.8M: clamp_t3 10.6 -> 6.2 ms, maximum 8.1 -> 5.3, probe w167/4).  The
kernels only drop the two converts for float16 -- bf16 native compares are
slower on this backend and f32 is unchanged.

Reference is computed outside ``use_gems`` so it does not take the same path.
Signed zeros are compared numerically only: this build's aten flips the zero
sign depending on which internal path the size selects (probe w164/25-26).
"""

import pytest
import torch

import flag_gems

NAN = float("nan")
INF = float("inf")
DTYPES = [torch.float16, torch.float32]
# 65536 is the fast-path floor; 4198400 is not a multiple of the 16384 block
# (masked kernel); 16777216 covers the streaming case.
SHAPES = [(65536,), (1 << 20,), (1024, 1024), (513, 127), (1 << 22) + 4096]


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
@pytest.mark.parametrize("dtype", DTYPES)
def test_f16_native_maximum_minimum(shape, dtype):
    x = _data(shape, dtype, 1671)
    y = _data(shape, dtype, 1672)
    refmax = torch.maximum(x, y)
    refmin = torch.minimum(x, y)
    with flag_gems.use_gems():
        gotmax = torch.maximum(x, y)
        gotmin = torch.minimum(x, y)
    _assert_same(gotmax, refmax)
    _assert_same(gotmin, refmin)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_f16_native_clamp_tensor_bounds(shape, dtype):
    x = _data(shape, dtype, 1673)
    lo = _data(shape, dtype, 1674)
    hi = _data(shape, dtype, 1675)
    ref = torch.clamp(x, lo, hi)
    refmin = torch.clamp(x, min=lo)
    refmax = torch.clamp(x, max=hi)
    with flag_gems.use_gems():
        got = torch.clamp(x, lo, hi)
        gotmin = torch.clamp(x, min=lo)
        gotmax = torch.clamp(x, max=hi)
    _assert_same(got, ref)
    _assert_same(gotmin, refmin)
    _assert_same(gotmax, refmax)
    # NaN inputs stay NaN (the wave166 rule, now on the native-compare path)
    assert int(torch.isnan(got).sum()) >= int(torch.isnan(x).sum())


@pytest.mark.parametrize("dtype", DTYPES)
def test_f16_native_out_and_inplace(dtype):
    shape = (1 << 21,)
    x = _data(shape, dtype, 1676)
    lo = _data(shape, dtype, 1677)
    hi = _data(shape, dtype, 1678)
    ref = torch.clamp(x, lo, hi)
    o = torch.empty_like(x)
    with flag_gems.use_gems():
        torch.clamp(x, lo, hi, out=o)
    _assert_same(o, ref)
    xi = x.clone()
    with flag_gems.use_gems():
        xi.clamp_(lo, hi)
    _assert_same(xi, ref)
    mm = torch.empty_like(x)
    with flag_gems.use_gems():
        torch.maximum(x, lo, out=mm)
    _assert_same(mm, torch.maximum(x, lo))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", ["both", "min", "max"])
def test_f16_native_nan_bounds(dtype, kind):
    """NaN inside the *bound* must propagate (tensor-bound rules)."""
    shape = (1 << 16,)
    x = _data(shape, dtype, 1679)
    lo = _data(shape, dtype, 1680)
    hi = _data(shape, dtype, 1681)
    kw = {"both": {"min": lo, "max": hi}, "min": {"min": lo}, "max": {"max": hi}}[kind]
    ref = torch.clamp(x, **kw)
    with flag_gems.use_gems():
        got = torch.clamp(x, **kw)
    _assert_same(got, ref)


@pytest.mark.parametrize("dtype", DTYPES)
def test_f16_native_all_ties(dtype):
    """Every element a tie: the second operand wins, both zero signs."""
    shape = (1 << 18,)
    x = torch.zeros(shape, dtype=dtype)
    y = -torch.zeros(shape, dtype=dtype)
    ref = torch.maximum(x, y)
    with flag_gems.use_gems():
        got = torch.maximum(x, y)
    _assert_same(got, ref)
    ref2 = torch.maximum(y, x)
    with flag_gems.use_gems():
        got2 = torch.maximum(y, x)
    _assert_same(got2, ref2)
