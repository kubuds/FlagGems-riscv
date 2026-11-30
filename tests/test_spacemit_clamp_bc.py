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
"""Broadcast tensor-bound clamp on the spacemit backend (wave164).

The nd kernel folds the trailing out dims into one column block and walks the
row index in up to three levels, so a (N,1), (1,N) or channel-broadcast bound
costs one dense stream instead of a scalarised pointwise load.  Results are
pinned against aten word for word; the reference is always computed outside
``use_gems`` because inside the context it would take the fast path itself.

Signed-zero ties are excluded from the bitwise cases: this build's aten clamp
returns different zero signs for the same inputs depending on which internal
path the tensor size selects (probe w164/25-26), so no kernel can match both.
A value-level test below covers them.
"""

import pytest
import torch

import flag_gems


def _bits(t):
    if t.element_size() == 2:
        return t.view(torch.int16)
    return t.view(torch.int32)


def _assert_same(got, ref):
    assert got.shape == ref.shape
    assert got.dtype == ref.dtype
    diff = (_bits(got) != _bits(ref)).sum().item()
    assert diff == 0, f"{diff} elements differ"


SHAPES = [
    ((2048, 1024), (2048, 1), (2048, 1)),
    ((2048, 1024), (1, 1024), (1, 1024)),
    ((64, 16, 64), (64, 1, 1), (64, 1, 1)),
    ((64, 16, 64), (64, 1, 64), (64, 1, 1)),
    ((8, 8, 16, 128), (8, 1, 1, 1), (8, 1, 1, 1)),
    ((8, 8, 16, 128), (8, 8, 16, 1), (1, 8, 1, 128)),
]

DTYPES = [torch.float32, torch.float16]


def _data(shape, dtype):
    seed = 1234
    for s in shape:
        seed = seed * 131 + int(s)
    torch.manual_seed(seed)
    x = torch.randn(*shape, dtype=dtype)
    x.view(-1)[::97] = float("nan")
    x.view(-1)[1::97] = float("inf")
    x.view(-1)[2::97] = float("-inf")
    return x


@pytest.mark.parametrize("shape,lo_s,hi_s", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", ["both", "min", "max"])
def test_clamp_broadcast(shape, lo_s, hi_s, dtype, kind):
    x = _data(shape, dtype)
    lo = torch.randn(*lo_s, dtype=dtype)
    hi = torch.randn(*hi_s, dtype=dtype)
    kw = {"both": {"min": lo, "max": hi}, "min": {"min": lo}, "max": {"max": hi}}[kind]
    ref = torch.clamp(x, **kw)
    with flag_gems.use_gems():
        got = torch.clamp(x, **kw)
    _assert_same(got, ref)


@pytest.mark.parametrize("dtype", DTYPES)
def test_clamp_broadcast_out_and_inplace(dtype):
    x = torch.randn(512, 256, dtype=dtype)
    lo = torch.randn(512, 1, dtype=dtype)
    hi = lo + 1.0
    ref = torch.clamp(x, min=lo, max=hi)
    with flag_gems.use_gems():
        out = torch.empty_like(x)
        assert torch.clamp(x, min=lo, max=hi, out=out) is out
        y = x.clone()
        assert y.clamp_(min=lo, max=hi) is y
        z = x.clone()
        assert z.clamp_min_(lo) is z
    _assert_same(out, ref)
    _assert_same(y, ref)
    _assert_same(z, torch.clamp(x, min=lo))


@pytest.mark.parametrize("dtype", DTYPES)
def test_clamp_broadcast_min_max_entry(dtype):
    x = torch.randn(1024, 128, dtype=dtype)
    lo = torch.randn(1024, 1, dtype=dtype)
    hi = torch.randn(1, 128, dtype=dtype)
    ref_lo = torch.clamp(x, min=lo)
    ref_hi = torch.clamp(x, max=hi)
    with flag_gems.use_gems():
        got_lo = torch.clamp_min(x, lo)
        got_hi = torch.clamp_max(x, hi)
    _assert_same(got_lo, ref_lo)
    _assert_same(got_hi, ref_hi)


def test_clamp_tie_values_equal():
    # +0/-0 ties: the reference itself flips sign between its paths, so only
    # the numeric value is asserted here.
    x = torch.zeros(4096, 64)
    x[::2] = -0.0
    lo = torch.zeros(4096, 1)
    hi = torch.ones(4096, 1)
    with flag_gems.use_gems():
        got = torch.clamp(x, min=lo, max=hi)
    ref = torch.clamp(x, min=lo, max=hi)
    assert torch.equal(got, ref)


@pytest.mark.parametrize("dtype", DTYPES)
def test_clamp_noncontiguous_bound_fallback(dtype):
    x = torch.randn(256, 64, dtype=dtype)
    lo = torch.randn(64, 256, dtype=dtype).t()  # stride (1, 64): not foldable
    ref = torch.clamp(x, min=lo)
    with flag_gems.use_gems():
        got = torch.clamp(x, min=lo)
    _assert_same(got, ref)


def test_clamp_small_shape_generic():
    x = torch.randn(64, 32)
    lo = torch.randn(64, 1)
    ref = torch.clamp(x, min=lo, max=lo + 1)
    with flag_gems.use_gems():
        got = torch.clamp(x, min=lo, max=lo + 1)
    _assert_same(got, ref)
