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
"""Broadcast maximum / minimum on the spacemit backend (wave159).

The fast path folds the trailing out dims into one column block and keeps the
row index in at most three levels, so a broadcast operand is either dense or a
per-row scalar over that block.  These tests pin the results bit for bit
against aten (NaN payloads and signed zeros included), for the folded path,
the small same-shape path and the generic fallback alike.

References are always computed outside ``use_gems``: inside the context the
reference itself would take the fast path.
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
    assert torch.equal(_bits(got), _bits(ref)), (
        f"{( _bits(got) != _bits(ref)).sum().item()} elements differ"
    )


SHAPES = [
    ((2, 8, 64, 64), (1, 8, 1, 64)),
    ((512, 512), (512, 1)),
    ((1, 512), (512, 512)),
    ((2, 1, 32, 32), (2, 32, 32, 32)),
    ((1024, 64), (64,)),
    ((256, 256), (256, 1)),
    ((512, 512), (512, 512)),
    ((128, 32), (1, 32)),
]
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
OPS = [torch.maximum, torch.minimum]


@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("sa,sb", SHAPES)
def test_broadcast_matches_aten(op, dtype, sa, sb):
    torch.manual_seed(0)
    a = torch.randn(sa).to(dtype)
    b = torch.randn(sb).to(dtype)
    ref = op(a, b)
    with flag_gems.use_gems():
        got = op(a, b)
    _assert_same(got, ref)


@pytest.mark.parametrize("dtype", DTYPES)
def test_small_shapes_match_aten(dtype):
    torch.manual_seed(1)
    for n in (256, 300, 1000, 16384):
        a = torch.randn(n).to(dtype)
        b = torch.randn(n).to(dtype)
        ref_max, ref_min = torch.maximum(a, b), torch.minimum(a, b)
        with flag_gems.use_gems():
            got_max, got_min = torch.maximum(a, b), torch.minimum(a, b)
        _assert_same(got_max, ref_max)
        _assert_same(got_min, ref_min)


SPECIAL = [float("nan"), 0.0, -0.0, float("inf"), -float("inf"), 2.0, -3.0, 5.0]


@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("size", [8, 512])
def test_special_values(op, size):
    a = torch.tensor([SPECIAL], dtype=torch.float32).repeat(size, 1).contiguous()
    col = torch.tensor(SPECIAL, dtype=torch.float32).reshape(-1, 1)
    col = col.repeat((size + len(SPECIAL) - 1) // len(SPECIAL), 1)[:size]
    row = torch.tensor([SPECIAL], dtype=torch.float32)
    same = torch.tensor([SPECIAL], dtype=torch.float32).repeat(size, 1).contiguous()
    for b in (col, row, same):
        ref = op(a, b)
        with flag_gems.use_gems():
            got = op(a, b)
        _assert_same(got, ref)


@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16])
def test_special_values_lowp(dt):
    a = torch.tensor([SPECIAL], dtype=dt).repeat(64, 1).contiguous()
    col = torch.tensor(SPECIAL, dtype=dt).reshape(-1, 1).repeat(8, 1)
    for op in OPS:
        ref = op(a, col)
        with flag_gems.use_gems():
            got = op(a, col)
        _assert_same(got, ref)


@pytest.mark.parametrize("op", OPS)
def test_non_contiguous_falls_back(op):
    torch.manual_seed(2)
    a = torch.randn(256, 512)
    b = torch.randn(256, 1)
    ref = op(a, b)
    with flag_gems.use_gems():
        got = op(a, b)
    _assert_same(got, ref)

    a2 = torch.randn(512, 256).t()          # (256, 512), non-contiguous
    assert not a2.is_contiguous()
    ref2 = op(a2, b)
    with flag_gems.use_gems():
        got2 = op(a2, b)
    _assert_same(got2, ref2)


@pytest.mark.parametrize("op", OPS)
def test_1d_and_scalar_fall_back(op):
    torch.manual_seed(3)
    a = torch.randn(1 << 20)
    s = torch.tensor([1.5])
    ref = op(a, s)
    with flag_gems.use_gems():
        got = op(a, s)
    _assert_same(got, ref)


def test_incompatible_shapes_raise():
    a = torch.randn(3, 4)
    b = torch.randn(5, 4)
    with flag_gems.use_gems():
        # flag_gems raises ValueError from shape_utils where aten raises
        # RuntimeError; the type differs but the call must not silently pass.
        with pytest.raises((RuntimeError, ValueError)):
            torch.maximum(a, b)


def test_int_dtype_matches_aten():
    torch.manual_seed(4)
    a = torch.randint(-50, 50, (512, 512), dtype=torch.int32)
    b = torch.randint(-50, 50, (1, 512), dtype=torch.int32)
    ref = torch.maximum(a, b)
    with flag_gems.use_gems():
        got = torch.maximum(a, b)
    assert torch.equal(got, ref)
