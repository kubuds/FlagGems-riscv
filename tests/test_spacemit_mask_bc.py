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

"""Regression tests for the SpacemiT broadcast masked_fill / comparison paths.

Both ops used to fall through to the generic ``pointwise_dynamic`` kernel as
soon as an operand was broadcast: its rank-4 i64 addptr is refused by
PtrAnalysis and the whole body runs per lane (masked_fill 498 ms and lt 112 ms
at 16.8M elements, against 4.8 / 6.8 ms on the folded kernel).

The paths fold the trailing output dims into one column block, split the row
index into at most three levels with per-tensor strides, and read the boolean
mask through a uint8 view (torch.bool is an i1 pointer on this backend and the
load never vectorises).  Masked-fill with a mask that is constant across the
column block is a bit-select, so the result must be bit-exact - NaN payloads
and -0.0 included; the assertions below compare storage words for that reason.

Inputs come from numpy: ``torch.randn`` is itself a gems op, so a re-seeded
torch generator does not reproduce a reference run, and a reference computed
inside the gems context would run the kernel under test.
"""

import numpy as np
import pytest


def _spacemit():
    flag_gems = pytest.importorskip("flag_gems")
    if getattr(flag_gems, "vendor_name", None) != "spacemit":
        pytest.skip("SpacemiT backend not active")
    return flag_gems


def _np_tensor(shape, dt, seed):
    import torch

    np_dt = np.float32 if dt == torch.float32 else np.float16
    rng = np.random.default_rng(seed)
    return torch.from_numpy(rng.standard_normal(shape).astype(np_dt))


def _np_mask(shape, seed, prob=0.3):
    import torch

    rng = np.random.default_rng(seed)
    return torch.from_numpy(rng.random(shape) < prob)


def _words(t):
    import torch

    if t.dtype == torch.float32:
        return t.view(torch.int32)
    if t.dtype == torch.float16:
        return t.view(torch.int16)
    return t


def _assert_same(ref, got):
    import torch

    assert got.shape == ref.shape
    assert got.dtype == ref.dtype
    if ref.dtype in (torch.float32, torch.float16):
        assert torch.equal(_words(ref), _words(got))
    else:
        assert torch.equal(ref, got)


MFILL_CASES = [
    ((1024, 1024), (1024, 1)),
    ((1024, 1024), (1, 1024)),
    ((1024, 1024), (1024, 1024)),
    ((2, 4, 512, 512), (1, 1, 512, 512)),
    ((2, 4, 512, 512), (1, 4, 1, 512)),
    ((2, 4, 512, 512), (2, 1, 512, 1)),
    ((64, 256, 256), (64, 1, 256)),
    ((2048, 1024), (1024,)),
]


@pytest.mark.parametrize("shape,mask_shape", MFILL_CASES)
@pytest.mark.parametrize("dt", ["float32", "float16"])
@pytest.mark.parametrize("value", [-1.0, 0.0, 3.5])
def test_masked_fill_broadcast(shape, mask_shape, dt, value):
    import torch

    flag_gems = _spacemit()
    x = _np_tensor(shape, getattr(torch, dt), 11)
    mask = _np_mask(mask_shape, 12)
    ref = torch.masked_fill(x, mask, value)
    with flag_gems.use_gems():
        got = torch.masked_fill(x, mask, value)
    _assert_same(ref, got)


@pytest.mark.parametrize("shape,mask_shape", MFILL_CASES)
@pytest.mark.parametrize("dt", ["float32", "float16"])
def test_masked_fill_inplace(shape, mask_shape, dt):
    import torch

    flag_gems = _spacemit()
    x = _np_tensor(shape, getattr(torch, dt), 21)
    mask = _np_mask(mask_shape, 22)
    ref = x.clone().masked_fill_(mask, -2.0)
    got = x.clone()
    with flag_gems.use_gems():
        out = got.masked_fill_(mask, -2.0)
    assert out.data_ptr() == got.data_ptr()
    _assert_same(ref, got)


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
@pytest.mark.parametrize("dt", ["float32", "float16"])
def test_masked_fill_special_values(value, dt):
    import torch

    flag_gems = _spacemit()
    x = _np_tensor((1024, 1024), getattr(torch, dt), 31)
    x[0, 0] = -0.0
    x[1, 1] = float("nan")
    x[2, 2] = float("-inf")
    mask = _np_mask((1024, 1), 32)
    ref = torch.masked_fill(x, mask, value)
    with flag_gems.use_gems():
        got = torch.masked_fill(x, mask, value)
    _assert_same(ref, got)


def test_masked_fill_noncontiguous():
    import torch

    flag_gems = _spacemit()
    x = _np_tensor((1024, 2048), torch.float32, 41)
    mask = _np_mask((1024, 1), 42)
    ref = torch.masked_fill(x[:, ::2], mask, -1.0)
    with flag_gems.use_gems():
        got = torch.masked_fill(x[:, ::2], mask, -1.0)
    _assert_same(ref, got)
    xt = _np_tensor((2048, 1024), torch.float32, 43).t()
    maskt = _np_mask((1024, 1), 44)
    ref = torch.masked_fill(xt, maskt, -1.0)
    with flag_gems.use_gems():
        got = torch.masked_fill(xt, maskt, -1.0)
    _assert_same(ref, got)


CMP_SHAPES = [
    ((1024, 1024), (1024, 1024)),
    ((1024, 1024), (1024, 1)),
    ((1024, 1024), (1, 1024)),
    ((2, 4, 512, 512), (1, 1, 512, 512)),
    ((2, 4, 512, 512), (1, 4, 1, 512)),
    ((2, 4, 512, 512), (2, 1, 512, 1)),
    ((64, 256, 256), (1, 256, 1)),
    ((2048, 1024), (1024,)),
    ((1024, 1024), (1, 1)),
]

OPS = ["eq", "ne", "lt", "le", "gt", "ge"]


@pytest.mark.parametrize("shape,bshape", CMP_SHAPES)
@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("dt", ["float32", "float16"])
def test_compare_broadcast(shape, bshape, op, dt):
    import torch

    flag_gems = _spacemit()
    a = _np_tensor(shape, getattr(torch, dt), 51)
    b = _np_tensor(bshape, getattr(torch, dt), 52)
    fn = getattr(torch, op)
    ref = fn(a, b)
    with flag_gems.use_gems():
        got = fn(a, b)
    _assert_same(ref, got)


@pytest.mark.parametrize("op", OPS)
def test_compare_nan_inf(op):
    import torch

    flag_gems = _spacemit()
    a = _np_tensor((1024, 1024), torch.float32, 61)
    b = _np_tensor((1024, 1), torch.float32, 62)
    af = a.view(-1)
    bf = b.view(-1)
    af[0] = float("nan")
    af[1] = float("inf")
    af[2] = -0.0
    bf[0] = float("nan")
    bf[1] = float("inf")
    bf[2] = 0.0
    fn = getattr(torch, op)
    ref = fn(a, b)
    with flag_gems.use_gems():
        got = fn(a, b)
    _assert_same(ref, got)


def test_compare_noncontiguous():
    import torch

    flag_gems = _spacemit()
    a = _np_tensor((1024, 2048), torch.float32, 71)[:, ::2]
    b = _np_tensor((1024, 1), torch.float32, 72)
    ref = torch.lt(a, b)
    with flag_gems.use_gems():
        got = torch.lt(a, b)
    _assert_same(ref, got)


def test_masked_fill_int_fallback():
    import torch

    flag_gems = _spacemit()
    g = np.random.default_rng(81)
    x = torch.from_numpy(g.integers(-50, 50, (512, 512)).astype(np.int32))
    m = torch.from_numpy(g.random((512, 1)) < 0.4)
    ref = torch.masked_fill(x, m, -7)
    with flag_gems.use_gems():
        got = torch.masked_fill(x, m, -7)
    _assert_same(ref, got)
