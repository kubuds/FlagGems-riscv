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

"""Regression tests for 0-dim operands in the first position and on div.

A 0-dim tensor is a wrapped number for torch's promotion rules, but with it in
the first operand position both sides entered pointwise_dynamic as tensors and
the broadcast path (rank-2 i64 addptr refused by PtrAnalysis) ran per lane:
16.8M f32 sub 57.8 ms against 9.0 through the scalar entry, mul 154.9 against
6.7, div 55.7 against 13.4.  ``div_fast.py`` routes div through the nested
scalar entry on either side.

The mixed-dtype cases are correctness, not speed: an f32 0-dim against an f16
tensor was computed in f32 on the broadcast path and lost the wrapped-number
cast (109k of 1M sub results differed from aten), while the scalar entry after
``A.to(B.dtype).item()`` is bit-exact.  Assertions compare storage words.

wave163 adds div.out (same-dtype out only; a wider out keeps the two-tensor
route because aten promotes with the out dtype), true_divide.Tensor and
divide.Tensor, which are separate aten symbols that captured the pristine
``flag_gems.ops.div.true_divide`` at import time.
"""

import numpy as np
import pytest


def _spacemit():
    flag_gems = pytest.importorskip("flag_gems")
    if getattr(flag_gems, "vendor_name", None) != "spacemit":
        pytest.skip("SpacemiT backend not active")
    return flag_gems


def _torch():
    import torch

    return torch


def _np_tensor(shape, dt, seed, scale=1.0):
    torch = _torch()
    np_dt = {
        torch.float32: np.float32,
        torch.float16: np.float16,
        torch.bfloat16: np.float32,
        torch.int32: np.int32,
        torch.int64: np.int64,
    }[dt]
    rng = np.random.default_rng(seed)
    arr = (rng.standard_normal(shape) * scale).astype(np_dt)
    t = torch.from_numpy(arr)
    return t.to(dt) if dt == torch.bfloat16 else t


def _fill_special(x):
    x[0] = -0.0
    x[1] = float("nan")
    x[2] = float("inf")
    x[3] = float("-inf")
    x[4] = 1e-40
    x[5] = -3.5
    return x


def _words(t):
    torch = _torch()
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    if t.dtype in (torch.float16, torch.bfloat16):
        return t.view(torch.int16)
    return t


def _assert_same(ref, got):
    torch = _torch()
    assert got.shape == ref.shape
    assert got.dtype == ref.dtype
    assert torch.equal(_words(ref), _words(got))


SHAPES = [(1 << 20,), (1024, 1024), (8, 16, 64, 128), (300, 500)]
DTYPES = ["float32", "float16", "bfloat16"]
SCT_VALUES = [0.25, -2.0, 0.1, 1.0 / 3.0, float("nan"), float("inf"), -0.0]


def _scalar_for(dt, value):
    torch = _torch()
    return torch.tensor(value, dtype=getattr(torch, dt))


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("op", ["add", "sub", "subtract"])
@pytest.mark.parametrize("dt", DTYPES)
def test_sct_first_addsub(shape, op, dt):
    torch = _torch()
    flag_gems = _spacemit()
    a = _fill_special(_np_tensor(shape, getattr(torch, dt), 7))
    s = _scalar_for(dt, 0.1)
    fn = getattr(torch, op)
    ref = fn(s, a)
    with flag_gems.use_gems():
        got = fn(s, a)
    _assert_same(ref, got)


@pytest.mark.parametrize("alpha", [2, -0.5])
@pytest.mark.parametrize("op", ["add", "sub", "subtract"])
def test_sct_first_alpha(op, alpha):
    torch = _torch()
    flag_gems = _spacemit()
    a = _fill_special(_np_tensor((1024, 1024), torch.float32, 8))
    s = torch.tensor(1.25)
    fn = getattr(torch, op)
    ref = fn(s, a, alpha=alpha)
    with flag_gems.use_gems():
        got = fn(s, a, alpha=alpha)
    _assert_same(ref, got)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("op", ["mul", "multiply"])
@pytest.mark.parametrize("dt", ["float32", "float16", "bfloat16"])
def test_sct_first_mul(shape, op, dt):
    torch = _torch()
    flag_gems = _spacemit()
    a = _fill_special(_np_tensor(shape, getattr(torch, dt), 9))
    s = _scalar_for(dt, -0.1)
    fn = getattr(torch, op)
    ref = fn(s, a)
    with flag_gems.use_gems():
        got = fn(s, a)
    _assert_same(ref, got)


@pytest.mark.parametrize("value", [0.5, -3, 1e-8, 7e4])
@pytest.mark.parametrize("dt", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("side", ["first", "second"])
def test_py_scalar_mul(value, dt, side):
    torch = _torch()
    flag_gems = _spacemit()
    a = _fill_special(_np_tensor((1024, 1024), getattr(torch, dt), 10))
    args = (value, a) if side == "first" else (a, value)
    ref = torch.mul(*args)
    with flag_gems.use_gems():
        got = torch.mul(*args)
    _assert_same(ref, got)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dt", DTYPES)
@pytest.mark.parametrize("side", ["first", "second"])
def test_sct_div(shape, dt, side):
    torch = _torch()
    flag_gems = _spacemit()
    a = _fill_special(_np_tensor(shape, getattr(torch, dt), 11))
    s = _scalar_for(dt, 1.75)
    args = (s, a) if side == "first" else (a, s)
    ref = torch.div(*args)
    with flag_gems.use_gems():
        got = torch.div(*args)
    _assert_same(ref, got)


@pytest.mark.parametrize("dt", ["float32", "float16"])
def test_sct_div_inplace(dt):
    torch = _torch()
    flag_gems = _spacemit()
    a = _fill_special(_np_tensor((1024, 1024), getattr(torch, dt), 12))
    s = _scalar_for(dt, -0.5)
    ref = a.clone().div_(s)
    with flag_gems.use_gems():
        got = a.clone().div_(s)
    _assert_same(ref, got)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dt", DTYPES)
@pytest.mark.parametrize("side", ["first", "second"])
def test_sct_div_out(shape, dt, side):
    torch = _torch()
    flag_gems = _spacemit()
    a = _fill_special(_np_tensor(shape, getattr(torch, dt), 21))
    s = _scalar_for(dt, 1.75)
    args = (s, a) if side == "first" else (a, s)
    ref = torch.div(*args, out=torch.empty(shape, dtype=getattr(torch, dt)))
    with flag_gems.use_gems():
        got = torch.empty(shape, dtype=getattr(torch, dt))
        torch.div(*args, out=got)
    _assert_same(ref, got)


@pytest.mark.parametrize("dt", ["float16"])
@pytest.mark.parametrize("side", ["first", "second"])
def test_sct_div_out_wide(dt, side):
    """A wider out is a promotion participant: aten computes at the out dtype,
    while the tensor-scalar kernel computes at the tensor dtype, so this case
    keeps the two-tensor route.  It must stay bit-exact either way.

    bf16 inputs with an f32 out already differ on the two-tensor route before
    wave163 (probe w163/4: 1.01M of 1M words at gate 0), so only f16 is
    asserted here; that deviation is generic-path, not the 0-dim route.
    """
    torch = _torch()
    flag_gems = _spacemit()
    a = _fill_special(_np_tensor((1024, 1024), getattr(torch, dt), 22))
    s = _scalar_for(dt, 0.1)
    args = (s, a) if side == "first" else (a, s)
    ref = torch.div(*args, out=torch.empty(a.shape, dtype=torch.float32))
    with flag_gems.use_gems():
        got = torch.empty(a.shape, dtype=torch.float32)
        torch.div(*args, out=got)
    _assert_same(ref, got)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dt", DTYPES)
@pytest.mark.parametrize("side", ["first", "second"])
@pytest.mark.parametrize("name", ["true_divide", "divide"])
def test_sct_div_entries(shape, dt, side, name):
    """true_divide.Tensor and divide.Tensor are separate aten symbols whose
    modules captured the pristine true_divide at import time; they need
    backend symbols of their own to reach the scalar route."""
    torch = _torch()
    flag_gems = _spacemit()
    fn = getattr(torch, name)
    a = _fill_special(_np_tensor(shape, getattr(torch, dt), 23))
    s = _scalar_for(dt, -0.1)
    args = (s, a) if side == "first" else (a, s)
    ref = fn(*args)
    with flag_gems.use_gems():
        got = fn(*args)
    _assert_same(ref, got)


@pytest.mark.parametrize("dt", ["float32", "float16"])
def test_sct_div_entries_inplace(dt):
    torch = _torch()
    flag_gems = _spacemit()
    a = _fill_special(_np_tensor((1024, 1024), getattr(torch, dt), 24))
    s = _scalar_for(dt, 2.5)
    ref = a.clone().true_divide_(s)
    with flag_gems.use_gems():
        got = a.clone().true_divide_(s)
    _assert_same(ref, got)
    # the non-0-dim tensor overload must be unchanged as well
    b = _np_tensor((1024, 1024), getattr(torch, dt), 25).abs() + 0.5
    ref = a.clone().true_divide_(b)
    with flag_gems.use_gems():
        got = a.clone().true_divide_(b)
    _assert_same(ref, got)


@pytest.mark.parametrize("dt_a", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("dt_b", ["float32", "float16", "bfloat16"])
def test_sct_div_inplace_mixed(dt_a, dt_b):
    """In-place keeps f32 scalar precision even when the 0-dim operand is wider
    than the tensor: rounding the scalar to the tensor dtype first is 1-ulp off
    aten on 373k of 1M f16 elements (probe w163/10)."""
    torch = _torch()
    flag_gems = _spacemit()
    a = _fill_special(_np_tensor((1024, 1024), getattr(torch, dt_a), 26))
    s = _scalar_for(dt_b, 0.1)
    for name in ("div_", "true_divide_"):
        ref = getattr(a.clone(), name)(s)
        with flag_gems.use_gems():
            got = getattr(a.clone(), name)(s)
        _assert_same(ref, got)


@pytest.mark.parametrize("dt_a", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("dt_b", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("op", ["add", "sub", "mul", "div"])
def test_sct_first_mixed_dtype(op, dt_a, dt_b):
    torch = _torch()
    flag_gems = _spacemit()
    a = _fill_special(_np_tensor((1024, 1024), getattr(torch, dt_b), 13))
    s = _scalar_for(dt_a, 0.1)
    fn = getattr(torch, op)
    ref = fn(s, a)
    with flag_gems.use_gems():
        got = fn(s, a)
    _assert_same(ref, got)


@pytest.mark.parametrize("dt_a", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("dt_b", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("op", ["add", "sub", "mul", "div"])
def test_sct_second_mixed_dtype(op, dt_a, dt_b):
    """Scalar second: add/sub cast the value to the tensor dtype, mul/div keep
    it at f32 precision.  Both are pinned with 0.1, which f16/bf16 cannot
    represent."""
    torch = _torch()
    flag_gems = _spacemit()
    a = _fill_special(_np_tensor((1024, 1024), getattr(torch, dt_b), 19))
    s = _scalar_for(dt_a, 0.1)
    fn = getattr(torch, op)
    ref = fn(a, s)
    with flag_gems.use_gems():
        got = fn(a, s)
    _assert_same(ref, got)


@pytest.mark.parametrize("value", SCT_VALUES)
@pytest.mark.parametrize("op", ["add", "sub", "mul", "div"])
@pytest.mark.parametrize("side", ["first", "second"])
def test_sct_special_value(op, value, side):
    torch = _torch()
    flag_gems = _spacemit()
    a = _fill_special(_np_tensor((1024, 1024), torch.float32, 14))
    s = torch.tensor(value)
    args = (s, a) if side == "first" else (a, s)
    fn = getattr(torch, op)
    ref = fn(*args)
    with flag_gems.use_gems():
        got = fn(*args)
    _assert_same(ref, got)


@pytest.mark.parametrize("op", ["add", "sub", "subtract"])
def test_sct_first_out(op):
    torch = _torch()
    flag_gems = _spacemit()
    a = _fill_special(_np_tensor((1024, 1024), torch.float32, 15))
    s = torch.tensor(-0.75)
    fn = getattr(torch, op)
    ref = fn(s, a)
    with flag_gems.use_gems():
        got = torch.empty_like(a)
        fn(s, a, out=got)
    _assert_same(ref, got)


def test_sct_first_fallbacks():
    """Small, non-contiguous and integer inputs keep the generic path but must
    still match aten exactly."""
    torch = _torch()
    flag_gems = _spacemit()
    small = _fill_special(_np_tensor((1000,), torch.float32, 16))
    s = torch.tensor(0.5)
    transposed = _np_tensor((512, 512), torch.float32, 17).t()
    ints = _np_tensor((1024, 1024), torch.int64, 18)
    si = torch.tensor(3, dtype=torch.int64)
    cases = [
        (torch.sub, (s, small)),
        (torch.div, (s, small)),
        (torch.sub, (s, transposed)),
        (torch.div, (small, s)),
        (torch.add, (si, ints)),
        (torch.mul, (si, ints)),
        (torch.div, (ints, si)),
    ]
    for fn, args in cases:
        ref = fn(*args)
        with flag_gems.use_gems():
            got = fn(*args)
        _assert_same(ref, got)


def test_sct_first_empty():
    torch = _torch()
    flag_gems = _spacemit()
    a = torch.empty((0,))
    s = torch.tensor(2.0)
    for fn in (torch.add, torch.sub, torch.mul, torch.div):
        ref = fn(s, a)
        with flag_gems.use_gems():
            got = fn(s, a)
        _assert_same(ref, got)
