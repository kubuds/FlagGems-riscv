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

"""Regression tests for the SpacemiT transcendental fast paths (wave155).

Before this batch every one of these ops lowered to a scalar libm call on the
f32 carrier inside the generic pointwise kernel: at 16.8M f16 elements exp
21.9 ms, sqrt 19.2, sigmoid 20.0, tanh 23.9, and log 14.5 (the poly-log2 fast
path from campaign 1013pm).  The direct kernels evaluate a polynomial in f32
(``fastmath.exp_fast1``, exact 1.0 at 0 since it fits (2^f-1)/f; a degree-4
``log2(1+f)/f`` fit for the f16 log; rsqrt bit seed + 3 Newton steps for the
f16 sqrt) and round once on the store.

Invariants under test:
  * public entries stay inside the repo tolerance (atol 1e-4, rtol 1e-3 f16 /
    1.3e-6 f32);
  * no-out, ``out=`` and in-place share one kernel, so they are bitwise equal;
  * specials keep aten semantics (NaN positions, +-inf, sign of zero);
  * f32 exp(0)/sigmoid(0)/tanh(0) are exact (through-1 fit).

Inputs are built from numpy: ``torch.randn`` is itself a gems op, so a
re-seeded torch generator does not reproduce a reference run.
"""

import numpy as np
import pytest


def _spacemit():
    flag_gems = pytest.importorskip("flag_gems")
    if getattr(flag_gems, "vendor_name", None) != "spacemit":
        pytest.skip("SpacemiT backend not active")
    return flag_gems


def _arr(shape, dt, seed, kind):
    np_dt = np.float32 if dt == "float32" else np.float16
    rng = np.random.default_rng(seed)
    if kind == "normal":
        a = rng.standard_normal(shape) * 2.0
    elif kind == "positive":
        a = rng.random(shape) * 8.0 + 0.01
    else:
        a = rng.random(shape) * 100.0
    return __import__("torch").from_numpy(a.astype(np_dt))


_SHAPES = [(1 << 20,), (1 << 20) + 7, (3, 7, 4096), (65536,), (100003,)]
_RTOL = {"float16": 1e-3, "float32": 1.3e-6}


def _check(res, ref, dt, tag):
    import torch

    torch.testing.assert_close(
        res, ref, atol=1e-4, rtol=_RTOL[dt], equal_nan=True, msg=tag
    )


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("dt", ["float32", "float16"])
@pytest.mark.parametrize(
    "op,kind",
    [
        ("exp", "normal"),
        ("log", "positive"),
        ("log2", "positive"),
        ("log10", "positive"),
        ("sqrt", "positive"),
        ("sigmoid", "normal"),
        ("tanh", "normal"),
    ],
)
def test_transcend_matches_torch(shape, dt, op, kind):
    import torch

    flag_gems = _spacemit()
    t = _arr(shape, dt, 31, kind)
    fn = getattr(torch, op)
    ref = fn(t)
    with flag_gems.use_gems():
        res = fn(t)
    _check(res, ref, dt, f"{op} {dt} {shape}")


@pytest.mark.parametrize("dt", ["float32", "float16"])
@pytest.mark.parametrize("op", ["exp", "sqrt", "sigmoid", "tanh"])
def test_transcend_out_and_inplace_bitwise(dt, op, monkeypatch):
    import torch

    flag_gems = _spacemit()
    t = _arr((1 << 20,), dt, 32, "positive" if op == "sqrt" else "normal")
    fn = getattr(torch, op)
    with flag_gems.use_gems():
        ref = fn(t)
        inplace = t.clone()
        getattr(torch, op + "_")(inplace)
        out = None
        if op == "exp":  # the only out= variant registered by this backend
            out = torch.empty_like(t)
            fn(t, out=out)
    assert torch.equal(inplace, ref), (op, dt, "in-place")
    if out is not None:
        assert torch.equal(out, ref), (op, dt, "out=")


@pytest.mark.parametrize("dt", ["float32", "float16"])
def test_transcend_specials(dt):
    import torch

    flag_gems = _spacemit()
    if dt == "float16":
        vals = [0.0, -0.0, 1.0, -1.0, float("inf"), float("-inf"), float("nan"), 1e-7]
        t = torch.tensor(vals, dtype=torch.float16)
    else:
        t = torch.tensor(
            [0.0, -0.0, 1.0, -1.0, float("inf"), float("-inf"), float("nan"), 1e-7],
            dtype=torch.float32,
        )
    for op in ("exp", "log", "log2", "log10", "sqrt", "sigmoid", "tanh"):
        fn = getattr(torch, op)
        ref = fn(t)
        with flag_gems.use_gems():
            res = fn(t)
        # NaN positions must match exactly
        assert torch.equal(torch.isnan(res), torch.isnan(ref)), (op, dt, res, ref)
        # sign of zero must match (-0.0 -> -0.0 for sqrt/tanh)
        zmask = (res == 0) | (ref == 0)
        assert torch.equal(
            torch.signbit(res[zmask]), torch.signbit(ref[zmask])
        ), (op, dt, res, ref)
        _check(res, ref, dt, f"specials {op} {dt}")


@pytest.mark.parametrize("dt", ["float32", "float16"])
def test_exp_zero_exact(dt):
    """The through-1 fit must give exp(0) == 1.0 exactly, tanh(0) == 0."""
    import torch

    flag_gems = _spacemit()
    t = torch.tensor([0.0, -0.0], dtype=getattr(torch, dt))
    with flag_gems.use_gems():
        e = torch.exp(t)
        s = torch.sigmoid(t)
        th = torch.tanh(t)
    assert e[0].item() == 1.0 and e[1].item() == 1.0
    # the reciprocal lands within 1 ulp of 0.5; f16 rounds to exactly 0.5
    assert abs(s[0].item() - 0.5) <= 2 ** -24 and abs(s[1].item() - 0.5) <= 2 ** -24
    assert th[0].item() == 0.0 and th[1].item() == 0.0
    assert torch.signbit(th[1]).item(), "tanh(-0.0) must keep the sign"


@pytest.mark.parametrize("dt", ["float32", "float16"])
@pytest.mark.parametrize("shape", [(1 << 20,), (3, 7, 4096), (1 << 20) + 5])
def test_where_fast_bitwise(dt, shape):
    import torch

    flag_gems = _spacemit()
    torch_dt = getattr(torch, dt)
    rng = np.random.default_rng(33)
    np_dt = np.float32 if dt == "float32" else np.float16
    c_np = rng.random(shape) < 0.5
    a = torch.from_numpy((rng.standard_normal(shape) * 2).astype(np_dt))
    b = torch.from_numpy((rng.standard_normal(shape) * 2).astype(np_dt))
    c = torch.from_numpy(c_np)
    ref = torch.where(c, a, b)
    with flag_gems.use_gems():
        res = torch.where(c, a, b)
        out = torch.empty_like(a)
        torch.where(c, a, b, out=out)
    assert torch.equal(res, ref), (dt, shape)
    assert torch.equal(out, ref), (dt, shape, "out=")
    # aliasing: out is self
    aa = a.clone()
    with flag_gems.use_gems():
        torch.where(c, aa, b, out=aa)
    assert torch.equal(aa, ref), (dt, shape, "alias")
