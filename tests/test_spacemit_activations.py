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

"""Regression tests for the SpacemiT activation fast paths (wave156).

Before this batch gelu/gelu(tanh)/silu/elu all lowered their transcendental to
a scalar libm call on the f32 carrier: at 16.8M f16 elements gelu 36.3 ms,
gelu_tanh 27.6, silu 21.8, elu 16.7, and erf (which gelu used) 117.7 ms.  The
direct kernels evaluate ``fastmath.erfc_abs`` (Abramowitz-Stegun 7.1.26, ~2e-7
relative), ``fastmath.tanh_fast`` (exp_fast1 + 3-Newton reciprocal) and
``fastmath.exp_fast1`` on the f32 carrier and round once on the store.

Invariants under test:
  * public entries stay inside the repo tolerance (atol 1e-4, rtol 1e-3 f16 /
    1.3e-6 f32);
  * in-place variants equal the out-of-place result;
  * specials keep aten semantics (NaN positions, +-inf, sign of zero);
  * the broadcast where path (condition (1,N)/(N,1)/(N,) or a scalar operand)
    is bitwise equal to aten, out= included.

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


def _arr(shape, dt, seed, scale=3.0):
    import torch

    np_dt = np.float32 if dt == "float32" else np.float16
    rng = np.random.default_rng(seed)
    return torch.from_numpy((rng.standard_normal(shape) * scale).astype(np_dt))


_SHAPES = [(1 << 20,), (1 << 20) + 7, (3, 7, 4096), (65536,), (65537,)]
_RTOL = {"float16": 1e-3, "float32": 1.3e-6}


def _check(res, ref, dt, tag):
    import torch

    torch.testing.assert_close(
        res, ref, atol=1e-4, rtol=_RTOL[dt], equal_nan=True, msg=tag
    )


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("dt", ["float32", "float16"])
@pytest.mark.parametrize(
    "op",
    ["gelu", "gelu_tanh", "silu", "elu", "elu_alpha2", "erf"],
)
def test_activation_matches_torch(shape, dt, op):
    import torch

    flag_gems = _spacemit()
    t = _arr(shape, dt, 41)
    if op == "gelu":
        fn = lambda x: torch.nn.functional.gelu(x)  # noqa: E731
    elif op == "gelu_tanh":
        fn = lambda x: torch.nn.functional.gelu(x, approximate="tanh")  # noqa: E731
    elif op == "silu":
        fn = lambda x: torch.nn.functional.silu(x)  # noqa: E731
    elif op == "elu":
        fn = lambda x: torch.nn.functional.elu(x)  # noqa: E731
    elif op == "elu_alpha2":
        fn = lambda x: torch.ops.aten.elu(x, 2.0, 1.0, 1.0)  # noqa: E731
    else:
        fn = torch.erf
    ref = fn(t)
    with flag_gems.use_gems():
        res = fn(t)
    _check(res, ref, dt, f"{op} {dt} {shape}")


@pytest.mark.parametrize("dt", ["float32", "float16"])
def test_activation_inplace_matches(dt):
    import torch

    flag_gems = _spacemit()
    t = _arr((1 << 20,) + (7,), dt, 42)
    ref_silu = torch.nn.functional.silu(t)
    ref_gelu = torch.nn.functional.gelu(t, approximate="tanh")
    ref_elu = torch.nn.functional.elu(t)
    ref_erf = torch.erf(t)
    with flag_gems.use_gems():
        a = t.clone()
        torch.nn.functional.silu(a, inplace=True)
        b = t.clone()
        torch.ops.aten.gelu_(b, approximate="tanh")
        c = t.clone()
        torch.nn.functional.elu(c, inplace=True)
        d = t.clone()
        torch.erf(d, out=d)
    _check(a, ref_silu, dt, "silu_")
    _check(b, ref_gelu, dt, "gelu_(tanh)")
    _check(c, ref_elu, dt, "elu_")
    _check(d, ref_erf, dt, "erf_")


@pytest.mark.parametrize("dt", ["float32", "float16"])
def test_activation_specials(dt):
    import torch

    flag_gems = _spacemit()
    vals = [
        float("-inf"), -1e4, -30.0, -3.0, -1e-8, -0.0, 0.0, 1e-8, 3.0,
        30.0, 1e4, float("inf"), float("nan"),
    ]
    v = torch.tensor(vals, dtype=getattr(torch, dt))
    # >= 65536 elements so the direct kernels (not the small-n fallback) run
    t = v.repeat(65536 // len(vals) + 1)[:65536].contiguous()
    ops = {
        "gelu": lambda x: torch.nn.functional.gelu(x),
        "gelu_tanh": lambda x: torch.nn.functional.gelu(x, approximate="tanh"),
        "silu": lambda x: torch.nn.functional.silu(x),
        "elu": lambda x: torch.nn.functional.elu(x),
        "erf": torch.erf,
    }
    spec = [0, 5, 6, 11, 12]  # -inf, -0.0, +0.0, +inf, nan
    for name, fn in ops.items():
        ref = fn(t)
        with flag_gems.use_gems():
            res = fn(t)
        assert torch.equal(torch.isnan(res), torch.isnan(ref)), (name, dt)
        iv = torch.int32 if dt == "float32" else torch.int16
        assert torch.equal(
            res[spec].view(iv), ref[spec].view(iv)
        ), (name, dt, "specials", res[spec], ref[spec])
        _check(res, ref, dt, f"specials {name} {dt}")


@pytest.mark.parametrize("dt", ["float32", "float16"])
def test_activation_zero_exact(dt):
    """erf(0)=0, tanh(0)=0, silu(0)=0, gelu(0)=0 and -0 keeps its sign."""
    import torch

    flag_gems = _spacemit()
    t = torch.zeros(65536, dtype=getattr(torch, dt))
    t[1] = -0.0
    with flag_gems.use_gems():
        e = torch.erf(t)
        s = torch.nn.functional.silu(t)
        g = torch.nn.functional.gelu(t)
        el = torch.nn.functional.elu(t)
    for name, r in (("erf", e), ("silu", s), ("gelu", g), ("elu", el)):
        assert r[0].item() == 0.0 and r[1].item() == 0.0, (name, dt)
        assert torch.signbit(r[1]).item(), (name, dt, "sign of zero")


@pytest.mark.parametrize("dt", ["float32", "float16"])
def test_where_broadcast_bitwise(dt):
    import torch

    flag_gems = _spacemit()
    rng = np.random.default_rng(43)
    np_dt = np.float32 if dt == "float32" else np.float16
    m, n = 512, 4096
    a = torch.from_numpy((rng.standard_normal((m, n)) * 2).astype(np_dt))
    b = torch.from_numpy((rng.standard_normal((m, n)) * 2).astype(np_dt))
    c = torch.from_numpy(rng.random((m, n)) < 0.5)
    row = torch.from_numpy(rng.random((m, 1)) < 0.5)
    col = torch.from_numpy(rng.random((1, n)) < 0.5)
    one = torch.from_numpy(rng.random((1,)) < 0.5)
    vec = torch.from_numpy(rng.random((n,)) < 0.5)
    cases = [
        ("c(1,N)", col.expand(m, n), a, b),
        ("c(N,1)", row.expand(m, n), a, b),
        ("c(N,)", vec.expand(m, n), a, b),
        ("c(1,1)", one.expand(m, n), a, b),
        ("a(1,N)", c, a[:1].expand(m, n), b),
    ]
    for tag, cond, x, y in cases:
        ref = torch.where(cond, x, y)
        with flag_gems.use_gems():
            res = torch.where(cond, x, y)
            out = torch.empty_like(a)
            torch.where(cond, x, y, out=out)
        assert torch.equal(res, ref), (dt, tag)
        assert torch.equal(out, ref), (dt, tag, "out=")
    for tag, x, y in (("scalar other", a, 0.5), ("scalar self", 0.5, b)):
        ref = torch.where(c, x, y)
        with flag_gems.use_gems():
            res = torch.where(c, x, y)
        assert torch.equal(res, ref), (dt, tag)
