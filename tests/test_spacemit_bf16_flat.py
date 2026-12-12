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

"""bf16 on the same-shape elementwise fast paths (wave220).

bf16 was the one float dtype of the training set still on the generic
pointwise path for a same-shape product: 4.2M elements took 7.3 ms against
1.5 for f16, and a same-shape add took 20.8 ms against 5.2 at 16.8M.  The
flat kernels are bitwise equal to aten on bf16 (one f32 product, one round to
bf16), so bf16 joins ``_FAST_DTYPES`` in the backend mul and the add/sub
gate ``_ok2_arith``.  Wave224 opened that gate at every alpha: the fused alpha
kernel reproduces the generic path bit for bit, and at alpha 2.0/0.5 it also
equals aten exactly (probe w224/1); only fractional alphas differ from aten,
by 1 bf16 ulp on ~37% of the elements, because aten rounds alpha to bf16
first.

The tests pin:
* bits against aten for every shape that routes (exact BLOCK multiple, a
  masked tail, a 1-D odd size, specials including NaN/inf/-0/subnormals);
* the in-place, ``out=`` (same dtype and f32 destination), ``multiply`` and
  ``subtract`` aliases;
* alpha on the flat path (wave224): the fused f32 alpha form is the generic
  path's arithmetic, so it is checked bit for bit against elemwise_nested and
  only at exactly representable alphas (2.0, 0.5) against aten -- aten rounds
  f16/bf16 alpha to the element dtype first and sits 1 ulp away at 1.7;
* the fallbacks: below the size floor, non-contiguous operands, and the kill
  switches;
* the gates themselves (``_fast_ok`` accepts bf16, ``_ok2_arith`` accepts
  bf16 at every alpha).
"""

import numpy as np
import pytest


def _spacemit():
    flag_gems = pytest.importorskip("flag_gems")
    if getattr(flag_gems, "vendor_name", None) != "spacemit":
        pytest.skip("SpacemiT backend not active")
    return flag_gems


def _mul_mod():
    _spacemit()
    return pytest.importorskip("flag_gems.runtime.backend._spacemit.ops.mul")


def _bin_mod():
    _spacemit()
    return pytest.importorskip(
        "flag_gems.runtime.backend._spacemit.ops.binary_fast"
    )


def _np_tensor(shape, dt, seed):
    import torch

    rng = np.random.default_rng(seed)
    arr = rng.standard_normal(shape).astype(np.float32)
    return torch.from_numpy(arr).to(dt)


def _words(t):
    import torch

    if t.dtype == torch.float32:
        return t.view(torch.int32)
    return t.view(torch.int16)


def _assert_same(ref, got):
    import torch

    assert got.shape == ref.shape
    assert got.dtype == ref.dtype
    assert torch.equal(_words(ref), _words(got))


MUL_SHAPES = [
    (2, 32, 1024, 64),   # 4.19M, exact BLOCK multiple
    (1000, 1000),        # 1M, masked tail
    (64, 12544),         # 802816, exact
    (123457,),           # 1-D odd
    (7, 9, 1024, 64),
]


@pytest.mark.parametrize("shape", MUL_SHAPES)
def test_mul_bf16_matches_aten(shape):
    import torch

    flag_gems = _spacemit()
    a = _np_tensor(shape, torch.bfloat16, 11)
    b = _np_tensor(shape, torch.bfloat16, 12)
    ref = torch.mul(a, b)
    with flag_gems.use_gems():
        got = torch.mul(a, b)
    _assert_same(ref, got)
    with flag_gems.use_gems():
        got2 = torch.multiply(a, b)
    _assert_same(ref, got2)


def test_mul_bf16_specials():
    import torch

    flag_gems = _spacemit()
    a = torch.ones(2, 8192, dtype=torch.bfloat16)
    b = torch.ones(2, 8192, dtype=torch.bfloat16)
    a[0, 0] = float("nan")
    a[0, 1] = float("inf")
    a[0, 2] = float("-inf")
    a[0, 3] = -0.0
    a[0, 4] = 1e-40          # subnormal
    a[0, 5] = 3.3895313892515355e38
    b[0, 0] = float("nan")
    b[0, 1] = 0.0            # inf * 0 = nan
    b[0, 2] = -0.0
    b[0, 3] = -1.0
    b[0, 4] = 1e-40
    b[0, 5] = 2.0
    ref = torch.mul(a, b)
    with flag_gems.use_gems():
        got = torch.mul(a, b)
    _assert_same(ref, got)


def test_mul_bf16_inplace():
    import torch

    flag_gems = _spacemit()
    a = _np_tensor((4096, 1024), torch.bfloat16, 13)
    b = _np_tensor((4096, 1024), torch.bfloat16, 14)
    ref = torch.mul(a, b)
    x = a.clone()
    with flag_gems.use_gems():
        x.mul_(b)
    _assert_same(ref, x)
    x2 = a.clone()
    with flag_gems.use_gems():
        x2.multiply_(b)
    _assert_same(ref, x2)


def test_mul_bf16_out_same_dtype():
    import torch

    flag_gems = _spacemit()
    a = _np_tensor((1024, 4096), torch.bfloat16, 15)
    b = _np_tensor((1024, 4096), torch.bfloat16, 16)
    ref = torch.mul(a, b)
    out = torch.zeros_like(a)
    with flag_gems.use_gems():
        got = torch.mul(a, b, out=out)
    assert got is out
    _assert_same(ref, out)


def test_mul_bf16_out_f32():
    """aten rounds the bf16 product once, then stores f32; the flat kernel's
    store cast must reproduce that word for word."""
    import torch

    flag_gems = _spacemit()
    a = _np_tensor((2, 32, 1024, 64), torch.bfloat16, 17)
    b = _np_tensor((2, 32, 1024, 64), torch.bfloat16, 18)
    ref = torch.mul(a, b, out=torch.empty(a.shape, dtype=torch.float32))
    out = torch.zeros_like(ref)
    with flag_gems.use_gems():
        torch.mul(a, b, out=out)
    _assert_same(ref, out)


def test_mul_bf16_small_and_strided_fallback():
    import torch

    flag_gems = _spacemit()
    # below the 65536 floor
    a = _np_tensor((100, 100), torch.bfloat16, 19)
    b = _np_tensor((100, 100), torch.bfloat16, 20)
    ref = torch.mul(a, b)
    with flag_gems.use_gems():
        got = torch.mul(a, b)
    _assert_same(ref, got)
    # non-contiguous operands
    a2 = _np_tensor((1024, 4096), torch.bfloat16, 21)[:, ::2]
    b2 = _np_tensor((1024, 2048), torch.bfloat16, 22)
    ref2 = torch.mul(a2, b2)
    with flag_gems.use_gems():
        got2 = torch.mul(a2, b2)
    _assert_same(ref2, got2)


def test_mul_bf16_kill_switch():
    import torch

    flag_gems = _spacemit()
    a = _np_tensor((2, 32, 1024, 64), torch.bfloat16, 23)
    b = _np_tensor((2, 32, 1024, 64), torch.bfloat16, 24)
    ref = torch.mul(a, b)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("FLAGGEMS_SPACEMIT_MUL_FAST", "0")
        with flag_gems.use_gems():
            got = torch.mul(a, b)
    _assert_same(ref, got)


ADD_SHAPES = [
    (2, 32, 1024, 64),
    (1000, 1000),
    (64, 12544),
    (123457,),
]


@pytest.mark.parametrize("shape", ADD_SHAPES)
def test_add_sub_bf16_matches_aten(shape):
    import torch

    flag_gems = _spacemit()
    a = _np_tensor(shape, torch.bfloat16, 31)
    b = _np_tensor(shape, torch.bfloat16, 32)
    ref_add = torch.add(a, b)
    ref_sub = torch.sub(a, b)
    with flag_gems.use_gems():
        got_add = torch.add(a, b)
        got_sub = torch.sub(a, b)
        got_sub2 = torch.subtract(a, b)
    _assert_same(ref_add, got_add)
    _assert_same(ref_sub, got_sub)
    _assert_same(ref_sub, got_sub2)


def test_add_sub_bf16_specials():
    import torch

    flag_gems = _spacemit()
    a = torch.ones(2, 8192, dtype=torch.bfloat16)
    b = torch.ones(2, 8192, dtype=torch.bfloat16)
    for i, v in enumerate(
        [float("nan"), float("inf"), float("-inf"), -0.0, 1e-40,
         3.3895313892515355e38]
    ):
        a[0, i] = v
        b[0, i] = v
    ref_add = torch.add(a, b)
    ref_sub = torch.sub(a, b)
    with flag_gems.use_gems():
        got_add = torch.add(a, b)
        got_sub = torch.sub(a, b)
    _assert_same(ref_add, got_add)
    _assert_same(ref_sub, got_sub)


def test_add_sub_bf16_inplace_and_out():
    import torch

    flag_gems = _spacemit()
    a = _np_tensor((1024, 4096), torch.bfloat16, 33)
    b = _np_tensor((1024, 4096), torch.bfloat16, 34)
    ref_add = torch.add(a, b)
    ref_sub = torch.sub(a, b)
    x = a.clone()
    with flag_gems.use_gems():
        x.add_(b)
    _assert_same(ref_add, x)
    x2 = a.clone()
    with flag_gems.use_gems():
        x2.sub_(b)
    _assert_same(ref_sub, x2)
    o = torch.zeros_like(a)
    with flag_gems.use_gems():
        torch.add(a, b, out=o)
    _assert_same(ref_add, o)
    o2 = torch.zeros_like(a)
    with flag_gems.use_gems():
        torch.sub(a, b, out=o2)
    _assert_same(ref_sub, o2)


def test_add_bf16_alpha_rides_flat_kernel():
    """alpha == 1 and alpha != 1 both take the flat kernel (wave224); at an
    exactly representable alpha the result also equals aten, at 1.7 it equals
    the generic path and sits 1 ulp from aten."""
    import torch

    from flag_gems.runtime.backend._spacemit.ops import elemwise_nested as en

    flag_gems = _spacemit()
    mod = _bin_mod()
    a = _np_tensor((1024, 4096), torch.bfloat16, 35)
    b = _np_tensor((1024, 4096), torch.bfloat16, 36)
    assert mod._ok2_arith(a, b, 1)
    assert mod._ok2_arith(a, b, 2.0)
    ref = torch.add(a, b, alpha=2.0)
    with flag_gems.use_gems():
        got = torch.add(a, b, alpha=2.0)
    _assert_same(ref, got)
    # fractional alpha: generic is the oracle, aten is not
    ref17 = en.add(a, b, alpha=1.7)
    with flag_gems.use_gems():
        got17 = torch.add(a, b, alpha=1.7)
        sub17 = torch.sub(a, b, alpha=1.7)
    _assert_same(ref17, got17)
    _assert_same(en.sub(a, b, alpha=1.7), sub17)
    # alpha == 1 bitwise through both the old arm and the new one
    ref1 = torch.add(a, b)
    with flag_gems.use_gems():
        got1 = torch.add(a, b)
    _assert_same(ref1, got1)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("FLAGGEMS_SPACEMIT_BINARY_FAST", "0")
        with flag_gems.use_gems():
            got0 = torch.add(a, b)
    _assert_same(ref1, got0)


def test_gates_accept_bf16():
    import torch

    mod_mul = _mul_mod()
    mod_bin = _bin_mod()
    a = torch.empty(1024, 1024, dtype=torch.bfloat16)
    assert mod_mul._fast_ok(a, a)
    # the add/sub gate keeps its f32/f16 default and adds bf16 at every alpha
    assert not mod_bin._ok2(a, a)
    assert mod_bin._ok2_arith(a, a, 1)
    assert mod_bin._ok2_arith(a, a, 2.0)
    # same-shape gates still reject mixed dtypes and tiny sizes
    assert not mod_mul._fast_ok(a, torch.empty(1024, 1024, dtype=torch.float16))
    small = torch.empty(128, 128, dtype=torch.bfloat16)
    assert not mod_mul._fast_ok(small, small)


# --- wave224: alpha != 1 on the same-shape flat add/sub ----------------------
#
# The flat alpha kernels (_add_alpha_kernel / _sub_alpha_kernel) were only
# wired to in-place and out= before: the no-out entry refused alpha != 1 and
# paid the generic pointwise path (4.2M: 4.9 ms f32, 3.0 f16/bf16 against
# 2.6 / 2.0).  They compile the same ``x +/- y * alpha`` in f32, so the fast
# route is bit-identical to elemwise_nested (probe w224/1-2: 0 words over 6
# shapes x 3 dtypes x 4 alphas, specials and odd n) and differs from aten only
# at fractional alpha, where aten rounds alpha to the element dtype first.
# The 1-D odd shape runs the masked kernel and gains little (1.0-1.2x); it
# stays on the route because nothing regresses and f32 still gains.

FLAT_ALPHA_SHAPES = [
    (2, 32, 1024, 64),   # 4.19M, BLOCK multiple
    (2048, 2048),        # 4.19M
    (1024, 3000),        # 3.07M, masked column width
    (4096, 64),          # 262K, just over the floor
    (3001,),             # 1-D odd, masked tail
]
FLAT_ALPHAS = [2.0, 0.5, -1.5, 0.0, 1.7, 1e30]


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("shape", FLAT_ALPHA_SHAPES)
def test_flat_alpha_bits(shape, dtype):
    """x +/- y*alpha through the flat kernels, bits against the generic path."""
    import torch

    from flag_gems.runtime.backend._spacemit.ops import elemwise_nested as en

    flag_gems = _spacemit()
    dt = getattr(torch, dtype)
    a = _np_tensor(shape, dt, 71)
    b = _np_tensor(shape, dt, 72)
    for al in FLAT_ALPHAS:
        ref_add = en.add(a, b, alpha=al)
        ref_sub = en.sub(a, b, alpha=al)
        with flag_gems.use_gems():
            got_add = torch.add(a, b, alpha=al)
            got_sub = torch.sub(a, b, alpha=al)
            got_subtract = torch.subtract(a, b, alpha=al)
        _assert_same(ref_add, got_add)
        _assert_same(ref_sub, got_sub)
        _assert_same(ref_sub, got_subtract)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_flat_alpha_inplace_and_out(dtype):
    """bf16 in-place/out= alpha used to fall back to generic (out= paid generic
    plus a copy); all three dtypes now write through the alpha kernel."""
    import torch

    from flag_gems.runtime.backend._spacemit.ops import elemwise_nested as en

    flag_gems = _spacemit()
    dt = getattr(torch, dtype)
    a = _np_tensor((1024, 4096), dt, 73)
    b = _np_tensor((1024, 4096), dt, 74)
    for al in (2.0, -0.5, 1.7):
        x = a.clone()
        with flag_gems.use_gems():
            x.add_(b, alpha=al)
        _assert_same(en.add(a, b, alpha=al), x)
        y = a.clone()
        with flag_gems.use_gems():
            y.sub_(b, alpha=al)
        _assert_same(en.sub(a, b, alpha=al), y)
        o = torch.full_like(a, 3.25)
        with flag_gems.use_gems():
            r = torch.add(a, b, alpha=al, out=o)
        assert r is o
        _assert_same(en.add(a, b, alpha=al), o)
        o2 = torch.full_like(a, -7.5)
        with flag_gems.use_gems():
            torch.subtract(a, b, alpha=al, out=o2)
        _assert_same(en.sub(a, b, alpha=al), o2)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_flat_alpha_specials(dtype):
    import torch

    from flag_gems.runtime.backend._spacemit.ops import elemwise_nested as en

    flag_gems = _spacemit()
    dt = getattr(torch, dtype)
    a = torch.ones(8, 8192, dtype=dt)
    b = torch.ones(8, 8192, dtype=dt)
    vals = [float("nan"), float("inf"), float("-inf"), -0.0, 1e-40,
            float(torch.finfo(dt).max), float(torch.finfo(dt).tiny)]
    for i, v in enumerate(vals):
        a[0, i] = v
        b[0, i] = vals[(i + 3) % len(vals)]
    for al in (1.7, 1e30, 0.0):
        with flag_gems.use_gems():
            got_add = torch.add(a, b, alpha=al)
            got_sub = torch.sub(a, b, alpha=al)
        _assert_same(en.add(a, b, alpha=al), got_add)
        _assert_same(en.sub(a, b, alpha=al), got_sub)


def test_flat_alpha_gate_and_fallbacks():
    """The gate opens bf16 at every alpha only for same-shape, contiguous,
    in-dtype, large-enough pairs; everything else keeps the generic answer."""
    import torch

    from flag_gems.runtime.backend._spacemit.ops import elemwise_nested as en

    flag_gems = _spacemit()
    mod = _bin_mod()
    a = torch.empty(1024, 1024, dtype=torch.bfloat16)
    assert mod._ok2_arith(a, a, 2.0)
    assert not mod._ok2(a, a)  # the f32/f16 default gate is unchanged
    assert not mod._ok2_arith(torch.empty(128, 128, dtype=torch.bfloat16),
                              torch.empty(128, 128, dtype=torch.bfloat16), 2.0)
    assert not mod._ok2_arith(a, torch.empty(1024, 1024, dtype=torch.float16), 2.0)
    nc = torch.empty(1024, 2048, dtype=torch.bfloat16)[:, ::2]
    dense = torch.empty(1024, 1024, dtype=torch.bfloat16)
    assert not mod._ok2_arith(nc, dense, 2.0)
    with flag_gems.use_gems():
        got = torch.add(nc, dense, alpha=1.7)
    _assert_same(en.add(nc, dense, alpha=1.7), got)
    # kill switch
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("FLAGGEMS_SPACEMIT_BINARY_FAST", "0")
        with flag_gems.use_gems():
            off = torch.add(a, a, alpha=1.7)
    _assert_same(en.add(a, a, alpha=1.7), off)
