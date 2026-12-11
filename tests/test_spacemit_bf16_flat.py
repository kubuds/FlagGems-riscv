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
gate ``_ok2_arith`` -- for add/sub only at ``alpha == 1``: the fused alpha
kernel differs from aten by 1 bf16 ulp at alpha 1.7/3.0 (probe w220/4).

The tests pin:
* bits against aten for every shape that routes (exact BLOCK multiple, a
  masked tail, a 1-D odd size, specials including NaN/inf/-0/subnormals);
* the in-place, ``out=`` (same dtype and f32 destination), ``multiply`` and
  ``subtract`` aliases;
* the fallbacks: below the size floor, non-contiguous operands, bf16 with
  ``alpha != 1``, and the kill switches;
* the gates themselves (``_fast_ok`` accepts bf16, ``_ok2_arith`` accepts
  bf16 only at alpha == 1).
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


def test_add_bf16_alpha_one_uses_fast_alpha_falls_back():
    """alpha == 1 takes the flat kernel; alpha != 1 keeps the old path because
    the fused fma differs from aten by 1 bf16 ulp (probe w220/4)."""
    import torch

    flag_gems = _spacemit()
    mod = _bin_mod()
    a = _np_tensor((1024, 4096), torch.bfloat16, 35)
    b = _np_tensor((1024, 4096), torch.bfloat16, 36)
    assert mod._ok2_arith(a, b, 1)
    assert not mod._ok2_arith(a, b, 2.0)
    ref = torch.add(a, b, alpha=2.0)
    with flag_gems.use_gems():
        got = torch.add(a, b, alpha=2.0)
    _assert_same(ref, got)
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
    # the add/sub gate keeps its f32/f16 default and adds bf16 at alpha == 1
    assert not mod_bin._ok2(a, a)
    assert mod_bin._ok2_arith(a, a, 1)
    assert not mod_bin._ok2_arith(a, a, 2.0)
    # same-shape gates still reject mixed dtypes and tiny sizes
    assert not mod_mul._fast_ok(a, torch.empty(1024, 1024, dtype=torch.float16))
    small = torch.empty(128, 128, dtype=torch.bfloat16)
    assert not mod_mul._fast_ok(small, small)
