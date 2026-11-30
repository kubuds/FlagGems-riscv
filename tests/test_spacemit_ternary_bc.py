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
"""Broadcast addcmul / addcdiv / lerp on the spacemit backend (wave165).

The nd fold turns every broadcast operand into one dense (or one constant)
stream, so a (N,1) or (1,N) operand no longer falls into the scalarised
pointwise path.  The reference is always computed outside ``use_gems``.

addcdiv is word-for-word identical to aten on every layout tested.  Two forms
stay within one ulp because aten itself switches formulas with tensor size and
fuses some of them into an fma: f32 addcmul whose two non-output operands are
both constant over the folded columns, and lerp at small sizes (probe
w165/2-4, /15-20).  This backend lowers tl.math.fma to fmul+fadd (probe
w165/6, /19), so those last bits are not reproducible; the kernel emits the
plain rounded form, which is also what aten uses for the other layouts.  f16
inputs are computed in f32 and rounded once, exactly like aten's opmath
kernels, which also fixes the old f16 lerp error of up to 7.8e-03.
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


def _assert_1ulp(got, ref, lim):
    assert got.shape == ref.shape
    assert got.dtype == ref.dtype
    g = got.float()
    r = ref.float()
    assert bool((torch.isnan(g) == torch.isnan(r)).all())
    fin = torch.isfinite(g) & torch.isfinite(r)
    md = (g[fin] - r[fin]).abs().max().item() if fin.any() else 0.0
    assert md <= lim, f"max abs diff {md} > {lim}"


F32_LIM = 2e-6
F16_LIM = 4e-3


SHAPES = [
    # out shape, operand a, operand b, both operands inner-broadcast?
    ((512, 1024), (512, 1), (512, 1), True),
    ((512, 1024), (1, 1024), (1, 1024), False),
    ((512, 1024), (512, 1), (1, 1024), False),
    ((512, 1024), (512, 1024), (512, 1), False),
    ((64, 64, 128), (64, 1, 1), (64, 1, 1), True),
    ((64, 64, 128), (1, 64, 1), (64, 64, 1), True),
    ((8, 8, 16, 64), (1, 8, 1, 64), (8, 8, 16, 1), False),
]

DTYPES = [torch.float32, torch.float16]


def _data(shape, dtype, special=False):
    seed = 11
    for s in shape:
        seed = seed * 131 + int(s)
    torch.manual_seed(seed)
    x = torch.randn(*shape, dtype=dtype)
    if special:
        f = x.view(-1)
        f[::53] = float("nan")
        f[1::53] = float("inf")
        f[2::53] = float("-inf")
        f[3::53] = -0.0
        f[4::53] = 0.0
    return x


@pytest.mark.parametrize("shape,a_s,b_s,inner", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_addcmul_broadcast(shape, a_s, b_s, inner, dtype):
    x = _data(shape, dtype)
    a = _data(a_s, dtype)
    b = _data(b_s, dtype)
    ref = torch.addcmul(x, a, b, value=1.5)
    with flag_gems.use_gems():
        got = torch.addcmul(x, a, b, value=1.5)
    if dtype == torch.float32 and inner:
        _assert_1ulp(got, ref, F32_LIM)
    else:
        _assert_same(got, ref)


@pytest.mark.parametrize("shape,a_s,b_s,inner", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_addcdiv_broadcast(shape, a_s, b_s, inner, dtype):
    x = _data(shape, dtype)
    a = _data(a_s, dtype)
    b = _data(b_s, dtype).abs() + 0.5
    ref = torch.addcdiv(x, a, b, value=1.5)
    with flag_gems.use_gems():
        got = torch.addcdiv(x, a, b, value=1.5)
    _assert_same(got, ref)


@pytest.mark.parametrize("shape,a_s,b_s,inner", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_lerp_broadcast(shape, a_s, b_s, inner, dtype):
    x = _data(shape, dtype)
    e = _data(shape, dtype)
    w = (_data(b_s, dtype) * 0.5).clamp(-1, 1)
    ref = torch.lerp(x, e, w)
    with flag_gems.use_gems():
        got = torch.lerp(x, e, w)
    _assert_1ulp(got, ref, F32_LIM if dtype == torch.float32 else F16_LIM)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("wv", [0.3, 0.5, 0.4999999, -0.5, -0.4999999, 0.7, -1.2, 0.0])
def test_lerp_scalar_branches(dtype, wv):
    x = _data((512, 512), dtype)
    e = _data((512, 512), dtype)
    ref = torch.lerp(x, e, wv)
    with flag_gems.use_gems():
        got = torch.lerp(x, e, wv)
    _assert_1ulp(got, ref, F32_LIM if dtype == torch.float32 else F16_LIM)


@pytest.mark.parametrize("dtype", DTYPES)
def test_out_and_inplace(dtype):
    x = _data((256, 512), dtype)
    a = _data((256, 1), dtype)
    b = _data((256, 1), dtype).abs() + 0.5
    lim = F32_LIM if dtype == torch.float32 else F16_LIM
    for entry in ("addcmul", "addcdiv", "lerp"):
        o1 = torch.empty_like(x)
        o2 = torch.empty_like(x)
        if entry == "lerp":
            ref = torch.lerp(x, a, b, out=o1)
            with flag_gems.use_gems():
                got = torch.lerp(x, a, b, out=o2)
        else:
            ref = getattr(torch, entry)(x, a, b, value=1.5, out=o1)
            with flag_gems.use_gems():
                got = getattr(torch, entry)(x, a, b, value=1.5, out=o2)
        if entry == "addcdiv":
            _assert_same(got, ref)
        else:
            _assert_1ulp(got, ref, lim)

        i1 = x.clone()
        i2 = x.clone()
        if entry == "lerp":
            ref = i1.lerp_(a, b)
            with flag_gems.use_gems():
                got = i2.lerp_(a, b)
        else:
            ref = getattr(i1, entry + "_")(a, b, value=1.5)
            with flag_gems.use_gems():
                got = getattr(i2, entry + "_")(a, b, value=1.5)
        assert got is i2
        if entry == "addcdiv":
            _assert_same(got, ref)
        else:
            _assert_1ulp(got, ref, lim)


@pytest.mark.parametrize("dtype", DTYPES)
def test_special_values(dtype):
    x = _data((256, 256), dtype, special=True)
    a = _data((256, 1), dtype, special=True)
    b = _data((256, 1), dtype, special=True)
    for fn, args in (
        (torch.addcmul, (x, a, b)),
        (torch.addcdiv, (x, a, b)),
        (torch.lerp, (x, a, b)),
    ):
        ref = fn(*args)
        with flag_gems.use_gems():
            got = fn(*args)
        assert bool((torch.isnan(got.float()) == torch.isnan(ref.float())).all())
        fin = torch.isfinite(got.float()) & torch.isfinite(ref.float())
        if fin.any():
            md = (got.float()[fin] - ref.float()[fin]).abs().max().item()
            assert md <= (1e-5 if dtype == torch.float32 else 2e-2), md


@pytest.mark.parametrize("dtype", DTYPES)
def test_noncontiguous_input(dtype):
    x = _data((256, 512), dtype).t()
    c = _data((512, 1), dtype)
    w = (c * 0.5).clamp(-1, 1)
    ref = torch.addcmul(x, c, c, value=1.5)
    with flag_gems.use_gems():
        got = torch.addcmul(x, c, c, value=1.5)
    if dtype == torch.float32:
        _assert_same(got, ref)
    else:
        _assert_1ulp(got, ref, F16_LIM)
    ref = torch.lerp(x, x * 0.5, w)
    with flag_gems.use_gems():
        got = torch.lerp(x, x * 0.5, w)
    _assert_1ulp(got, ref, F32_LIM if dtype == torch.float32 else F16_LIM)


@pytest.mark.parametrize("dtype", DTYPES)
def test_small_shape_generic(dtype):
    x = _data((64, 32), dtype)
    c = _data((64, 1), dtype)
    ref = torch.addcmul(x, c, c, value=1.5)
    with flag_gems.use_gems():
        got = torch.addcmul(x, c, c, value=1.5)
    _assert_1ulp(got, ref, F32_LIM if dtype == torch.float32 else F16_LIM)


@pytest.mark.parametrize("dtype", DTYPES)
def test_1d_zero_dim_operands(dtype):
    x = _data((1 << 18,), dtype)
    s0 = torch.tensor(0.7, dtype=dtype)
    s1 = torch.tensor(-1.3, dtype=dtype)
    ref = torch.addcmul(x, s0, s1, value=1.5)
    with flag_gems.use_gems():
        got = torch.addcmul(x, s0, s1, value=1.5)
    _assert_1ulp(got, ref, F32_LIM if dtype == torch.float32 else F16_LIM)
    ref = torch.lerp(x, x * 0.5, s0)
    with flag_gems.use_gems():
        got = torch.lerp(x, x * 0.5, s0)
    _assert_1ulp(got, ref, F32_LIM if dtype == torch.float32 else F16_LIM)
