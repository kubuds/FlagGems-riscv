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
"""copy_ into a non-contiguous destination (wave226).

Before this wave every non-dense destination kept the pointwise int64 address
vector: 4.19M f32 took 345 ms into a transposed view and 23 ms into a stride-2
slice, against 1.8 ms for the contiguous direct kernel.  The backend now has a
row kernel (dense rows, per-row scalar base) and a tiled transpose kernel (dst
unit-stride dim second-to-last, leading dims dense).  These tests pin the value
contract against torch's own copy_, including dtype casts, and pin the gate so
the cases that must stay generic (two differently strided sides, alias, expanded dst,
non-float dtypes) keep falling through.  wave228 added the source side; these tests keep the destination contract.
"""

import importlib

import pytest
import torch

import flag_gems

sm_copy = importlib.import_module(
    "flag_gems.runtime.backend._spacemit.ops.copy"
)

pytestmark = pytest.mark.skipif(
    getattr(flag_gems, "vendor_name", "spacemit") != "spacemit",
    reason="the strided copy kernels live in the spacemit backend copy_",
)

F16, BF16, F32, F64 = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)


def _bits(t):
    w = {2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()]
    return t.contiguous().view(w)


def _src(shape, dtype):
    t = torch.randn(shape, dtype=torch.float32).to(dtype)
    flat = t.view(-1)
    if flat.numel() >= 8:
        flat[1] = float("nan")
        flat[3] = float("inf")
        flat[5] = float("-inf")
        flat[7] = -0.0
        if flat.numel() >= 9:
            flat[8] = 0.0
    return t


def _ref(dst_shape, dst_stride, dtype, src):
    ref = torch.empty_strided(dst_shape, dst_stride, dtype=dtype)
    ref.copy_(src)
    return ref


CASES = [
    # (name, base shape, view builder, dst dtype, src dtype)
    ("t2d_2d_f32", (256, 192), lambda b: b.t(), F32, F32),
    ("t2d_2d_f16", (256, 192), lambda b: b.t(), F16, F16),
    ("t2d_2d_f64", (96, 64), lambda b: b.t(), F64, F64),
    ("t2d_f16_f32", (256, 192), lambda b: b.t(), F32, F16),
    ("t2d_f32_f16", (256, 192), lambda b: b.t(), F16, F32),
    ("t2d_bf16_f32", (128, 96), lambda b: b.t(), F32, BF16),
    ("t2d_odd", (127, 65), lambda b: b.t(), F32, F32),
    ("t2d_slab_4d", (2, 8, 32, 64), lambda b: b.permute(0, 1, 3, 2), F16, F16),
    ("t2d_slab_4d_f32", (2, 8, 32, 64), lambda b: b.permute(0, 1, 3, 2), F32, F16),
    ("t2d_slab_3d", (3, 64, 48), lambda b: b.permute(0, 2, 1), F32, F32),
    ("rows_rowstep2", (512, 256), lambda b: b[::2], F32, F32),
    ("rows_rowstep3_f16", (768, 192), lambda b: b[::3], F16, F16),
    ("rows_colstep2", (512, 256), lambda b: b[:, ::2], F32, F32),
    ("rows_colstep3_f16", (512, 255), lambda b: b[:, ::3], F16, F16),
    ("rows_odd_slice", (384, 320), lambda b: b[:379, 3:313], F32, F32),
    ("rows_narrow64", (2048, 64), lambda b: b[::2], F16, F16),
    ("rows_3d", (8, 96, 64), lambda b: b[:, ::2], F16, F16),
    ("rows_cast_f16_f32", (512, 256), lambda b: b[::2], F32, F16),
    ("rows_cast_f32_f16", (512, 256), lambda b: b[:, ::2], F16, F32),
]


@pytest.mark.parametrize("name,base_shape,mk,ddt,sdt", CASES)
def test_strided_copy_bits(name, base_shape, mk, ddt, sdt):
    base = torch.empty(base_shape, dtype=ddt)
    dst = mk(base)
    src = _src(dst.shape, sdt)
    ref = _ref(dst.shape, dst.stride(), ddt, src)
    with flag_gems.use_gems():
        dst.zero_()
        out = dst.copy_(src)
        assert out is dst
    assert torch.equal(_bits(dst), _bits(ref)), name


@pytest.mark.parametrize("name,base_shape,mk,ddt,sdt", CASES)
def test_strided_gate_takes_fast_path(name, base_shape, mk, ddt, sdt):
    base = torch.empty(base_shape, dtype=ddt)
    dst = mk(base)
    src = torch.randn(dst.shape, dtype=sdt)
    assert sm_copy._strided_copy_ok(dst, src), name
    assert sm_copy._t2d_plan(dst, src) is not None or sm_copy._rows_plan(
        dst, src
    ) is not None, name


def test_strided_gate_rejections():
    src = torch.randn(64, 128, dtype=torch.float32)
    # contiguous destination: the direct kernel owns it
    assert not sm_copy._strided_copy_ok(torch.empty(64, 128), src)
    # non-contiguous source
    src_nc = torch.randn(64, 512)[:, ::2]
    dst_nc = torch.empty(128, 256)[::2]
    assert not sm_copy._strided_copy_ok(dst_nc, src_nc)
    # alias
    ali = torch.empty(4096)
    assert not sm_copy._strided_copy_ok(ali[::2], ali[1::2])
    # dtype outside the float set
    bi = torch.empty(64, 128, dtype=torch.int32)
    assert not sm_copy._strided_copy_ok(bi.t(), src.to(torch.int32))
    bb = torch.empty(64, 128, dtype=torch.bool)
    assert not sm_copy._strided_copy_ok(bb.t(), src > 0)
    # too small to be worth a second kernel
    small = torch.empty(8, 8)
    assert not sm_copy._strided_copy_ok(small.t(), torch.randn(8, 8))


def test_strided_noncontig_src_falls_back():
    """Both sides strided: the generic path keeps the contract."""
    base_d = torch.empty(256, 512, dtype=torch.float32)
    dst = base_d[:, ::2]
    base_s = torch.empty(256, 512, dtype=torch.float32)
    src = base_s[:, 1::2]
    ref = _ref(dst.shape, dst.stride(), dst.dtype, src)
    with flag_gems.use_gems():
        dst.copy_(src)
    assert torch.equal(_bits(dst), _bits(ref))


def test_strided_alias_falls_through():
    base = torch.randn(512, 512, dtype=torch.float32)
    ref = base.clone()
    ref[::2].copy_(ref[1::2])
    with flag_gems.use_gems():
        base[::2].copy_(base[1::2])
    assert torch.equal(_bits(base), _bits(ref))


def test_strided_specials_roundtrip():
    """NaN/inf/subnormal/max finite must survive both cast directions."""
    for sdt, ddt in ((F32, F16), (F16, F32), (F32, BF16), (F64, F32)):
        vals = [
            0.0, -0.0, 1.0, -1.0, 65504.0, 6.103515625e-05,
            5.960464477539063e-08, float("inf"), float("-inf"), float("nan"),
            3.4028234663852886e38, -1.1754943508222875e-38,
        ]
        t = torch.tensor(vals, dtype=sdt)
        src = t.repeat(192)[:2048].reshape(32, 64)
        dst = torch.empty(64, 32, dtype=ddt).t()
        ref = _ref(dst.shape, dst.stride(), ddt, src)
        with flag_gems.use_gems():
            dst.copy_(src)
        assert torch.equal(_bits(dst), _bits(ref)), (sdt, ddt)


def test_mul_out_strided_cast():
    """The mul out= path that motivated the kernels: temp + copy_ into a
    transposed, differently typed view."""
    a = torch.randn(256, 192, dtype=torch.float16)
    b = torch.randn(256, 192, dtype=torch.float16)
    ref = (a * b).float()
    with flag_gems.use_gems():
        base = torch.empty(192, 256, dtype=torch.float32)
        dst = base.t()
        torch.mul(a, b, out=dst)
    assert torch.equal(_bits(dst), _bits(ref))


def test_copy_scalar_into_strided():
    """A python number keeps the generic fill path; the gate must not touch it."""
    with flag_gems.use_gems():
        dst = torch.empty(512, 512, dtype=torch.float32).t()
        dst.copy_(0.25)
    ref = torch.empty(512, 512, dtype=torch.float32).t()
    ref.copy_(0.25)
    assert torch.equal(_bits(dst), _bits(ref))


def test_copy_into_empty_strided():
    """A destination built by empty_strided (what the functional copy uses)."""
    src = torch.randn(192, 256, dtype=torch.float32)
    with flag_gems.use_gems():
        dst = torch.empty_strided((192, 256), (1, 192), dtype=torch.float32)
        dst.copy_(src)
    ref = torch.empty_strided((192, 256), (1, 192), dtype=torch.float32)
    ref.copy_(src)
    assert torch.equal(_bits(dst), _bits(ref))
