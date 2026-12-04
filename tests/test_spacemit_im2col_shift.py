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
"""The CPU-backend im2col goes through the shift kernels (wave175).

``aten::im2col`` is the patch-matrix builder behind ``F.unfold`` and therefore
behind the conv2d weight gradient.  The generated generic kernel does
per-element int64 pointer maths and vectorises nothing at all on this backend
(65 ms for a (16,64,32,32) k3 p1 unfold, 9.6 ms on aten).  The shift path
pads into a scratch buffer with two vectorised kernels and then writes each of
the kH*kW shifted tiles straight from the padded rows: 8.9 ms on the same
shape.

The patch matrix is a pure copy, so the tests pin bit equality against aten,
not a tolerance: im2col output feeds a matmul where a changed bit would move
the weight gradient.
"""

import importlib
import os

import pytest
import torch
import torch.nn.functional as F

import flag_gems

im2col_mod = importlib.import_module("flag_gems.ops.im2col")

pytestmark = pytest.mark.skipif(
    getattr(flag_gems, "vendor_name", "spacemit") != "spacemit",
    reason="the shift path is a CPU-backend behaviour",
)

# (shape, kernel, dilation, padding, stride)
GEOMETRIES = [
    ((2, 3, 8, 8), (3, 3), (1, 1), (1, 1), (1, 1)),
    ((2, 4, 8, 8), (3, 3), (1, 1), (0, 0), (1, 1)),
    ((2, 4, 9, 9), (3, 3), (2, 2), (2, 2), (1, 1)),
    ((2, 4, 8, 8), (3, 3), (1, 1), (1, 1), (2, 2)),
    ((1, 5, 7, 11), (2, 3), (1, 2), (0, 1), (2, 3)),
    ((3, 2, 5, 5), (1, 1), (1, 1), (0, 0), (1, 1)),
    ((2, 3, 6, 6), (3, 2), (2, 1), (1, 0), (1, 1)),
    ((1, 1, 4, 4), (4, 4), (1, 1), (0, 0), (1, 1)),
    ((2, 3, 10, 6), (2, 2), (3, 3), (2, 2), (3, 1)),
    ((1, 2, 5, 5), (5, 5), (1, 1), (2, 2), (1, 1)),
    ((1, 3, 1, 1), (1, 1), (1, 1), (0, 0), (1, 1)),
    ((2, 2, 16, 16), (3, 3), (1, 1), (1, 1), (1, 1)),
    ((2, 2, 15, 17), (3, 3), (2, 1), (1, 2), (1, 2)),
    ((1, 4, 12, 12), (3, 3), (1, 1), (0, 0), (2, 1)),
]
DTYPES = [torch.float32, torch.float16, torch.bfloat16, torch.float64]


def _ref(x, k, d, p, s):
    return F.unfold(x, k, dilation=d, padding=p, stride=s)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape,kernel,dilation,padding,stride", GEOMETRIES)
def test_shift_matches_aten(shape, kernel, dilation, padding, stride, dtype):
    torch.manual_seed(17)
    x = torch.randn(*shape, dtype=dtype)
    ref = _ref(x, kernel, dilation, padding, stride)
    with flag_gems.use_gems():
        got = F.unfold(x, kernel, dilation=dilation, padding=padding, stride=stride)
    assert got.shape == ref.shape
    assert torch.equal(got, ref)


@pytest.mark.parametrize("dtype", DTYPES)
def test_shift_matches_aten_3d_input(dtype):
    torch.manual_seed(3)
    x = torch.randn(3, 8, 8, dtype=dtype)
    ref = _ref(x, (3, 3), (1, 1), (1, 1), (1, 1))
    with flag_gems.use_gems():
        got = F.unfold(x, (3, 3), padding=1)
    assert got.shape == ref.shape
    assert torch.equal(got, ref)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_shift_matches_aten_noncontiguous(dtype):
    torch.manual_seed(5)
    x = torch.randn(2, 6, 9, 7, dtype=dtype).transpose(2, 3)
    assert not x.is_contiguous()
    ref = _ref(x, (3, 2), (1, 1), (1, 1), (1, 2))
    with flag_gems.use_gems():
        got = F.unfold(x, (3, 2), padding=(1, 1), stride=(1, 2))
    assert torch.equal(got, ref)


def test_generic_kernel_fallback_exact(monkeypatch):
    """FLAGGEMS_IM2COL_SHIFT=0 keeps the old kernel and must stay exact."""
    torch.manual_seed(9)
    x = torch.randn(4, 8, 12, 10)
    ref = _ref(x, (3, 2), (2, 1), (1, 0), (1, 2))
    monkeypatch.setenv("FLAGGEMS_IM2COL_SHIFT", "0")
    with flag_gems.use_gems():
        got = F.unfold(x, (3, 2), dilation=(2, 1), padding=(1, 0), stride=(1, 2))
    assert torch.equal(got, ref)


def test_force_shift_on_gpu_flag(monkeypatch):
    """=1 forces the shift path regardless of device type."""
    monkeypatch.setenv("FLAGGEMS_IM2COL_SHIFT", "1")
    assert im2col_mod._shift_im2col_ok(torch.empty(1)) is True
    monkeypatch.setenv("FLAGGEMS_IM2COL_SHIFT", "0")
    assert im2col_mod._shift_im2col_ok(torch.empty(1)) is False


def test_empty_output():
    x = torch.randn(2, 3, 4, 4)
    ref = F.unfold(x, (4, 4))
    with flag_gems.use_gems():
        got = F.unfold(x, (4, 4))
    assert torch.equal(got, ref)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_padding_border_is_zero(dtype):
    """Only the border can read the padding, so a corner patch sees zeros."""
    x = torch.randn(2, 3, 7, 7, dtype=dtype)
    ref = _ref(x, (3, 3), (1, 1), (1, 1), (1, 1))
    with flag_gems.use_gems():
        got = F.unfold(x, (3, 3), padding=1)
    assert torch.equal(got, ref)
    # (c=0, kh=0, kw=0) at (oh=0, ow=0) reads (-1,-1): padding
    assert got[0, 0, 0] == 0
    # (c=0, kh=1, kw=1) at (0,0) is the input corner itself
    assert got[0, 4, 0] == x[0, 0, 0, 0]


def test_conv2d_weight_grad_unchanged(monkeypatch):
    """The weight gradient must be bit-identical with the shift path on/off:
    the patch matrix is the same bits, so the matmul sees the same input."""
    torch.manual_seed(21)
    x = torch.randn(4, 8, 8, 8)
    w = torch.randn(16, 8, 3, 3, requires_grad=True)
    with flag_gems.use_gems():
        out = F.conv2d(x, w, None, 1, 1)
        g = torch.randn_like(out)
        monkeypatch.setenv("FLAGGEMS_IM2COL_SHIFT", "1")
        out.backward(g, retain_graph=True)
        grad_shift = w.grad.clone()
        w.grad = None
        monkeypatch.setenv("FLAGGEMS_IM2COL_SHIFT", "0")
        out.backward(g, retain_graph=True)
        grad_generic = w.grad.clone()
        w.grad = None
    assert torch.equal(grad_shift, grad_generic)
    # and both agree with a f64 reference
    x64 = x.double()
    w64 = torch.randn_like(x64.new_empty(16, 8, 3, 3))
    w64.copy_(w.detach())
    w64.requires_grad_(True)
    out64 = F.conv2d(x64, w64, None, 1, 1)
    out64.backward(g.double())
    assert torch.allclose(grad_shift, w64.grad.float(), atol=2e-5, rtol=2e-5)


def test_f16_weight_grad_precision():
    """wave123's f32 accumulation still holds through the shift path."""
    torch.manual_seed(23)
    x = torch.randn(8, 4, 8, 8, dtype=torch.float16)
    w = torch.randn(8, 4, 3, 3, dtype=torch.float16, requires_grad=True)
    with flag_gems.use_gems():
        out = F.conv2d(x, w, None, 1, 1)
        g = torch.randn_like(out)
        out.backward(g)
        got = w.grad.clone()
    x64 = x.double()
    w64 = w.detach().double().requires_grad_(True)
    F.conv2d(x64, w64, None, 1, 1).backward(g.double())
    ref = w64.grad.float()
    rel = (got.float() - ref).abs().max() / ref.abs().max()
    assert rel < 5e-3, f"f16 wgrad relative error {rel:.2e}"


# wave183: the shift kernel stores each tap plane as one flat run of BH*OW
# elements for 16-bit data whose OW is a power of two.  The comparison is
# against an as_strided view of the padded input, not against F.unfold, because
# gems also answers unfold when the dispatch is "off".


def _ref_strided(x, k, d, p, s):
    xp = F.pad(x, (p[1], p[1], p[0], p[0])).contiguous()
    n, c = x.shape[0], x.shape[1]
    oh = (x.shape[-2] + 2 * p[0] - d[0] * (k[0] - 1) - 1) // s[0] + 1
    ow = (x.shape[-1] + 2 * p[1] - d[1] * (k[1] - 1) - 1) // s[1] + 1
    sn, sc, sh, sw = xp.stride()
    v = xp.as_strided(
        (n, c, k[0], k[1], oh, ow),
        (sn, sc, d[0] * sh, d[1] * sw, s[0] * sh, s[1] * sw),
    )
    return v.reshape(n, c * k[0] * k[1], oh * ow)


STORE1D_GEOMETRIES = [
    ((4, 8, 32, 32), (3, 3), (1, 1), (1, 1), (1, 1)),
    ((2, 8, 64, 64), (5, 5), (1, 1), (2, 2), (1, 1)),
    ((2, 4, 30, 32), (3, 3), (1, 1), (1, 1), (1, 1)),
    ((2, 4, 16, 16), (3, 3), (1, 1), (1, 1), (1, 1)),
]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape,kernel,dilation,padding,stride", STORE1D_GEOMETRIES)
def test_store1d_matches_strided_reference(shape, kernel, dilation, padding,
                                           stride, dtype):
    torch.manual_seed(29)
    x = torch.randn(*shape, dtype=dtype)
    ref = _ref_strided(x, kernel, dilation, padding, stride)
    oh = (shape[-2] + 2 * padding[0] - dilation[0] * (kernel[0] - 1) - 1) // stride[0] + 1
    ow = (shape[-1] + 2 * padding[1] - dilation[1] * (kernel[1] - 1) - 1) // stride[1] + 1
    assert ref.shape == (shape[0], shape[1] * kernel[0] * kernel[1], oh * ow)
    assert im2col_mod._im2col_store1d_ok(dtype, ow, stride[1], dilation[1])
    with flag_gems.use_gems():
        got = F.unfold(x, kernel, dilation=dilation, padding=padding, stride=stride)
    assert torch.equal(got, ref)


def test_store1d_off_still_exact(monkeypatch):
    monkeypatch.setenv("FLAGGEMS_IM2COL_STORE1D", "0")
    torch.manual_seed(31)
    x = torch.randn(3, 6, 32, 32, dtype=torch.float16)
    ref = _ref_strided(x, (3, 3), (1, 1), (1, 1), (1, 1))
    with flag_gems.use_gems():
        got = F.unfold(x, (3, 3), padding=1)
    assert torch.equal(got, ref)


def test_store1d_gate():
    ok = im2col_mod._im2col_store1d_ok
    assert ok(torch.float16, 32, 1, 1) is True
    assert ok(torch.bfloat16, 128, 1, 1) is True
    # f32 keeps the 2-D store (it is faster there), stride/dilation != 1 too
    assert ok(torch.float32, 32, 1, 1) is False
    assert ok(torch.float16, 32, 2, 1) is False
    assert ok(torch.float16, 32, 1, 2) is False
    # non-power-of-two OW, or a tile too small to amortise the flatten
    assert ok(torch.float16, 28, 1, 1) is False
    assert ok(torch.float16, 8, 1, 1) is False
    assert ok(torch.float16, 2048, 1, 1) is False
