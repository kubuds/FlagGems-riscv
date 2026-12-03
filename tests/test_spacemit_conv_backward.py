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
"""A scalar-loss conv2d backward works on this backend (wave177).

``loss.backward()`` with a scalar loss hands conv2d a grad_output whose strides
are all zero.  The f32 dX matmul lowers that stride-0 operand into an smt
descriptor, spine-opt emits ``spestruct.pack``, and ``mlir-translate`` has no
such dialect registered - the whole backward died with "Dialect `spestruct' not
found".  f16 only survived because ``.to(f32)`` materialised the operand on the
way in.

``Conv2d.backward`` now normalises a non-contiguous grad at the entry.  The
pure-broadcast case is filled by a 1-D kernel (0.27 ms for a 4 MB f32 grad);
aten's own copy runs the generic rank-4 strided kernel at 0.2 GB/s and takes
21.3 ms on the same tensor, so ``.contiguous()`` alone is not an acceptable fix.

The oracle for every backward test is the same computation with an explicit
``ones()`` grad, which the existing conv2d suites already pin against f64.
"""

import importlib
import os

import pytest
import torch
import torch.nn.functional as F

import flag_gems

conv_mod = importlib.import_module("flag_gems.runtime.backend._spacemit.ops.conv2d")
materialize_out_grad = conv_mod.materialize_out_grad

pytestmark = pytest.mark.skipif(
    getattr(flag_gems, "vendor_name", "spacemit") != "spacemit",
    reason="the materialisation helper is a spacemit-backend op",
)


def _words(t):
    """Bit pattern of a float tensor as integers (torch.equal skips NaN only)."""
    itype = torch.int32 if t.dtype in (torch.float32,) else torch.int16
    return t.contiguous().reshape(-1).view(itype)


def _biteq(a, b):
    return a.shape == b.shape and _words(a).equal(_words(b))


def _make(shape, wshape, pad, dtype, seed=7):
    torch.manual_seed(seed)
    x = torch.randn(*shape)
    w = torch.randn(*wshape)
    return x.to(dtype), w.to(dtype), pad


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_materialize_pure_broadcast(dtype):
    with flag_gems.use_gems():
        g = torch.ones((), dtype=dtype).expand(16, 64, 32, 32)
        got = materialize_out_grad(g)
    assert got.is_contiguous()
    assert got.dtype == dtype and got.shape == (16, 64, 32, 32)
    assert _biteq(got, g.contiguous())


def test_materialize_passthrough_is_free():
    with flag_gems.use_gems():
        g = torch.randn(4, 8, 8, 8)
        assert materialize_out_grad(g) is g


def test_materialize_partial_expand():
    """Broadcast on some axes only: no fill, but a correct dense copy."""
    with flag_gems.use_gems():
        base = torch.randn(1, 8, 8, 8)
        g = base.expand(4, 8, 8, 8)
        got = materialize_out_grad(g)
        assert got.is_contiguous()
        assert _biteq(got, g.contiguous())
        assert _biteq(got[3], base[0])


def test_materialize_strided_source():
    with flag_gems.use_gems():
        base = torch.randn(4, 8, 8, 16)
        g = base[:, :, :, ::2]
        got = materialize_out_grad(g)
        assert got.is_contiguous()
        assert _biteq(got, g.contiguous())


def test_materialize_f64_falls_back():
    with flag_gems.use_gems():
        g = torch.ones((), dtype=torch.float64).expand(2, 4, 8, 8)
        got = materialize_out_grad(g)
        assert got.dtype == torch.float64
        assert _biteq(got, g.contiguous())


@pytest.mark.parametrize(
    "shape,wshape,pad,dtype,seed",
    [
        ((2, 4, 8, 8), (4, 4, 3, 3), 1, torch.float32, 11),
        ((8, 16, 16, 16), (16, 16, 3, 3), 1, torch.float32, 12),
        ((8, 16, 16, 16), (16, 16, 3, 3), 1, torch.float16, 13),
        ((4, 8, 16, 16), (8, 8, 3, 3), 2, torch.float32, 14),
    ],
)
def test_sum_backward_matches_ones(shape, wshape, pad, dtype, seed):
    """The scalar-loss backward is bit-identical to the explicit-ones one."""
    x, w, pad = _make(shape, wshape, pad, dtype, seed)
    with flag_gems.use_gems():
        x1 = x.clone().requires_grad_(True)
        w1 = w.clone().requires_grad_(True)
        F.conv2d(x1, w1, None, 1, pad).sum().backward()
        dx_sum, dw_sum = x1.grad.clone(), w1.grad.clone()

        x2 = x.clone().requires_grad_(True)
        w2 = w.clone().requires_grad_(True)
        y = F.conv2d(x2, w2, None, 1, pad)
        y.backward(torch.ones_like(y))
        dx_ones, dw_ones = x2.grad, w2.grad
    assert _biteq(dx_sum, dx_ones), "dX differs between sum() and ones() backward"
    assert _biteq(dw_sum, dw_ones), "dW differs between sum() and ones() backward"


def test_partial_expand_backward():
    """A grad broadcast along the batch axis must not change the result."""
    x, w, pad = _make((8, 16, 16, 16), (16, 16, 3, 3), 1, torch.float32, 21)
    with flag_gems.use_gems():
        base = torch.zeros(1, 16, 16, 16)
        base[0, 0] = 1.0
        g = base.expand(8, 16, 16, 16)
        x1 = x.clone().requires_grad_(True)
        w1 = w.clone().requires_grad_(True)
        F.conv2d(x1, w1, None, 1, pad).backward(g)
        dx_exp, dw_exp = x1.grad.clone(), w1.grad.clone()

        x2 = x.clone().requires_grad_(True)
        w2 = w.clone().requires_grad_(True)
        F.conv2d(x2, w2, None, 1, pad).backward(g.contiguous())
        dx_ref, dw_ref = x2.grad, w2.grad
    assert _biteq(dx_exp, dx_ref), "expanded grad changed dX"
    assert _biteq(dw_exp, dw_ref), "expanded grad changed dW"


def test_strided_grad_backward():
    x, w, pad = _make((8, 16, 16, 16), (16, 16, 3, 3), 1, torch.float32, 22)
    with flag_gems.use_gems():
        big = torch.randn(8, 16, 16, 32)
        g = big[:, :, :, ::2]
        x1 = x.clone().requires_grad_(True)
        w1 = w.clone().requires_grad_(True)
        F.conv2d(x1, w1, None, 1, pad).backward(g)
        dx_str, dw_str = x1.grad.clone(), w1.grad.clone()

        x2 = x.clone().requires_grad_(True)
        w2 = w.clone().requires_grad_(True)
        F.conv2d(x2, w2, None, 1, pad).backward(g.contiguous())
        dx_ref, dw_ref = x2.grad, w2.grad
    assert _biteq(dx_str, dx_ref), "strided grad changed dX"
    assert _biteq(dw_str, dw_ref), "strided grad changed dW"


def test_contiguous_grad_unchanged():
    """The normal path (already contiguous) still matches the f64 reference."""
    x, w, pad = _make((8, 16, 16, 16), (16, 16, 3, 3), 1, torch.float32, 31)
    with flag_gems.use_gems():
        x1 = x.clone().requires_grad_(True)
        w1 = w.clone().requires_grad_(True)
        y = F.conv2d(x1, w1, None, 1, pad)
        g = torch.randn_like(y)
        y.backward(g)
        got = w1.grad.clone()
    x64 = x.double()
    w64 = w.detach().double().requires_grad_(True)
    F.conv2d(x64, w64, None, 1, pad).backward(g.double())
    ref = w64.grad.float()
    rel = (got.float() - ref).abs().max() / ref.abs().max()
    assert rel < 2e-5, f"f32 wgrad relative error {rel:.2e}"


@pytest.mark.parametrize(
    "shape,wshape,pad,stride,dilation,groups,dtype",
    [
        ((2, 4, 8, 8), (4, 4, 3, 3), 1, 1, 1, 1, torch.float32),
        ((2, 8, 16, 16), (8, 8, 3, 3), 1, 2, 1, 1, torch.float32),
        ((2, 4, 9, 9), (4, 4, 3, 3), 2, 1, 2, 1, torch.float32),
        ((2, 4, 8, 8), (4, 2, 3, 3), 1, 1, 1, 2, torch.float32),
        ((3, 16, 12, 12), (16, 16, 1, 1), 0, 1, 1, 1, torch.float32),
        ((1, 8, 16, 16), (8, 8, 3, 3), 1, 1, 1, 1, torch.float32),
        ((2, 8, 16, 16), (8, 8, 3, 3), 1, 2, 1, 1, torch.float16),
        ((2, 4, 8, 8), (4, 2, 3, 3), 1, 1, 1, 2, torch.float16),
    ],
)
def test_dx_matches_f64(shape, wshape, pad, stride, dilation, groups, dtype):
    """dX through the new batched-matmul route, against an f64 aten reference."""
    torch.manual_seed(41)
    x = torch.randn(*shape).to(dtype)
    w = torch.randn(*wshape).to(dtype)
    with flag_gems.use_gems():
        x1 = x.clone().requires_grad_(True)
        y = F.conv2d(x1, w, None, stride, pad, dilation, groups)
        g = torch.randn_like(y)
        y.backward(g)
        got = x1.grad.float()
    x64 = x.double().requires_grad_(True)
    F.conv2d(x64, w.double(), None, stride, pad, dilation, groups).backward(g.double())
    ref = x64.grad.float()
    rel = (got - ref).abs().max() / ref.abs().max()
    tol = 5e-3 if dtype == torch.float16 else 2e-5
    assert rel < tol, f"dX relative error {rel:.2e}"


@pytest.mark.parametrize(
    "shape,wshape,pad,stride,dilation,groups",
    [
        ((2, 4, 8, 8), (4, 4, 1, 1), 0, 1, 1, 1),
        ((2, 6, 9, 9), (6, 6, 1, 1), 0, 1, 1, 1),
        ((2, 4, 8, 8), (4, 4, 3, 3), 1, 2, 1, 1),
        ((2, 4, 8, 8), (4, 2, 3, 3), 1, 1, 1, 2),
        ((5, 8, 12, 12), (8, 8, 5, 5), 2, 1, 1, 1),
    ],
)
def test_dx_bmm_matches_mm_loop(shape, wshape, pad, stride, dilation, groups):
    """FLAGGEMS_SPACEMIT_CONV_DX_BMM flips between one bmm and in_n mm calls."""
    torch.manual_seed(43)
    x = torch.randn(*shape)
    w = torch.randn(*wshape)
    # torch.randn inside use_gems() does not reproduce (wave130 note), so the
    # grad has to exist before the loop or the two runs see different values.
    oh = (shape[2] + 2 * pad - dilation * (wshape[2] - 1) - 1) // stride + 1
    ow = (shape[3] + 2 * pad - dilation * (wshape[3] - 1) - 1) // stride + 1
    g = torch.randn(shape[0], wshape[0], oh, ow)
    grads = {}
    for tag, val in (("bmm", "1"), ("loop", "0")):
        os.environ["FLAGGEMS_SPACEMIT_CONV_DX_BMM"] = val
        with flag_gems.use_gems():
            x1 = x.clone().requires_grad_(True)
            y = F.conv2d(x1, w, None, stride, pad, dilation, groups)
            y.backward(g)
            grads[tag] = x1.grad.clone()
    os.environ.pop("FLAGGEMS_SPACEMIT_CONV_DX_BMM", None)
    assert _biteq(grads["bmm"], grads["loop"]), "bmm dX differs from the mm loop"
