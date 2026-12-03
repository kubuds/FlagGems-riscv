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
"""The direct-conv kernels on the conv2d training forward (wave179).

``Conv2d.forward`` used to run the im2col kernel for every autograd call: the
direct-conv routes were gated on ``not torch.is_grad_enabled()``.  The forward
arithmetic is the same either way, so the training path now calls
``conv2d_direct`` when the inference route gate accepts the shape and hangs the
unchanged ``Conv2d.backward`` off its output.  Measured training forwards,
im2col -> direct: (16,64,32,32) f32 263.6 -> 71.3 ms, f16 273.5 -> 93.8,
(16,128,16,16) 335.3 -> 50.2, depthwise (8,64,32,32) 1127.8 -> 228.3,
dilation 3x3 98.6 -> 21.4, 1x1 f32 16.8 -> 2.2.

The route is narrowed for training: the fallback here is our own im2col kernel
(not the vendor path the inference gate was tuned against), which wins at
outputs below 256 pixels, so those stay on im2col.  Stride > 1 has its own
table (wave180, see test_spacemit_conv_train_stride.py).  f16 1x1 (0.76x) and
f16/bf16 below 2M MACs also stay; depthwise keeps a 4K floor.

The oracle below is a numpy float64 direct convolution, because this backend
does not implement f64 conv2d and its CPU reference path is unusably slow.
"""

import importlib
import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import flag_gems

conv_mod = importlib.import_module("flag_gems.ops.conv2d")

pytestmark = pytest.mark.skipif(
    getattr(flag_gems, "vendor_name", "spacemit") != "spacemit",
    reason="the direct-conv training route is a spacemit-backend op",
)

KNOB = "FLAGGEMS_SPACEMIT_CONV_TRAIN_DIRECT"


def _oracle(x, w, b, stride, padding, dilation, groups):
    """f64 forward and the gradients of ``y.sum()`` (dy == ones)."""
    xn = x.double().numpy()
    wn = w.double().numpy()
    n, c, h, ww = xn.shape
    oc, cg, kh, kw = wn.shape
    s, p, d = stride, padding, dilation
    oh = (h + 2 * p - d * (kh - 1) - 1) // s + 1
    ow = (ww + 2 * p - d * (kw - 1) - 1) // s + 1
    xp = np.pad(xn, ((0, 0), (0, 0), (p, p), (p, p)))
    y = np.zeros((n, oc, oh, ow))
    gw = np.zeros_like(wn)
    gxp = np.zeros_like(xp)
    og = oc // groups
    for gi in range(groups):
        xs = xp[:, gi * cg:(gi + 1) * cg]
        ws = wn[gi * og:(gi + 1) * og]
        for i in range(kh):
            for j in range(kw):
                sl = xs[:, :, i * d:i * d + (oh - 1) * s + 1:s,
                        j * d:j * d + (ow - 1) * s + 1:s]
                y[:, gi * og:(gi + 1) * og] += np.einsum(
                    "nchw,oc->nohw", sl, ws[:, :, i, j], optimize=True)
                gw[gi * og:(gi + 1) * og, :, i, j] = sl.sum(axis=(0, 2, 3))
                gxp[:, gi * cg:(gi + 1) * cg, i * d:i * d + (oh - 1) * s + 1:s,
                    j * d:j * d + (ow - 1) * s + 1:s] += ws[:, :, i, j].sum(
                    axis=0)[None, :, None, None]
    if b is not None:
        y += b.double().numpy()[None, :, None, None]
        gb = np.full(oc, float(n * oh * ow))
    else:
        gb = None
    gx = gxp[:, :, p:p + h, p:p + ww]
    return (torch.from_numpy(y), torch.from_numpy(gx),
            torch.from_numpy(gw),
            torch.from_numpy(gb) if gb is not None else None)


def _rel(got, want):
    d = (got.float() - want.float()).abs().max().item()
    s = want.float().abs().max().item()
    return d / s if s > 0 else d


def _mk(n, c, h, w, oc, k, dtype, seed=17):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, c, h, w, generator=g).to(dtype)
    wt = (torch.randn(oc, c, k, k, generator=g) * 0.1).to(dtype)
    return x, wt


def _gate(x, w, bias, oh, ow, s=1, p=1, d=1, groups=1):
    return conv_mod._conv2d_train_direct(
        x, w, bias, oh, ow, s, s, p, p, d, d, groups)


def test_gate_boundaries():
    x, w = _mk(4, 32, 16, 16, 32, 3, torch.float32)
    assert _gate(x, w, None, 16, 16) is not None

    # below the 256-pixel floor the im2col kernel wins (0.49x at 10x10)
    x10, w10 = _mk(4, 32, 10, 10, 32, 3, torch.float32)
    assert _gate(x10, w10, None, 10, 10) is None

    # this small stride-2 shape stays on im2col (0.37-0.82x measured; the
    # stride-2 table lives in test_spacemit_conv_train_stride.py)
    x32, w32 = _mk(4, 32, 32, 32, 32, 3, torch.float32)
    assert _gate(x32, w32, None, 16, 16, s=2, p=1) is None

    # f16/bf16 under 2M MACs, and f16 1x1, stay on im2col
    x16, w16 = _mk(2, 16, 16, 16, 16, 3, torch.float16)
    assert _gate(x16, w16, None, 16, 16) is None
    x1, w1 = _mk(8, 64, 32, 32, 64, 1, torch.float16)
    assert _gate(x1, w1, None, 32, 32, p=0) is None
    x1f, w1f = _mk(8, 64, 32, 32, 64, 1, torch.float32)
    assert _gate(x1f, w1f, None, 32, 32, p=0) is not None

    # depthwise keeps the low floor
    xd, _ = _mk(4, 32, 16, 16, 32, 3, torch.float32)
    wd = torch.randn(32, 1, 3, 3) * 0.1
    assert _gate(xd, wd, None, 16, 16, groups=32) is not None

    # non-contiguous input and a mismatched bias dtype fall back
    xt = x.transpose(2, 3)
    assert _gate(xt, w, None, 16, 16) is None
    assert _gate(x, w, torch.randn(32, dtype=torch.float16), 16, 16) is None


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-4),
                                       (torch.float16, 5e-3)])
@pytest.mark.parametrize("shape,groups", [
    ((4, 32, 16, 16, 32), 1),
    ((8, 32, 16, 16, 32), 1),
    ((4, 32, 16, 16, 32), 32),   # depthwise
])
def test_forward_and_grads_match_f64(shape, groups, dtype, tol):
    n, c, h, w, oc = shape
    x, wt = _mk(n, c, h, w, oc, 3, dtype)
    if groups == 32:
        wt = torch.randn(oc, 1, 3, 3, generator=torch.Generator().manual_seed(5))
        wt = (wt * 0.1).to(dtype)
    bias = None if groups != 1 else torch.randn(oc).to(dtype)

    with flag_gems.use_gems():
        xg = x.clone().requires_grad_(True)
        wg = wt.clone().requires_grad_(True)
        bg = bias.clone().requires_grad_(True) if bias is not None else None
        y = F.conv2d(xg, wg, bg, stride=1, padding=1, groups=groups)
        y.sum().backward()

    ry, rgx, rgw, rgb = _oracle(x, wt, bias, 1, 1, 1, groups)
    assert y.dtype == dtype
    assert _rel(y, ry) <= tol
    assert _rel(xg.grad, rgx) <= tol
    assert _rel(wg.grad, rgw) <= tol
    if bg is not None:
        assert _rel(bg.grad, rgb) <= tol


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_backward_is_bitwise_equal_between_arms(dtype):
    """The backward is untouched: same out_grad -> bit-identical grads."""
    x, wt = _mk(4, 32, 16, 16, 32, 3, dtype)
    bias = torch.randn(32).to(dtype)
    g = torch.Generator().manual_seed(29)
    grad_out = torch.randn(4, 32, 16, 16, generator=g).to(dtype)

    grads = {}
    old = os.environ.get(KNOB)
    try:
        with flag_gems.use_gems():
            for arm in ("0", "1"):
                os.environ[KNOB] = arm
                xg = x.clone().requires_grad_(True)
                wg = wt.clone().requires_grad_(True)
                bg = bias.clone().requires_grad_(True)
                y = F.conv2d(xg, wg, bg, stride=1, padding=1)
                grads[arm] = torch.autograd.grad(y, (xg, wg, bg), grad_out)
    finally:
        if old is None:
            os.environ.pop(KNOB, None)
        else:
            os.environ[KNOB] = old

    for a, b in zip(grads["0"], grads["1"]):
        assert torch.equal(a, b)


def test_declined_shape_is_unchanged():
    """Below the floor the knob makes no difference at all."""
    x, wt = _mk(4, 32, 10, 10, 32, 3, torch.float32)
    old = os.environ.get(KNOB)
    outs = {}
    try:
        with flag_gems.use_gems():
            for arm in ("0", "1"):
                os.environ[KNOB] = arm
                outs[arm] = F.conv2d(x, wt, None, stride=1, padding=1)
    finally:
        if old is None:
            os.environ.pop(KNOB, None)
        else:
            os.environ[KNOB] = old
    assert torch.equal(outs["0"], outs["1"])
