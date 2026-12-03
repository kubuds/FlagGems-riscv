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
"""The direct-conv training route at stride > 1 (wave180).

wave179 routed the training forward through ``conv2d_direct`` but only at
stride 1: the im2col fallback is much cheaper than the vendor path at small
outputs.  The stride-2 training table was measured separately (same tensors,
interleaved arms, min of 3):

  depthwise (8,64,56,56) 1223.7 -> 66.5 ms (18.4x); f16 1640.0 -> 110.2 (14.9)
  f32 1x1 (8,64,32,32) 4.4 -> 1.7 (2.7x); f16 1x1 5.1 -> 16.2 (0.32x, stays)
  k5 1024 px 267.5 -> 37.8 (7.1x), 256 px 129.6 -> 39.0 (3.3x)
  3x3 c96-c512 1.5-11.1x at 49-1024 px, independent of batch
  3x3 c<=64 1.47-1.80x at 1024 px, 1.04x at 784 px, 0.71-0.84x below
  grouped stride 2 0.21-0.46x (per-group dispatch dominates) -> stays
  dilation stays; f16 c64 1024 px 0.92x where f32 is 1.23x -> f16 capped at
  c<=32 below the c96 class, f16 c128 1.64x rides the same c96 rule as f32.

The oracle is numpy float64 direct convolution: this backend's f64 conv2d is
not usable and its native f32 reference is unusably slow.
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


def _mk(n, c, h, w, oc, k, dtype, groups=1, seed=17):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, c, h, w, generator=g).to(dtype)
    wt = (torch.randn(oc, c // groups, k, k, generator=g) * 0.1).to(dtype)
    return x, wt


def _gate(x, w, bias, oh, ow, s=1, p=1, d=1, groups=1, sw=None):
    return conv_mod._conv2d_train_direct(
        x, w, bias, oh, ow, s, s if sw is None else sw, p, p, d, d, groups)


def test_stride2_gate_table():
    # route: 3x3 at oc>=96 is a win from 4x4 outputs up (2.0-11.1x)
    x, w = _mk(4, 128, 16, 16, 128, 3, torch.float32)
    assert _gate(x, w, None, 8, 8, s=2, p=1) is not None
    x, w = _mk(8, 96, 8, 8, 96, 3, torch.float32)
    assert _gate(x, w, None, 4, 4, s=2, p=1) is not None
    # route: c<=64 only from 1024 output pixels (1.2-1.8x)
    x, w = _mk(4, 32, 64, 64, 32, 3, torch.float32)
    assert _gate(x, w, None, 32, 32, s=2, p=1) is not None
    # stay: (8,32,32,32) s2 is 0.82x, (4,32,32,32) 0.37x, (8,64,32,32) 0.71x
    x, w = _mk(8, 32, 32, 32, 32, 3, torch.float32)
    assert _gate(x, w, None, 16, 16, s=2, p=1) is None
    x, w = _mk(8, 64, 32, 32, 64, 3, torch.float32)
    assert _gate(x, w, None, 16, 16, s=2, p=1) is None
    # stay: 784 px is a wash at c64 (1.04x)
    x, w = _mk(8, 64, 56, 56, 64, 3, torch.float32)
    assert _gate(x, w, None, 28, 28, s=2, p=1) is None
    # route: k5 and depthwise, any size the kernel can tile
    x, w = _mk(4, 32, 64, 64, 32, 5, torch.float32)
    assert _gate(x, w, None, 32, 32, s=2, p=2) is not None
    x, _ = _mk(4, 64, 16, 16, 64, 3, torch.float32)
    wd = (torch.randn(64, 1, 3, 3, generator=torch.Generator().manual_seed(5))
          * 0.1)
    assert _gate(x, wd, None, 8, 8, s=2, p=1, groups=64) is not None
    # route: f32 1x1 stride 2 (2.7x); f16 stays (0.32x)
    x1, w1 = _mk(8, 64, 32, 32, 64, 1, torch.float32)
    assert _gate(x1, w1, None, 16, 16, s=2, p=0) is not None
    x1h, w1h = _mk(8, 64, 32, 32, 64, 1, torch.float16)
    assert _gate(x1h, w1h, None, 16, 16, s=2, p=0) is None
    # stay: grouped stride 2 (0.21-0.46x), f16 c64 at 1024 px (0.92x),
    # mixed stride and dilation
    xg, wg = _mk(8, 64, 32, 32, 64, 3, torch.float32, groups=4)
    assert _gate(xg, wg, None, 16, 16, s=2, p=1, groups=4) is None
    xh, wh = _mk(8, 64, 64, 64, 64, 3, torch.float16)
    assert _gate(xh, wh, None, 32, 32, s=2, p=1) is None
    xm, wm = _mk(8, 128, 32, 32, 128, 3, torch.float32)
    assert _gate(xm, wm, None, 16, 32, s=2, sw=1, p=1) is None
    assert _gate(xm, wm, None, 16, 16, s=2, p=1, d=2) is None


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-4),
                                       (torch.float16, 5e-3)])
@pytest.mark.parametrize("shape,k,s,p", [
    ((4, 128, 16, 16, 128), 3, 2, 1),
    ((4, 32, 64, 64, 32), 5, 2, 2),
])
def test_stride2_forward_and_grads_match_f64(shape, k, s, p, dtype, tol):
    n, c, h, w, oc = shape
    x, wt = _mk(n, c, h, w, oc, k, dtype)
    bias = torch.randn(oc).to(dtype)

    with flag_gems.use_gems():
        xg = x.clone().requires_grad_(True)
        wg = wt.clone().requires_grad_(True)
        bg = bias.clone().requires_grad_(True)
        y = F.conv2d(xg, wg, bg, stride=s, padding=p)
        y.sum().backward()

    ry, rgx, rgw, rgb = _oracle(x, wt, bias, s, p, 1, 1)
    assert y.dtype == dtype
    assert _rel(y, ry) <= tol
    assert _rel(xg.grad, rgx) <= tol
    assert _rel(wg.grad, rgw) <= tol
    assert _rel(bg.grad, rgb) <= tol


def test_stride2_depthwise_matches_f64():
    """Depthwise goes direct; the K>=16 channel pad must not run before it.

    The pad turns (4,64,16,16) into (4,1024,16,16) and used to land before the
    route (102 MB / ~650 ms at (8,64,56,56)); correctness is the same either
    way, so this test is here for the forward/grad contract.
    """
    x, _ = _mk(4, 64, 16, 16, 64, 3, torch.float32)
    g = torch.Generator().manual_seed(5)
    wt = (torch.randn(64, 1, 3, 3, generator=g) * 0.1)
    bias = torch.randn(64)

    with flag_gems.use_gems():
        xg = x.clone().requires_grad_(True)
        wg = wt.clone().requires_grad_(True)
        bg = bias.clone().requires_grad_(True)
        y = F.conv2d(xg, wg, bg, stride=2, padding=1, groups=64)
        y.sum().backward()

    ry, rgx, rgw, rgb = _oracle(x, wt, bias, 2, 1, 1, 64)
    assert _rel(y, ry) <= 1e-4
    assert _rel(xg.grad, rgx) <= 1e-4
    assert _rel(wg.grad, rgw) <= 1e-4
    assert _rel(bg.grad, rgb) <= 1e-4


def test_small_channel_im2col_fallback_matches_f64():
    """c<16 declines the route and still takes the K>=16 padded im2col path.

    wave180 moved that channel padding inside the fallback branch; this guards
    that the fallback still pads and computes correctly.
    """
    cases = [((2, 3, 8, 8, 16), 1), ((2, 8, 8, 8, 8), 8)]
    with flag_gems.use_gems():
        for (n, c, h, w, oc), groups in cases:
            x, wt = _mk(n, c, h, w, oc, 3, torch.float32, groups=groups)
            bias = torch.randn(oc)
            y = F.conv2d(x, wt, bias, stride=1, padding=1, groups=groups)
            ry, _, _, _ = _oracle(x, wt, bias, 1, 1, 1, groups)
            assert _rel(y, ry) <= 1e-4


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_stride2_backward_is_bitwise_equal_between_arms(dtype):
    x, wt = _mk(4, 128, 16, 16, 128, 3, dtype)
    bias = torch.randn(128).to(dtype)
    g = torch.Generator().manual_seed(29)
    grad_out = torch.randn(4, 128, 8, 8, generator=g).to(dtype)

    grads = {}
    old = os.environ.get(KNOB)
    try:
        with flag_gems.use_gems():
            for arm in ("0", "1"):
                os.environ[KNOB] = arm
                xg = x.clone().requires_grad_(True)
                wg = wt.clone().requires_grad_(True)
                bg = bias.clone().requires_grad_(True)
                y = F.conv2d(xg, wg, bg, stride=2, padding=1)
                grads[arm] = torch.autograd.grad(y, (xg, wg, bg), grad_out)
    finally:
        if old is None:
            os.environ.pop(KNOB, None)
        else:
            os.environ[KNOB] = old

    for a, b in zip(grads["0"], grads["1"]):
        assert torch.equal(a, b)


def test_stride2_declined_shape_is_unchanged():
    """Where the table says no, the two arms are bit-identical."""
    x, wt = _mk(8, 64, 32, 32, 64, 3, torch.float32)
    old = os.environ.get(KNOB)
    outs = {}
    try:
        with flag_gems.use_gems():
            for arm in ("0", "1"):
                os.environ[KNOB] = arm
                outs[arm] = F.conv2d(x, wt, None, stride=2, padding=1)
    finally:
        if old is None:
            os.environ.pop(KNOB, None)
        else:
            os.environ[KNOB] = old
    assert torch.equal(outs["0"], outs["1"])
