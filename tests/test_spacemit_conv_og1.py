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
"""Grouped convolution forward with one output channel per group (wave185).

``groups == out_channels`` with ``weight_c > 1`` is the forward half of the
wave184 backward class.  The fast gate rejected it (wave57: ``oc // groups < 2``
had no kernel), so it ran the generic im2col kernel, which pads weight_c to 16
per group: (8,64,32,32) g32 k3 p1 measured 590 ms of forward against 25 ms for
the same geometry as depthwise.  ``_conv_og1_direct`` sums CG*KH*KW shifted
scalar-weight planes over one output channel - no GEMM, no 32-lane padding.

The oracle below is a numpy float64 loop: this backend has no f64 conv2d and
its CPU reference path is unusably slow.
"""

import importlib
import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import flag_gems

fbmod = importlib.import_module(
    "flag_gems.runtime.backend._spacemit.ops.conv2d_fast")

pytestmark = pytest.mark.skipif(
    getattr(flag_gems, "vendor_name", "spacemit") != "spacemit",
    reason="the one-output-per-group forward route is a spacemit-backend op",
)

KNOB = "FLAGGEMS_SPACEMIT_CONV_OG1"


def _fwd_oracle(xn, wn, bn, stride, padding, dilation):
    """f64 forward of a conv with out_channels == groups."""
    n, c, h, w = xn.shape
    g, wc, k = wn.shape[0], wn.shape[1], wn.shape[2]
    s, p, d = stride, padding, dilation
    oh = (h + 2 * p - d * (k - 1) - 1) // s + 1
    ow = (w + 2 * p - d * (k - 1) - 1) // s + 1
    y = np.zeros((n, g, oh, ow), dtype=np.float64)
    for gi in range(g):
        for ci in range(wc):
            slab = xn[:, gi * wc + ci]
            for kh in range(k):
                ys = np.arange(oh) * s + kh * d - p
                vy = (ys >= 0) & (ys < h)
                iy, oy = ys[vy], np.arange(oh)[vy]
                for kw in range(k):
                    xs = np.arange(ow) * s + kw * d - p
                    vx = (xs >= 0) & (xs < w)
                    ix, ox = xs[vx], np.arange(ow)[vx]
                    y[:, gi, oy[:, None], ox[None, :]] += (
                        slab[:, iy[:, None], ix[None, :]]
                        * wn[gi, ci, kh, kw])
    if bn is not None:
        y += bn[None, :, None, None]
    return y


def _rel(a, ref):
    scale = np.abs(ref).max() or 1.0
    return float(np.abs(a - ref).max() / scale)


def _build(shape, k, dtype, groups, wc, seed=7, bias=False):
    rng = np.random.default_rng(seed)
    n, c, h, w = shape
    xa = rng.standard_normal((n, c, h, w), dtype=np.float32)
    wa = (rng.standard_normal((groups, wc, k, k), dtype=np.float32) * 0.25
          ).astype(np.float32)
    x = torch.tensor(xa, dtype=dtype)
    wt = torch.tensor(wa, dtype=dtype)
    if bias:
        ba = (rng.standard_normal((groups,), dtype=np.float32) * 0.1
              ).astype(np.float32)
        bt = torch.tensor(ba, dtype=dtype)
    else:
        ba = bt = None
    return x, wt, bt, xa.astype(np.float64), wa.astype(np.float64), ba


def _out_px(shape, k, s, p, d):
    n, c, h, w = shape
    oh = (h + 2 * p - d * (k - 1) - 1) // s + 1
    ow = (w + 2 * p - d * (k - 1) - 1) // s + 1
    return oh * ow


# Every cell clears the route's 1<<18 MAC floor; below it the two arms are
# launch-bound and the tap kernel measured a wash (9k MACs: 2.87 vs 2.86 ms).
GEOM = [
    # (shape, k, stride, padding, dilation, groups, weight_c)
    ((4, 32, 16, 16), 3, 1, 1, 1, 16, 2),
    ((6, 16, 17, 19), 3, 1, 1, 1, 8, 2),     # odd H/W
    ((8, 24, 32, 32), 3, 2, 1, 1, 12, 2),    # stride 2
    ((4, 32, 16, 16), 5, 1, 2, 1, 16, 2),
    ((8, 24, 16, 16), 3, 1, 1, 2, 12, 2),    # dilation 2
    ((4, 64, 16, 16), 3, 1, 1, 1, 16, 4),    # CG=4
    ((4, 64, 12, 12), 3, 1, 1, 1, 8, 8),     # CG=8
    ((8, 32, 14, 14), 3, 1, 1, 1, 16, 2),    # OW=14
]


@pytest.mark.parametrize("geom", GEOM)
@pytest.mark.parametrize(
    "dtype,tol",
    [(torch.float32, 1e-5), (torch.float16, 3e-3), (torch.bfloat16, 2e-2)],
)
def test_og1_matches_f64(geom, dtype, tol):
    shape, k, s, p, d, g, wc = geom
    x, wt, _, xa, wa, _ = _build(shape, k, dtype, g, wc)
    with flag_gems.use_gems():
        y = F.conv2d(x, wt, None, stride=s, padding=p, dilation=d, groups=g)
    yr = _fwd_oracle(xa, wa, None, s, p, d)
    assert _rel(y.float().numpy(), yr) < tol


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5),
                                       (torch.float16, 3e-3)])
def test_og1_bias_matches_f64(dtype, tol):
    shape, k, s, p, d, g, wc = (4, 32, 16, 16), 3, 1, 1, 1, 16, 2
    x, wt, bt, xa, wa, ba = _build(shape, k, dtype, g, wc, bias=True)
    with flag_gems.use_gems():
        y = F.conv2d(x, wt, bt, stride=s, padding=p, dilation=d, groups=g)
    yr = _fwd_oracle(xa, wa, ba, s, p, d)
    assert _rel(y.float().numpy(), yr) < tol


def test_og1_arms_agree():
    """Knob off (generic im2col) and on (scalar taps) agree in f32."""
    shape, k, s, p, d, g, wc = (4, 32, 16, 16), 3, 1, 1, 1, 16, 2
    x, wt, _, _, _, _ = _build(shape, k, torch.float32, g, wc)
    with flag_gems.use_gems():
        os.environ[KNOB] = "0"
        try:
            y0 = F.conv2d(x, wt, None, stride=s, padding=p, dilation=d,
                          groups=g)
        finally:
            del os.environ[KNOB]
        y1 = F.conv2d(x, wt, None, stride=s, padding=p, dilation=d, groups=g)
    assert _rel(y1.numpy(), y0.numpy()) < 1e-5


def test_og1_route_is_taken(monkeypatch):
    calls = []
    orig = fbmod._conv_og1_direct

    def spy(*a, **k):
        calls.append(1)
        return orig(*a, **k)

    monkeypatch.setattr(fbmod, "_conv_og1_direct", spy)
    shape, k, s, p, d, g, wc = (4, 32, 16, 16), 3, 1, 1, 1, 16, 2
    x, wt, _, _, _, _ = _build(shape, k, torch.float32, g, wc)
    with flag_gems.use_gems():
        F.conv2d(x, wt, None, stride=s, padding=p, dilation=d, groups=g)
    assert calls == [1]


def test_og1_knob_off_skips_route(monkeypatch):
    calls = []
    monkeypatch.setattr(fbmod, "_conv_og1_direct",
                        lambda *a, **k: calls.append(1))
    shape, k, s, p, d, g, wc = (4, 32, 16, 16), 3, 1, 1, 1, 16, 2
    x, wt, _, _, _, _ = _build(shape, k, torch.float32, g, wc)
    os.environ[KNOB] = "0"
    try:
        with flag_gems.use_gems():
            F.conv2d(x, wt, None, stride=s, padding=p, dilation=d, groups=g)
    finally:
        del os.environ[KNOB]
    assert calls == []


def test_og1_does_not_claim_depthwise(monkeypatch):
    """wt_c == 1 keeps the depthwise kernel (and its stride/dilation gates)."""
    calls = []
    monkeypatch.setattr(fbmod, "_conv_og1_direct",
                        lambda *a, **k: calls.append(1))
    shape, k, s, p, d = (4, 32, 16, 16), 3, 1, 1, 1
    x, wt, _, _, _, _ = _build(shape, k, torch.float32, 32, 1)
    with flag_gems.use_gems():
        F.conv2d(x, wt, None, stride=s, padding=p, dilation=d, groups=32)
    assert calls == []


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5),
                                       (torch.float16, 3e-3)])
def test_og1_train_grads_match_f64(dtype, tol):
    """Training forward takes the new route; the wave184 backward is unchanged."""
    shape, k, s, p, d, g, wc = (4, 32, 16, 16), 3, 1, 1, 1, 16, 2
    x, wt, _, xa, wa, _ = _build(shape, k, dtype, g, wc)
    x = x.requires_grad_(True)
    wt = wt.requires_grad_(True)
    with flag_gems.use_gems():
        y = F.conv2d(x, wt, None, stride=s, padding=p, dilation=d, groups=g)
        gx, gw = torch.autograd.grad(y, (x, wt), torch.ones_like(y))
    # f64 grads of y.sum() straight from the forward oracle's jacobian:
    # dy == 1, so dX is the conv of ones with w and dW the correlation with x.
    n, c, h, w = xa.shape
    oh, ow = y.shape[2], y.shape[3]
    dxr = np.zeros_like(xa)
    dwr = np.zeros_like(wa)
    ch = np.arange(c)
    rep = wa[ch // wc, ch % wc]
    for kh in range(k):
        ys = np.arange(oh) * s + kh * d - p
        vy = (ys >= 0) & (ys < h)
        for kw in range(k):
            xs = np.arange(ow) * s + kw * d - p
            vx = (xs >= 0) & (xs < w)
            slab = xa[:, :, ys[vy][:, None], xs[vx][None, :]]
            dwr[:, :, kh, kw] = slab.sum(axis=(0, 2, 3)).reshape(g, wc)
            dxr[:, :, ys[vy][:, None], xs[vx][None, :]] += rep[:, kh, kw][
                None, :, None, None]
    assert _rel(gx.float().numpy(), dxr) < tol
    assert _rel(gw.float().numpy(), dwr) < tol
