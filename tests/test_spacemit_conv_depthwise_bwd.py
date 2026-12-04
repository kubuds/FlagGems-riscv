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
"""Convolution backward with one output channel per group (wave184).

``_conv2d_input_grad_fold`` looped ``in_n * groups`` rank-1 matmuls
(``[kk,1] @ [1,L]``) to build the dX patch matrix - 512 dispatches at
(8,64,32,32) k3p1, 0.39 ms each, 450 ms of the call.  With one output channel
per group every patch row is just ``dy`` scaled by one weight, so the patch
matrix is a 1-D scaled copy (``dw_dx_cols``) and the fold is unchanged.

``_conv2d_weight_grad_unfold`` ran one unfold and one bmm per group on
single-output slabs (202 ms for a 4.7M-element reduction); one unfold over the
whole channel axis now feeds a (sample*channel, tap) 1-D reduce
(``dw_weight_grad``).

Measured training step (forward + backward of ``y.sum()``), same process,
interleaved, min of 3: (8,64,32,32) k3p1 depthwise f32 645 -> 63 ms, f16
734 -> 83, bf16 744 -> 85, (16,32,16,16) 431 -> 44, (4,128,28,28) 798 -> 73,
k5 p2 748 -> 143, stride 2 523 -> 57, (8,96,56,56) f16 2093 -> 378,
(2,256,14,14) 1142 -> 257.  A depthwise-separable block (dw3x3 + pw1x1)
8x64x32x32 train step went 693 -> 76 ms (9.2x) f32 and 816 -> 118 (6.9x) f16.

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

bmod = importlib.import_module("flag_gems.runtime.backend._spacemit.ops.conv2d")

pytestmark = pytest.mark.skipif(
    getattr(flag_gems, "vendor_name", "spacemit") != "spacemit",
    reason="the one-output-per-group backward route is a spacemit-backend op",
)

KNOB = "FLAGGEMS_SPACEMIT_DW_BWD"


def _oracle(xn, wn, stride, padding, dilation):
    """f64 dx / dw of ``y.sum()`` (dy == ones), any groups / channels per group."""
    n, c, h, w = xn.shape
    g, wc, k = wn.shape[0], wn.shape[1], wn.shape[2]
    s, p, d = stride, padding, dilation
    oh = (h + 2 * p - d * (k - 1) - 1) // s + 1
    ow = (w + 2 * p - d * (k - 1) - 1) // s + 1
    dx = np.zeros_like(xn)
    dw = np.zeros_like(wn)
    ch = np.arange(c)
    rep = wn[ch // wc, ch % wc]  # per-channel weight on the flat channel axis
    for kh in range(k):
        for kw in range(k):
            ys = np.arange(oh) * s + kh * d - p
            xs = np.arange(ow) * s + kw * d - p
            vy = (ys >= 0) & (ys < h)
            vx = (xs >= 0) & (xs < w)
            slab = xn[:, :, ys[vy][:, None], xs[vx][None, :]]  # (n,c,ri,ci)
            dw[:, :, kh, kw] = slab.sum(axis=(0, 2, 3)).reshape(g, wc)
            dx[:, :, ys[vy][:, None], xs[vx][None, :]] += rep[:, kh, kw][
                None, :, None, None
            ]
    return dx, dw


def _rel(a, ref):
    scale = np.abs(ref).max() or 1.0
    return float(np.abs(a - ref).max() / scale)


def _build(shape, k, dtype, seed=5, groups=None, wc=1):
    rng = np.random.default_rng(seed)
    n, c, h, w = shape
    groups = c if groups is None else groups
    xa = rng.standard_normal((n, c, h, w), dtype=np.float32)
    wa = (rng.standard_normal((groups, wc, k, k), dtype=np.float32) * 0.25
          ).astype(np.float32)
    x = torch.tensor(xa, dtype=dtype).requires_grad_(True)
    wt = torch.tensor(wa, dtype=dtype).requires_grad_(True)
    return x, wt, xa.astype(np.float64), wa.astype(np.float64)


def _grads(x, wt, stride, padding, dilation, groups):
    y = F.conv2d(x, wt, None, stride=stride, padding=padding, dilation=dilation,
                 groups=groups)
    return torch.autograd.grad(y, (x, wt), torch.ones_like(y))


def _out_px(shape, k, s, p, d):
    n, c, h, w = shape
    oh = (h + 2 * p - d * (k - 1) - 1) // s + 1
    ow = (w + 2 * p - d * (k - 1) - 1) // s + 1
    return oh * ow


GEOM = [
    # (shape, k, stride, padding, dilation)
    ((2, 8, 8, 8), 3, 1, 1, 1),
    ((2, 5, 7, 9), 3, 1, 1, 1),     # odd H/W, non-pow2 plane
    ((3, 16, 16, 16), 3, 2, 1, 1),
    ((2, 8, 8, 8), 5, 1, 2, 1),
    ((2, 8, 8, 8), 3, 1, 2, 2),
    ((1, 4, 5, 5), 2, 1, 0, 1),
]


@pytest.mark.parametrize("geom", GEOM)
@pytest.mark.parametrize(
    "dtype,tol",
    [(torch.float32, 1e-5), (torch.float16, 3e-3), (torch.bfloat16, 2e-2)],
)
def test_depthwise_bwd_matches_f64(geom, dtype, tol):
    shape, k, s, p, d = geom
    if dtype is torch.bfloat16 and _out_px(shape, k, s, p, d) < 256:
        # bf16 conv2d forward below 256 output pixels fails to compile in this
        # build (conv2d_forward_kernel, wave179) - pre-existing, not this route.
        pytest.skip("bf16 im2col forward does not compile below 256 px")
    x, wt, xa, wa = _build(shape, k, dtype)
    with flag_gems.use_gems():
        gx, gw = _grads(x, wt, s, p, d, shape[1])
    dxr, dwr = _oracle(xa, wa, s, p, d)
    assert _rel(gx.float().numpy(), dxr) < tol
    assert _rel(gw.float().numpy(), dwr) < tol


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.float16, 3e-3)])
def test_two_input_channels_per_group_matches_f64(dtype, tol):
    """out_c == 1 with weight_c == 2: same route, weight row is still a scalar."""
    shape, k, s, p, d, groups = (2, 16, 8, 8), 3, 1, 1, 1, 8
    x, wt, xa, wa = _build(shape, k, dtype, groups=groups, wc=2)
    with flag_gems.use_gems():
        gx, gw = _grads(x, wt, s, p, d, groups)
    dxr, dwr = _oracle(xa, wa, s, p, d)
    assert _rel(gx.float().numpy(), dxr) < tol
    assert _rel(gw.float().numpy(), dwr) < tol


TRAIN_SHAPES = [((2, 16, 12, 12), 3, 1, 1, 1), ((2, 32, 16, 16), 3, 2, 1, 1)]


@pytest.mark.parametrize("shape,k,s,p,d", TRAIN_SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_depthwise_bwd_arms_agree(shape, k, s, p, d, dtype):
    """Knob off (matmul loop) and on (scaled copy) give the same numbers."""
    x, wt, _, _ = _build(shape, k, dtype)
    with flag_gems.use_gems():
        os.environ[KNOB] = "0"
        try:
            gx0, gw0 = _grads(x, wt, s, p, d, shape[1])
        finally:
            del os.environ[KNOB]
        gx1, gw1 = _grads(x, wt, s, p, d, shape[1])
    # dX is one multiply per element on both arms: bitwise equal.
    assert torch.equal(gx0, gx1)
    # dW sums in a different order (per-sample partials): last-bit only.
    assert _rel(gw1.float().numpy(), gw0.float().numpy()) < 2e-6


def test_route_is_taken(monkeypatch):
    calls = []
    orig_dx = bmod.dw_dx_cols
    orig_dw = bmod.dw_weight_grad

    def spy_dx(*a, **k):
        calls.append("dx")
        return orig_dx(*a, **k)

    def spy_dw(*a, **k):
        calls.append("dw")
        return orig_dw(*a, **k)

    monkeypatch.setattr(bmod, "dw_dx_cols", spy_dx)
    monkeypatch.setattr(bmod, "dw_weight_grad", spy_dw)
    shape, k = (2, 8, 8, 8), 3
    x, wt, _, _ = _build(shape, k, torch.float32)
    with flag_gems.use_gems():
        _grads(x, wt, 1, 1, 1, shape[1])
    assert sorted(calls) == ["dw", "dx"]


def test_knob_off_skips_route(monkeypatch):
    calls = []
    monkeypatch.setattr(bmod, "dw_dx_cols", lambda *a, **k: calls.append("dx"))
    monkeypatch.setenv(KNOB, "0")
    shape, k = (2, 8, 8, 8), 3
    x, wt, _, _ = _build(shape, k, torch.float32)
    with flag_gems.use_gems():
        gx, gw = _grads(x, wt, 1, 1, 1, shape[1])
    assert calls == []
    assert gx.abs().sum().item() > 0 and gw.abs().sum().item() > 0


def test_two_output_channels_per_group_stays_on_the_old_route(monkeypatch):
    """out_c == 2 means two weights per group: the route must decline."""
    calls = []
    orig = bmod.dw_weight_grad
    monkeypatch.setattr(
        bmod, "dw_weight_grad", lambda *a, **k: calls.append("dw") or orig(*a, **k)
    )
    rng = np.random.default_rng(3)
    xa = rng.standard_normal((2, 8, 8, 8), dtype=np.float32)
    wa = rng.standard_normal((16, 1, 3, 3), dtype=np.float32) * 0.2
    x = torch.tensor(xa).requires_grad_(True)
    wt = torch.tensor(wa).requires_grad_(True)
    with flag_gems.use_gems():
        y = F.conv2d(x, wt, None, padding=1, groups=8)
        _, gw = torch.autograd.grad(y, (x, wt), torch.ones_like(y))
    assert calls == []
    assert gw.shape == wt.shape and torch.isfinite(gw).all()


def test_partial_sum_is_f32(monkeypatch):
    """The reduce writes f32 partials whatever the carrier dtype."""
    seen = {}
    orig = bmod._dw_wgrad_kernel

    class Spy:
        def __getitem__(self, grid):
            def launch(*a, **k):
                seen["part_dtype"] = a[2].dtype
                return orig[grid](*a, **k)

            return launch

    monkeypatch.setattr(bmod, "_dw_wgrad_kernel", Spy())
    shape, k = (2, 8, 8, 8), 3
    x, wt, _, _ = _build(shape, k, torch.float16)
    with flag_gems.use_gems():
        _grads(x, wt, 1, 1, 1, shape[1])
    assert seen["part_dtype"] == torch.float32
