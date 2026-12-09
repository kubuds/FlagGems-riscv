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
"""Grouped convolution with more than one output channel per group (wave186).

Three rewrites live here:

* the input gradient used to run one ``mm`` per (sample, group) - 128 launches
  of ``[kk,og] @ [og,L]`` at (8,64,32,32) g16 oc64, 144 ms.  All of them are
  one ``bmm`` over the (sample, group) batch, bitwise identical per element.
* the weight gradient unfolded and cast every group slice separately (16
  unfolds + 32 casts, 73 ms); channel order is group-major, so one unfold over
  the whole channel axis feeds every group and only the ``bmm`` stays in the
  loop.  wave187 runs that bmm once over the flattened (sample, group) batch
  and reduces over the sample axis in one pass instead of `groups` bmm calls,
  `groups` tiny sums and `groups` slice stores (42.4 -> 12.5 ms).
* CG == 8 forward never took the block-diagonal dense route: the grouped
  phase kernel pads an 8-channel group to a 32-lane K block and rereads the
  plane per group, measured 1.9-3.1x slower than the dense conv.

The oracle is a numpy float64 loop (this backend has no f64 conv2d and its
CPU reference path is unusably slow).
"""

import importlib
import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import flag_gems

pytestmark = pytest.mark.skipif(
    getattr(flag_gems, "vendor_name", "spacemit") != "spacemit",
    reason="the grouped conv rewrites are spacemit-backend routes",
)

KNOB_DX = "FLAGGEMS_SPACEMIT_CONV_DX_BMM_G"
KNOB_DW = "FLAGGEMS_SPACEMIT_CONV_WGRAD_SHUNFOLD"
KNOB_WBATCH = "FLAGGEMS_SPACEMIT_CONV_WGRAD_BATCH"
KNOB_DENSEG = "FLAGGEMS_SPACEMIT_CONV_DENSEG"
KNOB_DXD = "FLAGGEMS_SPACEMIT_CONV_DX_DIRECT"
KNOB_DXF = "FLAGGEMS_SPACEMIT_CONV_DX_FLAT4"
KNOB_DXF16 = "FLAGGEMS_SPACEMIT_CONV_DX_FLAT4_16"
KNOB_WFLAT = "FLAGGEMS_SPACEMIT_CONV_WGRAD_FLAT"
KNOB_DWCH = "FLAGGEMS_SPACEMIT_CONV_DW_CHUNK"


def _taps2(oh, ow, h, w, kh, kw, sh, sw, ph, pw, dh, dw):
    """(ky, kx, out rows/cols, matching input rows/cols) per tap."""
    out = []
    for ky in range(kh):
        ys = np.arange(oh) * sh + ky * dh - ph
        vy = (ys >= 0) & (ys < h)
        oy, iy = np.arange(oh)[vy], ys[vy]
        for kx in range(kw):
            xs = np.arange(ow) * sw + kx * dw - pw
            vx = (xs >= 0) & (xs < w)
            ox, ix = np.arange(ow)[vx], xs[vx]
            out.append((ky, kx, oy, iy, ox, ix))
    return out


def _taps(oh, ow, h, w, k, s, p, d):
    return _taps2(oh, ow, h, w, k, k, s, s, p, p, d, d)


def _fwd_oracle2(xn, wn, sh, sw, ph, pw, dh, dw):
    n, c, h, w = xn.shape
    oc, wc, kh, kw = wn.shape
    g = c // wc
    og = oc // g
    oh = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    ow = (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    y = np.zeros((n, oc, oh, ow), dtype=np.float64)
    for oc_i in range(oc):
        gi = oc_i // og
        for ky, kx, oy, iy, ox, ix in _taps2(oh, ow, h, w, kh, kw, sh, sw,
                                             ph, pw, dh, dw):
            slab = xn[:, gi * wc:(gi + 1) * wc][:, :, iy][:, :, :, ix]
            y[:, oc_i, oy[:, None], ox[None, :]] += np.einsum(
                "ncij,c->nij", slab, wn[oc_i, :, ky, kx])
    return y


def _fwd_oracle(xn, wn, s, p, d):
    return _fwd_oracle2(xn, wn, s, s, p, p, d, d)


def _bwd_oracle2(xn, wn, dyn, sh, sw, ph, pw, dh, dw):
    n, c, h, w = xn.shape
    oc, wc, kh, kw = wn.shape
    g = c // wc
    og = oc // g
    oh, ow = dyn.shape[2], dyn.shape[3]
    dx = np.zeros_like(xn)
    dwr = np.zeros_like(wn)
    for oc_i in range(oc):
        gi = oc_i // og
        for ky, kx, oy, iy, ox, ix in _taps2(oh, ow, h, w, kh, kw, sh, sw,
                                             ph, pw, dh, dw):
            dslab = dyn[:, oc_i][:, oy][:, :, ox]
            xslab = xn[:, gi * wc:(gi + 1) * wc][:, :, iy][:, :, :, ix]
            dwr[oc_i, :, ky, kx] = np.einsum("nij,ncij->c", dslab, xslab)
            dx[:, gi * wc:(gi + 1) * wc, iy[:, None], ix[None, :]] += (
                dslab[:, None, :, :]
                * wn[oc_i, :, ky, kx][None, :, None, None])
    return dx, dwr


def _bwd_oracle(xn, wn, dyn, s, p, d):
    return _bwd_oracle2(xn, wn, dyn, s, s, p, p, d, d)


def _build2(shape, kh, kw, dtype, groups, wc, ocg, seed=11):
    rng = np.random.default_rng(seed)
    n, c, h, w = shape
    xa = rng.standard_normal((n, c, h, w), dtype=np.float32)
    wa = (rng.standard_normal((groups * ocg, wc, kh, kw), dtype=np.float32)
          * 0.25).astype(np.float32)
    return (torch.tensor(xa, dtype=dtype), torch.tensor(wa, dtype=dtype),
            xa.astype(np.float64), wa.astype(np.float64))


def _build(shape, k, dtype, groups, wc, ocg, seed=11):
    return _build2(shape, k, k, dtype, groups, wc, ocg, seed)


def _rel(a, ref):
    scale = np.abs(ref).max() or 1.0
    return float(np.abs(a - ref).max() / scale)


# (shape, k, stride, padding, dilation, groups, out-per-group)
GEOM = [
    ((2, 4, 6, 6), 3, 1, 1, 1, 2, 2),
    ((2, 8, 8, 8), 3, 1, 1, 1, 4, 2),
    ((2, 8, 9, 7), 3, 2, 1, 1, 4, 2),     # stride 2, odd H/W
    ((2, 4, 8, 8), 5, 1, 2, 1, 2, 2),     # 5x5
    ((2, 8, 8, 8), 3, 1, 1, 2, 4, 2),     # dilation 2
    ((2, 6, 7, 7), 3, 1, 1, 1, 3, 2),     # non-power-of-two groups
    ((2, 8, 8, 8), 3, 1, 1, 1, 2, 4),     # four outputs per group
]


@pytest.mark.parametrize("geom", GEOM)
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5),
                                       (torch.float16, 3e-3)])
def test_group_fwd_matches_f64(geom, dtype, tol):
    shape, k, s, p, d, g, ocg = geom
    wc = shape[1] // g
    x, wt, xa, wa = _build(shape, k, dtype, g, wc, ocg)
    with flag_gems.use_gems():
        y = F.conv2d(x, wt, None, stride=s, padding=p, dilation=d, groups=g)
    yr = _fwd_oracle(xa, wa, s, p, d)
    assert tuple(y.shape) == yr.shape
    assert _rel(y.float().numpy(), yr) < tol


@pytest.mark.parametrize("geom", GEOM)
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 2e-5),
                                       (torch.float16, 4e-3)])
def test_group_bwd_matches_f64(geom, dtype, tol):
    shape, k, s, p, d, g, ocg = geom
    wc = shape[1] // g
    x, wt, xa, wa = _build(shape, k, dtype, g, wc, ocg)
    x = x.requires_grad_(True)
    wt = wt.requires_grad_(True)
    with flag_gems.use_gems():
        y = F.conv2d(x, wt, None, stride=s, padding=p, dilation=d, groups=g)
        gx, gw = torch.autograd.grad(y, (x, wt), torch.ones_like(y))
    # y.sum() has dy == 1 everywhere, so the grads are the oracle at dy == 1
    dxr, dwr = _bwd_oracle(xa, wa, np.ones(tuple(y.shape)), s, p, d)
    assert _rel(gx.float().numpy(), dxr) < tol
    assert _rel(gw.float().numpy(), dwr) < tol


@pytest.mark.parametrize("geom", [GEOM[0], GEOM[1], GEOM[6]])
def test_group_bwd_knobs_are_bitwise(geom):
    """The bmm dX and the shared-unfold dW are exact rewrites of the loops."""
    shape, k, s, p, d, g, ocg = geom
    wc = shape[1] // g
    x, wt, _, _ = _build(shape, k, torch.float32, g, wc, ocg)

    def grads():
        xx = x.clone().requires_grad_(True)
        ww = wt.clone().requires_grad_(True)
        with flag_gems.use_gems():
            y = F.conv2d(xx, ww, None, stride=s, padding=p, dilation=d,
                         groups=g)
            gx, gw = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
        return y.detach(), gx, gw

    os.environ[KNOB_DX] = "0"
    os.environ[KNOB_DW] = "0"
    os.environ[KNOB_DXD] = "0"
    try:
        y0, gx0, gw0 = grads()
    finally:
        del os.environ[KNOB_DX]
        del os.environ[KNOB_DW]
        del os.environ[KNOB_DXD]
    y1, gx1, gw1 = grads()
    assert torch.equal(y1, y0)
    assert torch.equal(gx1, gx0)
    assert torch.equal(gw1, gw0)


# wave205: pad below the centre and non-square 3x5 / 5x3 kernels.  Planes are
# >= 256 px and wc is 4 so the flat dX route is inside its envelope (the route
# indexes the input plane; dY is embedded at its top-left corner).
GEOM_PAD0 = [
    # (shape, kh, kw, ph, pw, groups, out-per-group) - stride 1, dilation 1
    ((2, 8, 18, 18), 3, 3, 0, 0, 2, 4),   # k3 pad0, og 4 (OT=4 dW core)
    ((2, 8, 20, 20), 5, 5, 0, 0, 2, 2),   # k5 pad0 (25-tap dW core)
    ((2, 8, 18, 20), 3, 5, 1, 2, 2, 2),   # non-square k3x5, centred pad
    ((2, 8, 18, 18), 5, 3, 2, 1, 2, 2),   # non-square k5x3, centred pad
    ((2, 8, 16, 16), 3, 3, 0, 0, 4, 2),   # og 2, ic 2
]


@pytest.mark.parametrize("geom", GEOM_PAD0)
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 2e-5),
                                       (torch.float16, 4e-3)])
def test_group_bwd_pad_below_centre_matches_f64(geom, dtype, tol):
    """wave205: dX and dW take pad below the centre and non-square kernels."""
    shape, kh, kw, ph, pw, g, ocg = geom
    wc = shape[1] // g
    x, wt, xa, wa = _build2(shape, kh, kw, dtype, g, wc, ocg)
    xx = x.clone().requires_grad_(True)
    ww = wt.clone().requires_grad_(True)
    with flag_gems.use_gems():
        y = F.conv2d(xx, ww, None, padding=(ph, pw), groups=g)
        gx, gw = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
    dxr, dwr = _bwd_oracle2(xa, wa, np.ones(tuple(y.shape)), 1, 1, ph, pw,
                            1, 1)
    assert _rel(gx.float().numpy(), dxr) < tol
    assert _rel(gw.float().numpy(), dwr) < tol


def test_group_bwd_pad_routes_are_in_gate():
    """The widened gates admit pad below the centre and keep pad > centre out."""
    from flag_gems.runtime.backend._spacemit.ops.conv2d import (
        dw_flat_applies,
        dx_direct_applies,
    )

    # (ic, og, ih, iw, kh, kw, ph, pw, dtype, oh, ow)
    assert dx_direct_applies(4, 4, 18, 18, 3, 3, 0, 0, torch.float32, 16, 16)
    assert dx_direct_applies(4, 2, 18, 20, 3, 5, 1, 2, torch.float32, 18, 18)
    assert dx_direct_applies(4, 2, 18, 18, 5, 3, 2, 1, torch.float32, 18, 18)
    assert dx_direct_applies(4, 4, 18, 18, 3, 3, 1, 1, torch.float32, 18, 18)
    assert not dx_direct_applies(4, 4, 18, 18, 3, 3, 2, 0,
                                 torch.float32, 20, 16)
    assert not dx_direct_applies(4, 4, 18, 18, 3, 3, 0, 0,
                                 torch.float32, 16, 16, dh=2, dw=2)
    assert not dx_direct_applies(4, 4, 18, 18, 3, 3, 0, 0, torch.float64,
                                 16, 16)
    for kh in (3, 5):
        for pad in range(kh // 2 + 1):
            assert dw_flat_applies(kh, kh, (1, 1), (pad, pad), (1, 1),
                                   torch.float32, 1 << 20)
        assert not dw_flat_applies(kh, kh, (1, 1), (kh // 2 + 1, kh // 2 + 1),
                                   (1, 1), torch.float32, 1 << 20)
        assert not dw_flat_applies(kh, kh, (2, 2), (kh // 2, kh // 2),
                                   (1, 1), torch.float32, 1 << 20)
    # wave208: 3x5 and 5x3 run the 5x5 kernels on a padded geometry, so they
    # are in the gate now; a pad past the centre of the real kernel is not
    assert dw_flat_applies(3, 5, (1, 1), (1, 2), (1, 1), torch.float32,
                           1 << 20)
    assert dw_flat_applies(5, 3, (1, 1), (2, 1), (1, 1), torch.float32,
                           1 << 20)
    assert dw_flat_applies(3, 5, (1, 1), (0, 0), (1, 1), torch.float32,
                           1 << 20)
    assert not dw_flat_applies(3, 5, (1, 1), (2, 2), (1, 1), torch.float32,
                               1 << 20)
    assert not dw_flat_applies(3, 7, (1, 1), (1, 3), (1, 1), torch.float32,
                               1 << 20)
    assert not dw_flat_applies(3, 3, (1, 1), (1, 1), (2, 2), torch.float32,
                               1 << 20)
    assert not dw_flat_applies(3, 3, (1, 1), (1, 1), (1, 1), torch.float32,
                               257 << 20)


def test_group_bwd_ic16_dx_routes_are_in_gate():
    """wave209: the 16-accumulator dX route takes ic 16 f32 at >= 1024 px.

    wave211 extends the same cell to f16/bf16 dY planes (the kernel widens
    the load); the 16-bit dtype still has the DX_FLAT4_16 opt-out in
    dx_direct itself.  wave212 drops the pixel floor to the flat route's own
    256: 784 px measured 2.46x the fold route on f32 (1.38x on the full step)
    and 576/256 px still win 1.93/1.23x, so 900 and below are inside now.
    """
    from flag_gems.runtime.backend._spacemit.ops.conv2d import (
        dx_direct_applies,
    )

    assert dx_direct_applies(16, 16, 34, 34, 3, 3, 1, 1, torch.float32,
                             34, 34)
    assert dx_direct_applies(16, 16, 32, 32, 3, 3, 1, 1, torch.float32,
                             32, 32)
    assert dx_direct_applies(16, 4, 34, 34, 3, 3, 1, 1, torch.float32,
                             34, 34)
    assert dx_direct_applies(16, 16, 30, 30, 3, 3, 1, 1, torch.float32,
                             30, 30)
    assert dx_direct_applies(16, 16, 28, 28, 3, 3, 1, 1, torch.float32,
                             28, 28)
    assert dx_direct_applies(16, 16, 16, 16, 3, 3, 1, 1, torch.float32,
                             16, 16)
    assert dx_direct_applies(16, 16, 34, 34, 3, 3, 1, 1, torch.float16,
                             34, 34)
    assert dx_direct_applies(16, 16, 34, 34, 3, 3, 1, 1, torch.bfloat16,
                             34, 34)
    assert dx_direct_applies(16, 16, 30, 30, 3, 3, 1, 1, torch.float16,
                             30, 30)
    assert dx_direct_applies(16, 16, 28, 28, 3, 3, 1, 1, torch.bfloat16,
                             28, 28)
    # the floor is the flat route's 256 px, not 16 px
    assert not dx_direct_applies(16, 16, 15, 15, 3, 3, 1, 1, torch.float32,
                                 15, 15)
    assert not dx_direct_applies(16, 16, 64, 4, 3, 3, 1, 1, torch.float32,
                                 64, 4)
    assert not dx_direct_applies(16, 20, 34, 34, 3, 3, 1, 1, torch.float32,
                                 34, 34)
    # wave211: the 8-accumulator kernel takes og up to 16 (it keeps one
    # accumulator per input channel, so the output count does not pressure
    # the registers); og 9..16 measured 1.26-1.70x the fold path.
    assert dx_direct_applies(8, 12, 34, 34, 3, 3, 1, 1, torch.float32,
                             34, 34)
    assert dx_direct_applies(8, 16, 64, 64, 3, 3, 1, 1, torch.float16,
                             64, 64)
    assert not dx_direct_applies(8, 20, 34, 34, 3, 3, 1, 1, torch.float32,
                                 34, 34)


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 2e-5),
                                       (torch.float16, 4e-3)])
@pytest.mark.parametrize("shape,g,icg,ocg", [
    ((2, 16, 34, 34), 2, 8, 12),   # og 12 on the 8-accumulator route
    ((2, 16, 34, 34), 2, 8, 16),   # og 16 at the new cap
])
def test_group_bwd_og_up_to_16_matches_f64(shape, g, icg, ocg, dtype, tol):
    """wave211: og 9..16 with ic <= 8 on the flat guard route matches f64."""
    x, wt, xa, wa = _build(shape, 3, dtype, g, icg, ocg)
    xx = x.clone().requires_grad_(True)
    ww = wt.clone().requires_grad_(True)
    with flag_gems.use_gems():
        y = F.conv2d(xx, ww, None, padding=1, groups=g)
        gx, gw = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
    n, c, h, w = shape
    dxr, dwr = _bwd_oracle2(xa, wa, np.ones((n, g * ocg, h, w)), 1, 1,
                            1, 1, 1, 1)
    assert _rel(gx.float().numpy(), dxr) < tol
    assert _rel(gw.float().numpy(), dwr) < tol


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 2e-5),
                                       (torch.float16, 4e-3),
                                       (torch.bfloat16, 4e-3)])
@pytest.mark.parametrize("shape,g,ocg", [
    ((2, 32, 34, 34), 2, 16),   # 16 channels per group, 16 outputs per group
    ((2, 32, 32, 36), 2, 16),   # non-square input plane
    ((2, 32, 28, 28), 2, 16),   # wave212: 784 px, the new floor region
    ((2, 32, 16, 16), 2, 16),   # wave212: 256 px, CHUNK=256 variant
    ((2, 32, 28, 20), 2, 16),   # wave212: 560 px, non-square tail block
])
def test_group_bwd_ic16_dx_matches_f64(shape, g, ocg, dtype, tol):
    """wave209/211/212: og16/ic16 dX on the flat guard route matches f64."""
    wc = shape[1] // g
    x, wt, xa, wa = _build(shape, 3, dtype, g, wc, ocg)
    xx = x.clone().requires_grad_(True)
    ww = wt.clone().requires_grad_(True)
    with flag_gems.use_gems():
        y = F.conv2d(xx, ww, None, padding=1, groups=g)
        gx, gw = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
    n, c, h, w = shape
    oh, ow = h, w
    dxr, dwr = _bwd_oracle2(xa, wa, np.ones((n, g * ocg, oh, ow)), 1, 1,
                            1, 1, 1, 1)
    assert _rel(gx.float().numpy(), dxr) < tol
    assert _rel(gw.float().numpy(), dwr) < tol


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 2e-5),
                                       (torch.float16, 4e-3)])
def test_dx_direct_matches_fold(dtype, tol):
    """wave188: the direct dX gather agrees with the cols+fold path.

    The geometry has to clear the route's gate (same-size output, >= 900
    pixels, more than one output per group), so it is bigger than the GEOM
    cases above.
    """
    shape, k, s, p, d, g, ocg = (1, 32, 30, 30), 3, 1, 1, 1, 8, 4
    wc = shape[1] // g
    x, wt, xa, wa = _build(shape, k, dtype, g, wc, ocg)

    def gx_of():
        xx = x.clone().requires_grad_(True)
        ww = wt.clone().requires_grad_(True)
        with flag_gems.use_gems():
            y = F.conv2d(xx, ww, None, stride=s, padding=p, dilation=d,
                         groups=g)
            gx, _ = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
        return gx

    os.environ[KNOB_DXD] = "0"
    try:
        gx_fold = gx_of()
    finally:
        del os.environ[KNOB_DXD]
    gx_direct = gx_of()
    dxr, _ = _bwd_oracle(xa, wa, np.ones((1, g * ocg, 30, 30)), s, p, d)
    assert _rel(gx_direct.float().numpy(), dxr) < tol
    assert _rel(gx_direct.float().numpy(), gx_fold.float().numpy()) < tol


FLAT_GEOM = [
    # (shape, k, stride, padding, groups, out-per-group)
    ((1, 16, 32, 32), 3, 1, 1, 4, 2),   # ic 4, og 2, power-of-two plane
    ((1, 16, 32, 32), 5, 1, 2, 4, 2),   # 5x5, same gate
]


@pytest.mark.parametrize("geom", FLAT_GEOM)
def test_dx_flat4_matches_f64_and_block(geom):
    """wave191: the flat 1-D tap dX agrees with the block kernel and the oracle."""
    shape, k, s, p, g, ocg = geom
    wc = shape[1] // g
    x, wt, xa, wa = _build(shape, k, torch.float32, g, wc, ocg)

    def gx_of():
        xx = x.clone().requires_grad_(True)
        ww = wt.clone().requires_grad_(True)
        with flag_gems.use_gems():
            y = F.conv2d(xx, ww, None, stride=s, padding=p, groups=g)
            gx, _ = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
        return gx

    os.environ[KNOB_DXF] = "0"
    try:
        gx_block = gx_of()
    finally:
        del os.environ[KNOB_DXF]
    gx_flat = gx_of()
    n, c, h, w = shape
    oh = h + 2 * p - k + 1
    dxr, _ = _bwd_oracle(xa, wa, np.ones((n, g * ocg, oh, oh)), s, p, 1)
    assert _rel(gx_flat.float().numpy(), dxr) < 2e-5
    assert _rel(gx_flat.float().numpy(), gx_block.float().numpy()) < 2e-5


def test_dx_flat4_knob_off_is_bitwise_out_of_gate():
    """wave196: a 30x30 (900 px) plane now runs the flat tap kernel.

    Wave191 asserted that a plane which is not a power of two stays on the
    block kernel; the gate has since been widened to non-pow2 planes, so both
    arms are the flat kernel and the outputs agree to f32 rounding.
    """
    shape, k, s, p, g, ocg = ((1, 32, 30, 30), 3, 1, 1, 8, 4)
    wc = shape[1] // g
    x, wt, _, _ = _build(shape, k, torch.float32, g, wc, ocg)

    def gx_of():
        xx = x.clone().requires_grad_(True)
        ww = wt.clone().requires_grad_(True)
        with flag_gems.use_gems():
            y = F.conv2d(xx, ww, None, stride=s, padding=p, groups=g)
            gx, _ = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
        return gx

    os.environ[KNOB_DXF] = "0"
    try:
        gx0 = gx_of()
    finally:
        del os.environ[KNOB_DXF]
    gx1 = gx_of()
    assert _rel(gx1.float().numpy(), gx0.float().numpy()) < 2e-5


# wave196: planes that CHUNK does not divide and IC up to eight.  The kernel
# derives its column with `idx % IW` and covers the tail by restarting the
# last block at P-CHUNK, so none of these shapes is gated out any more.
FLAT_GEOM_W196 = [
    # (shape, k, stride, padding, groups, out-per-group)
    ((1, 16, 28, 28), 3, 1, 1, 4, 4),    # ic 4, og 4, 784 px
    ((1, 32, 28, 28), 3, 1, 1, 4, 8),    # ic 8, og 8, 784 px
    ((1, 32, 56, 56), 3, 1, 1, 8, 4),    # ic 4, og 4, 3136 px
]


@pytest.mark.parametrize("geom", FLAT_GEOM_W196)
def test_dx_flat_nonpow2_plane_matches_block_and_f64(geom):
    """wave196: the flat tap dX covers non-pow2 planes and IC up to eight."""
    shape, k, s, p, g, ocg = geom
    wc = shape[1] // g

    def gx_of(dtype):
        x, wt, xa, wa = _build(shape, k, dtype, g, wc, ocg)
        xx = x.clone().requires_grad_(True)
        ww = wt.clone().requires_grad_(True)
        with flag_gems.use_gems():
            y = F.conv2d(xx, ww, None, stride=s, padding=p, groups=g)
            gx, _ = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
        return gx, xa, wa

    os.environ[KNOB_DXF] = "0"
    try:
        gx_block, xa, wa = gx_of(torch.float32)
    finally:
        del os.environ[KNOB_DXF]
    gx_flat, _, _ = gx_of(torch.float32)
    n, c, h, w = shape
    oh = h + 2 * p - k + 1
    dxr, _ = _bwd_oracle(xa, wa, np.ones((n, g * ocg, oh, oh)), s, p, 1)
    assert _rel(gx_flat.float().numpy(), gx_block.float().numpy()) < 2e-5
    assert _rel(gx_flat.float().numpy(), dxr) < 2e-5


@pytest.mark.parametrize("geom", FLAT_GEOM_W196)
def test_dx_flat_nonpow2_plane_16bit(geom):
    """wave196: a 16-bit dY on a non-pow2 plane keeps a 16-bit halo plane."""
    shape, k, s, p, g, ocg = geom
    wc = shape[1] // g

    def gx_of():
        x, wt, xa, wa = _build(shape, k, torch.float16, g, wc, ocg)
        xx = x.clone().requires_grad_(True)
        ww = wt.clone().requires_grad_(True)
        with flag_gems.use_gems():
            y = F.conv2d(xx, ww, None, stride=s, padding=p, groups=g)
            gx, _ = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
        return gx, xa, wa

    os.environ[KNOB_DXF16] = "0"
    try:
        gx_block, xa, wa = gx_of()
    finally:
        del os.environ[KNOB_DXF16]
    gx_flat, _, _ = gx_of()
    n, c, h, w = shape
    oh = h + 2 * p - k + 1
    dxr, _ = _bwd_oracle(xa, wa, np.ones((n, g * ocg, oh, oh)), s, p, 1)
    # a 1-ulp f32 difference in the accumulate order flips one f16 rounding
    # boundary, which is a whole f16 ulp at the peak (4.9e-4 at magnitude 1)
    assert _rel(gx_flat.float().numpy(), gx_block.float().numpy()) < 2e-3
    assert _rel(gx_flat.float().numpy(), dxr) < 4e-3


@pytest.mark.parametrize("geom", FLAT_GEOM)
def test_dx_flat4_16bit_plane_matches_block_and_f64(geom):
    """wave195: a 16-bit dY keeps a 16-bit halo plane on the flat4 route.

    Every tap load widens to f32 in the kernel, so the arm is bitwise equal to
    the block kernel (which builds the same plane in f32); the oracle only
    sees the f16 operand rounding.  bf16 takes the same kernel (probe-verified
    bitwise), but the public bf16 forward aborts in spine-opt at these cells
    already at HEAD, so it cannot be reached through F.conv2d here.
    """
    shape, k, s, p, g, ocg = geom
    wc = shape[1] // g
    x, wt, xa, wa = _build(shape, k, torch.float16, g, wc, ocg)

    def gx_of():
        xx = x.clone().requires_grad_(True)
        ww = wt.clone().requires_grad_(True)
        with flag_gems.use_gems():
            y = F.conv2d(xx, ww, None, stride=s, padding=p, groups=g)
            gx, _ = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
        return gx

    os.environ[KNOB_DXF16] = "0"
    try:
        gx_block = gx_of()
    finally:
        del os.environ[KNOB_DXF16]
    gx_flat = gx_of()
    assert torch.equal(gx_flat, gx_block)
    n, c, h, w = shape
    oh = h + 2 * p - k + 1
    dxr, _ = _bwd_oracle(xa, wa, np.ones((n, g * ocg, oh, oh)), s, p, 1)
    assert _rel(gx_flat.float().numpy(), dxr) < 4e-3


@pytest.mark.parametrize("geom", GEOM)
def test_group_dw_batch_is_bitwise(geom):
    """wave187: one bmm over (sample, group) is the group loop reordered."""
    shape, k, s, p, d, g, ocg = geom
    wc = shape[1] // g
    x, wt, _, _ = _build(shape, k, torch.float32, g, wc, ocg)

    def wgrad():
        xx = x.clone().requires_grad_(True)
        ww = wt.clone().requires_grad_(True)
        with flag_gems.use_gems():
            y = F.conv2d(xx, ww, None, stride=s, padding=p, dilation=d,
                         groups=g)
            _, gw = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
        return y.detach(), gw

    os.environ[KNOB_WBATCH] = "0"
    try:
        y0, gw0 = wgrad()
    finally:
        del os.environ[KNOB_WBATCH]
    y1, gw1 = wgrad()
    assert torch.equal(y1, y0)
    assert torch.equal(gw1, gw0)


def test_group_cg8_forward_takes_dense_route():
    """CG == 8 forward: the dense block-diagonal rewrite agrees with the
    grouped phase kernel it replaced."""
    x = torch.randn((2, 16, 8, 8))
    wt = torch.randn((16, 8, 3, 3))
    with flag_gems.use_gems():
        y1 = F.conv2d(x, wt, None, padding=1, groups=2)
        os.environ[KNOB_DENSEG] = "0"
        try:
            y0 = F.conv2d(x, wt, None, padding=1, groups=2)
        finally:
            del os.environ[KNOB_DENSEG]
    assert (y1 - y0).abs().max().item() < 2e-5


def test_group_edit_does_not_claim_depthwise(monkeypatch):
    """out_c == 1 (depthwise) keeps its wave184 kernels."""
    fb = importlib.import_module("flag_gems.ops.conv2d")
    calls = []
    orig = fb._conv2d_input_grad_fold

    def spy(*a, **k):
        calls.append(1)
        return orig(*a, **k)

    monkeypatch.setattr(fb, "_conv2d_input_grad_fold", spy)
    x = torch.randn((2, 8, 6, 6)).requires_grad_(True)
    wt = torch.randn((8, 1, 3, 3)).requires_grad_(True)
    with flag_gems.use_gems():
        y = F.conv2d(x, wt, None, padding=1, groups=8)
        torch.autograd.grad(y, (x, wt), torch.ones_like(y))
    assert calls


@pytest.mark.parametrize("geom", [GEOM[0], GEOM[1], GEOM[3], GEOM[6]])
def test_group_dw_flat_taps_matches_f64_and_fold(geom):
    """wave192/193: flat 1-D tap dW (3x3 and 5x5) agrees with unfold and f64."""
    shape, k, s, p, d, g, ocg = geom
    wc = shape[1] // g
    x, wt, xa, wa = _build(shape, k, torch.float32, g, wc, ocg)

    def gw_of():
        xx = x.clone().requires_grad_(True)
        ww = wt.clone().requires_grad_(True)
        with flag_gems.use_gems():
            y = F.conv2d(xx, ww, None, stride=s, padding=p, dilation=d,
                         groups=g)
            _, gw = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
        return gw

    os.environ[KNOB_WFLAT] = "0"
    try:
        gw_old = gw_of()
    finally:
        del os.environ[KNOB_WFLAT]
    gw_new = gw_of()
    n, c, h, w = shape
    oh = h + 2 * p - k + 1
    _, dwr = _bwd_oracle(xa, wa, np.ones((n, g * ocg, oh, oh)), s, p, d)
    assert _rel(gw_new.float().numpy(), dwr) < 2e-5
    assert _rel(gw_new.float().numpy(), gw_old.float().numpy()) < 2e-5


def test_group_dw_flat_knob_off_is_bitwise_out_of_gate():
    """Stride 2 / dilation stay on the unfold path, bitwise either way.

    wave205 admits pad 0 through the flat dW gate, so the former pad-0 cell is
    out of gate only when it also carries a dilation.
    """
    cells = [
        ((2, 8, 8, 8), 5, 2, 2, 1, 2, 2),
        ((2, 8, 8, 8), 3, 1, 0, 2, 2, 2),
        ((2, 8, 9, 7), 3, 2, 1, 1, 4, 2),
    ]
    for shape, k, s, p, d, g, ocg in cells:
        wc = shape[1] // g
        x, wt, _, _ = _build(shape, k, torch.float32, g, wc, ocg)

        def gw_of():
            xx = x.clone().requires_grad_(True)
            ww = wt.clone().requires_grad_(True)
            with flag_gems.use_gems():
                y = F.conv2d(xx, ww, None, stride=s, padding=p,
                             dilation=d, groups=g)
                _, gw = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
            return gw

        os.environ[KNOB_WFLAT] = "0"
        try:
            a = gw_of()
        finally:
            del os.environ[KNOB_WFLAT]
        b = gw_of()
        assert torch.equal(a, b), (shape, k, s, p)


@pytest.mark.parametrize("shape,k,g,ocg", [
    ((2, 6, 9, 7), 3, 2, 2),     # og 2, IW 7: OT=2 core, non-power-of-two rows
    ((2, 12, 8, 8), 3, 3, 4),    # og 4 with three groups: OT=4 core
    ((2, 6, 8, 8), 3, 3, 2),     # og 2 with three groups
    ((2, 6, 8, 8), 3, 2, 3),     # og 3: untiled core
    ((2, 4, 9, 7), 5, 2, 2),     # 5x5, IW 7
])
def test_group_dw_flat_output_channel_tiles(shape, k, g, ocg):
    """wave193: the OT=4 / OT=2 / untiled picks and the div-free copy all agree.

    The 3x3 core now folds four (or two) output channels into one program so
    the nine x taps are read once per group instead of once per output
    channel; the plane copy lost its per-lane division.  Both are layout
    preserving, so every cell must still match the unfold path and the f64
    oracle.
    """
    wc = shape[1] // g
    s, p, d = 1, (k - 1) // 2, 1
    x, wt, xa, wa = _build(shape, k, torch.float32, g, wc, ocg)

    def gw_of():
        xx = x.clone().requires_grad_(True)
        ww = wt.clone().requires_grad_(True)
        with flag_gems.use_gems():
            y = F.conv2d(xx, ww, None, stride=s, padding=p, dilation=d,
                         groups=g)
            _, gw = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
        return gw

    os.environ[KNOB_WFLAT] = "0"
    try:
        gw_old = gw_of()
    finally:
        del os.environ[KNOB_WFLAT]
    gw_new = gw_of()
    n, c, h, w = shape
    oh, ow = h + 2 * p - k + 1, w + 2 * p - k + 1
    _, dwr = _bwd_oracle(xa, wa, np.ones((n, g * ocg, oh, ow)), s, p, d)
    assert _rel(gw_new.float().numpy(), dwr) < 2e-5
    assert _rel(gw_new.float().numpy(), gw_old.float().numpy()) < 2e-5


# wave209: the flat dW kernels' chunk is a lane count, not part of the plane
# layout: f32 planes run 64 lanes (the 25-accumulator core spills at 256, the
# 3x3 cores gain 1-16%), 16-bit planes run 128 (64 loses 2x there).  The knob
# pins one value so both sides of the choice are checked on the same cell.
@pytest.mark.parametrize("shape,kh,kw,ph,pw,g,ocg", [
    ((2, 8, 18, 18), 3, 3, 0, 0, 2, 4),   # pad 0, OT=4 core
    ((2, 8, 16, 16), 3, 3, 0, 0, 4, 2),   # pad 0, ic 2, og 2
    ((2, 8, 20, 20), 5, 5, 0, 0, 2, 2),   # pad 0, 25-tap core
    ((2, 8, 24, 24), 5, 5, 1, 1, 2, 2),   # pad 1, 25-tap core
])
def test_group_dw_flat_chunk_ab_matches_f64(shape, kh, kw, ph, pw, g, ocg):
    """wave209: chunk 64 and 128 both match the f64 oracle.

    The chunk splits the plane loop, so the two settings have different
    per-tap reduction orders and are compared at the f32 summation
    tolerance (the oracle bound the rest of the dW tests use), with a
    tighter bound between the two chunk settings themselves.
    """
    wc = shape[1] // g
    x, wt, xa, wa = _build2(shape, kh, kw, torch.float32, g, wc, ocg)
    n, c, h, w = shape
    oh, ow = h + 2 * ph - kh + 1, w + 2 * pw - kw + 1

    def gw_of():
        xx = x.clone().requires_grad_(True)
        ww = wt.clone().requires_grad_(True)
        with flag_gems.use_gems():
            y = F.conv2d(xx, ww, None, padding=(ph, pw), groups=g)
            _, gw = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
        return gw

    res = {}
    for chunk in ("64", "128"):
        os.environ[KNOB_DWCH] = chunk
        try:
            res[chunk] = gw_of()
        finally:
            del os.environ[KNOB_DWCH]
    _, dwr = _bwd_oracle2(xa, wa, np.ones((n, g * ocg, oh, ow)), 1, 1,
                          ph, pw, 1, 1)
    assert _rel(res["64"].float().numpy(), dwr) < 2e-5
    assert _rel(res["128"].float().numpy(), dwr) < 2e-5
    assert _rel(res["64"].float().numpy(), res["128"].float().numpy()) < 3e-6


# wave194: the flat dW route carries 16-bit planes (f32 multiply and
# accumulators), and the half-precision step rides the f32 carrier with the
# backend cast at both boundaries instead of aten::to.

@pytest.mark.parametrize("geom", [GEOM[0], GEOM[1], GEOM[3], GEOM[6]])
@pytest.mark.parametrize("dtype,tol", [(torch.float16, 2e-3)])
def test_group_dw_flat_taps_16bit_matches_f64_and_fold(geom, dtype, tol):
    """wave194: f16 planes, f32 multiply and accumulate, f16 result.

    The plane copy stays exact (a conversion of the input), the products of
    two f16 values are exact in f32 (11 mantissa bits), so the only new error
    is the f32 summation order.  The tolerance is the dtype's rounding of the
    result, which dominates.  bf16 is not covered here: this wheel's bf16
    im2col forward aborts in spine-opt (wave65), so the unfold arm these
    shapes would compare against cannot even run; the flat route's bf16
    fallback (f32 planes) is measured in the wave194 report instead.
    """
    shape, k, s, p, d, g, ocg = geom
    wc = shape[1] // g
    x, wt, xa, wa = _build(shape, k, dtype, g, wc, ocg)

    def gw_of():
        xx = x.clone().requires_grad_(True)
        ww = wt.clone().requires_grad_(True)
        with flag_gems.use_gems():
            y = F.conv2d(xx, ww, None, stride=s, padding=p, dilation=d,
                         groups=g)
            _, gw = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
        return gw

    os.environ[KNOB_WFLAT] = "0"
    try:
        gw_old = gw_of()
    finally:
        del os.environ[KNOB_WFLAT]
    gw_new = gw_of()
    assert gw_new.dtype == dtype
    n, c, h, w = shape
    oh, ow = h + 2 * p - k + 1, w + 2 * p - k + 1
    _, dwr = _bwd_oracle(xa, wa, np.ones((n, g * ocg, oh, ow)), s, p, d)
    # _build keeps the oracle at the unquantised f32 values, so this includes
    # the input quantisation; the arm-to-arm check does not.
    assert _rel(gw_new.float().numpy(), dwr) < tol
    assert _rel(gw_new.float().numpy(), gw_old.float().numpy()) < tol


@pytest.mark.parametrize("k", [3, 5])
def test_group_step_16bit_matches_f32(k):
    """wave194: an f16 forward + backward matches the f32 cell of the same
    weights to within the f16 rounding of the outputs."""
    shape, g, ocg = (2, 32, 32, 32), 8, 4
    n, c, h, w = shape
    wc = c // g
    p = (k - 1) // 2
    x, wt, _, _ = _build(shape, k, torch.float16, g, wc, ocg)

    def grads(dtype):
        xx = x.to(dtype).clone().requires_grad_(True)
        ww = wt.to(dtype).clone().requires_grad_(True)
        with flag_gems.use_gems():
            y = F.conv2d(xx, ww, None, padding=p, groups=g)
            dy = torch.ones_like(y)
            gx, gw = torch.autograd.grad(y, (xx, ww), dy)
            return y, gx, gw

    y32, dx32, dw32 = grads(torch.float32)
    y16, dx16, dw16 = grads(torch.float16)
    assert _rel(y16.detach().float().numpy(),
                y32.detach().float().numpy()) < 2e-3
    assert _rel(dx16.detach().float().numpy(),
                dx32.detach().float().numpy()) < 2e-3
    assert _rel(dw16.detach().float().numpy(),
                dw32.detach().float().numpy()) < 2e-3


def test_f16_carrier_fast_cast_agrees_with_aten():
    """wave194: the backend cast at the carrier's boundaries must reproduce
    aten::to to within the f16 rounding of the result (one ulp at the peak).

    The old arm asks the tap kernel to store f16 directly; the new arm keeps
    the core in f32 and casts once, so a handful of elements may differ by one
    f16 ulp.  The relative bound below is that ulp at the output's peak.
    """
    shape, oc, g, k, p = (4, 32, 16, 16), 32, 8, 3, 1
    x = torch.randn(shape, dtype=torch.float16)
    wt = torch.randn((oc, shape[1] // g, k, k), dtype=torch.float16) * 0.25
    cf = importlib.import_module(
        "flag_gems.runtime.backend._spacemit.ops.conv2d_fast")
    n, c, h, w = shape
    assert cf.conv_fast_route_applies(
        n, c, h, w, oc, k, k, 1, 1, p, p, 1, 1, g,
        torch.float16, torch.float16, h, w) is True
    knob = "FLAGGEMS_SPACEMIT_CONV_CARRIER_FASTCAST"
    y = {}
    for arm in ("0", "1"):
        os.environ[knob] = arm
        try:
            with flag_gems.use_gems():
                y[arm] = F.conv2d(x, wt, None, padding=p, groups=g)
        finally:
            del os.environ[knob]
    assert y["1"].dtype is torch.float16
    ref = y["0"].float()
    assert _rel(y["1"].float().numpy(), ref.numpy()) < 1.5e-3


KNOB_WDIR = "FLAGGEMS_SPACEMIT_CONV_WGRAD_DIRECT"

# wave198 shapes: OT=4 and OT=2 cores, power-of-two and non-power-of-two
# planes, a batch above one, and the 16-bit plane of each core.  tol is the
# dtype's own agreement bound with the f64 oracle.
WDIRECT = [
    ((2, 8, 28, 28), 3, 2, 4, torch.float32, 2e-5),    # OT=4, 28 rows
    ((2, 12, 32, 32), 3, 3, 2, torch.float32, 2e-5),   # OT=2, three groups
    ((1, 16, 16, 16), 3, 4, 4, torch.float32, 2e-5),   # OT=4, 256 px (floor)
    ((3, 6, 29, 27), 3, 2, 4, torch.float32, 2e-5),    # OT=4, odd rows/cols
    ((2, 8, 32, 32), 3, 2, 4, torch.float16, 4e-3),    # f16 at 1024 px
    ((2, 8, 56, 56), 3, 2, 2, torch.float16, 4e-3),    # f16 OT=2
]


@pytest.mark.parametrize("shape,k,g,ocg,dt,tol", WDIRECT)
def test_group_dw_direct_matches_plane_and_f64(shape, k, g, ocg, dt, tol):
    """wave198: the tensor-direct dW agrees with the plane path and with f64.

    The two arms differ only in summation order and in which lanes the 0/1
    masks zero, so the bound is the plane path's own distance to the oracle.
    """
    wc = shape[1] // g
    x, wt, xa, wa = _build(shape, k, dt, g, wc, ocg)

    def gw_of():
        xx = x.clone().requires_grad_(True)
        ww = wt.clone().requires_grad_(True)
        with flag_gems.use_gems():
            y = F.conv2d(xx, ww, None, padding=1, groups=g)
            _, gw = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
        return gw

    cf = importlib.import_module(
        "flag_gems.runtime.backend._spacemit.ops.conv2d")
    assert cf.dw_direct_applies(ocg, shape[2], shape[3], k, k, 1, 1, dt)
    os.environ[KNOB_WDIR] = "0"
    try:
        gw_plane = gw_of()
    finally:
        del os.environ[KNOB_WDIR]
    gw_direct = gw_of()
    _, dwr = _bwd_oracle(xa, wa, np.ones((shape[0], g * ocg, shape[2],
                                          shape[3])), 1, 1, 1)
    assert _rel(gw_direct.float().numpy(), dwr) < tol
    assert _rel(gw_direct.float().numpy(),
                gw_plane.float().numpy()) < tol


def test_group_dw_direct_knob_off_is_bitwise_out_of_gate():
    """Odd og, 5x5, small planes and a 28x28 f16 plane stay on the plane path."""
    cells = [
        ((2, 6, 8, 8), 3, 2, 3, torch.float32, False),   # og 3: no OT=1 core
        ((2, 4, 8, 8), 5, 2, 2, torch.float32, False),   # 5x5
        ((2, 4, 8, 8), 3, 2, 2, torch.float32, False),   # 64 px: under the floor
        ((2, 8, 28, 28), 3, 2, 4, torch.float16, False),  # f16 under 1024 px
    ]
    cf = importlib.import_module(
        "flag_gems.runtime.backend._spacemit.ops.conv2d")
    for shape, k, g, ocg, dt, applies in cells:
        wc = shape[1] // g
        x, wt, _, _ = _build(shape, k, dt, g, wc, ocg)
        assert not cf.dw_direct_applies(ocg, shape[2], shape[3], k, k,
                                        (k - 1) // 2, (k - 1) // 2, dt)
        assert applies is False
        os.environ[KNOB_WDIR] = "0"
        try:
            with flag_gems.use_gems():
                xx = x.clone().requires_grad_(True)
                ww = wt.clone().requires_grad_(True)
                y = F.conv2d(xx, ww, None, padding=(k - 1) // 2, groups=g)
                _, a = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
        finally:
            del os.environ[KNOB_WDIR]
        with flag_gems.use_gems():
            xx = x.clone().requires_grad_(True)
            ww = wt.clone().requires_grad_(True)
            y = F.conv2d(xx, ww, None, padding=(k - 1) // 2, groups=g)
            _, b = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
        assert torch.equal(a[0], b[0]), (shape, k)
        assert torch.equal(a[1], b[1]), (shape, k)


@pytest.mark.parametrize("shape,g,ocg", [
    ((2, 8, 28, 28), 2, 4),
    ((2, 12, 32, 32), 3, 2),
    ((2, 8, 33, 28), 2, 8),     # og 8: two OT=4 tiles, odd rows
])
def test_group_dw_direct_reuses_the_workspace(shape, g, ocg):
    """Two calls in a row give the same gradient: the cached buffer keeps its
    guard regions zero and rewrites every plane."""
    wc = shape[1] // g
    x, wt, _, _ = _build(shape, 3, torch.float32, g, wc, ocg)
    with flag_gems.use_gems():
        xx = x.clone().requires_grad_(True)
        ww = wt.clone().requires_grad_(True)
        y = F.conv2d(xx, ww, None, padding=1, groups=g)
        _, a = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
        xx = x.clone().requires_grad_(True)
        ww = wt.clone().requires_grad_(True)
        y = F.conv2d(xx, ww, None, padding=1, groups=g)
        _, b = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
    assert torch.equal(a[1], b[1])


# wave199: the 25-tap direct dW.  Same table shape as WDIRECT above, with
# 5x5 / pad 2 and one odd-plane cell that leaves both dimensions unequal.
KNOB_WDIR5 = "FLAGGEMS_SPACEMIT_CONV_WGRAD_DIRECT5"

WDIRECT5 = [
    ((2, 8, 28, 28), 5, 2, 4, torch.float32, 2e-5),    # 784 px, 28 rows
    ((2, 12, 32, 32), 5, 3, 2, torch.float32, 2e-5),   # three groups, pow2
    ((1, 16, 20, 20), 5, 4, 4, torch.float32, 2e-5),   # 400 px (floor)
    ((3, 6, 29, 27), 5, 2, 4, torch.float32, 2e-5),    # odd rows/cols
    ((2, 9, 32, 32), 5, 3, 3, torch.float32, 2e-5),    # wave200: odd og, OT=1
    ((2, 8, 32, 32), 5, 2, 4, torch.float16, 4e-3),    # f16 at 1024 px
]


@pytest.mark.parametrize("shape,k,g,ocg,dt,tol", WDIRECT5)
def test_group_dw_direct5_matches_plane_and_f64(shape, k, g, ocg, dt, tol):
    """wave199: the 25-tap tensor-direct dW agrees with the plane path and
    with the f64 oracle; the arms differ only in summation order."""
    wc = shape[1] // g
    p = (k - 1) // 2
    x, wt, xa, wa = _build(shape, k, dt, g, wc, ocg)

    def gw_of():
        xx = x.clone().requires_grad_(True)
        ww = wt.clone().requires_grad_(True)
        with flag_gems.use_gems():
            y = F.conv2d(xx, ww, None, padding=p, groups=g)
            _, gw = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
        return gw

    cf = importlib.import_module(
        "flag_gems.runtime.backend._spacemit.ops.conv2d")
    assert cf.dw_direct5_applies(ocg, shape[2], shape[3], k, k, p, p, dt)
    os.environ[KNOB_WDIR5] = "0"
    try:
        gw_plane = gw_of()
    finally:
        del os.environ[KNOB_WDIR5]
    gw_direct = gw_of()
    _, dwr = _bwd_oracle(xa, wa, np.ones((shape[0], g * ocg, shape[2],
                                          shape[3])), 1, p, 1)
    assert _rel(gw_direct.float().numpy(), dwr) < tol
    assert _rel(gw_direct.float().numpy(),
                gw_plane.float().numpy()) < tol


def test_group_dw_direct5_gate_edges_stay_plane():
    """Below the 400 px floor, a 16-bit plane under 1024 px, and any k other
    than 5 keep the plane path."""
    cells = [
        ((2, 4, 16, 16), 5, torch.float32),    # 256 px
        ((2, 8, 28, 28), 5, torch.float16),    # f16 under 1024 px
        ((2, 8, 28, 28), 3, torch.float32),    # 3x3 is the other route
    ]
    cf = importlib.import_module(
        "flag_gems.runtime.backend._spacemit.ops.conv2d")
    for shape, k, dt in cells:
        g, ocg = 2, 4
        p = (k - 1) // 2
        assert not cf.dw_direct5_applies(ocg, shape[2], shape[3], k, k,
                                         p, p, dt)


# wave200: OT=2 on an f32 plane - the same 25 taps feed two output channels.
KNOB_WDIR5_OT = "FLAGGEMS_SPACEMIT_CONV_DW5_OT"


@pytest.mark.parametrize("shape,g,ocg,dt", [
    ((2, 16, 32, 32), 4, 4, torch.float32),    # even og: OT=2
    ((2, 6, 32, 32), 3, 2, torch.float32),     # og 2: one program per ic
    ((2, 8, 32, 32), 2, 4, torch.float16),     # 16-bit stays OT=1
])
def test_group_dw_direct5_ot2_bitwise(shape, g, ocg, dt):
    """wave200: OT=2 changes which dY planes a program reads, not the order
    of the per-tap accumulation, so the OT=1 and OT=2 arms must agree bit for
    bit.  A 16-bit plane stays on OT=1 and is therefore identical by
    construction."""
    wc = shape[1] // g
    x, wt, _, _ = _build(shape, 5, dt, g, wc, ocg)

    def gw_of():
        xx = x.clone().requires_grad_(True)
        ww = wt.clone().requires_grad_(True)
        with flag_gems.use_gems():
            y = F.conv2d(xx, ww, None, padding=2, groups=g)
            _, gw = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
        return gw

    os.environ[KNOB_WDIR5_OT] = "0"
    try:
        gw1 = gw_of()
    finally:
        del os.environ[KNOB_WDIR5_OT]
    gw2 = gw_of()
    assert torch.equal(gw1, gw2)


# wave201: dX taps read straight off ONE guarded flat copy of the whole dY
# stack instead of a per-plane halo.  CHUNK only splits the output plane, it
# never reorders a tap sum, so the guard route has to be bitwise equal to the
# halo route at every cell, including the ones where P % CHUNK != 0 and the
# last block restarts at P-CHUNK.
KNOB_DXG = "FLAGGEMS_SPACEMIT_CONV_DX_GUARD"

GUARD_GEOM = [
    # (shape, k, stride, padding, groups, out-per-group, dtype)
    ((1, 16, 28, 28), 3, 1, 1, 4, 4, torch.float32),   # 784 px, ic 4 og 4
    ((1, 32, 56, 56), 3, 1, 1, 8, 4, torch.float32),   # 3136 px, non-pow2
    ((2, 32, 32, 32), 3, 1, 1, 4, 8, torch.float32),   # ic 8, pow2 plane
    ((1, 32, 28, 28), 5, 1, 2, 4, 8, torch.float32),   # 5x5 taps, 784 px
    ((1, 16, 32, 32), 7, 1, 3, 4, 4, torch.float32),   # 7x7 taps
    ((1, 16, 29, 27), 3, 1, 1, 4, 4, torch.float32),   # odd plane, clamp
    ((1, 16, 28, 28), 3, 1, 1, 4, 4, torch.float16),   # 16-bit plane
    ((1, 32, 56, 56), 3, 1, 1, 8, 4, torch.float16),   # 16-bit, non-pow2
]


@pytest.mark.parametrize("shape,k,s,p,g,ocg,dt", GUARD_GEOM)
def test_dx_guard_matches_halo_bitwise(shape, k, s, p, g, ocg, dt):
    """wave201: the guarded flat copy and the halo plane agree bit for bit."""
    wc = shape[1] // g

    def gx_of():
        x, wt, xa, wa = _build(shape, k, dt, g, wc, ocg)
        xx = x.clone().requires_grad_(True)
        ww = wt.clone().requires_grad_(True)
        with flag_gems.use_gems():
            y = F.conv2d(xx, ww, None, stride=s, padding=p, groups=g)
            gx, _ = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
        return gx, xa, wa

    os.environ[KNOB_DXG] = "0"
    try:
        gx_halo, xa, wa = gx_of()
    finally:
        del os.environ[KNOB_DXG]
    gx_guard, _, _ = gx_of()
    n, c, h, w = shape
    oh = (h + 2 * p - k) // s + 1
    ow = (w + 2 * p - k) // s + 1
    dxr, _ = _bwd_oracle(xa, wa, np.ones((n, g * ocg, oh, ow)), s, p, 1)
    tol = 4e-3 if dt is torch.float16 else 2e-5
    assert torch.equal(gx_halo, gx_guard)
    assert _rel(gx_guard.float().numpy(), dxr) < tol


def test_dx_guard_chunk_cap():
    """wave201: the route never asks for a 2048-lane block.

    That variant (four 2048-lane accumulators, 32 KB) miscomputes its first
    block on its first execution in a process that has already run the
    autograd pass (56x56 rows 0..19 off by a constant per channel, the same
    call re-run exact); a 1024 block never did it and costs 5-7%.
    """
    cf = importlib.import_module(
        "flag_gems.runtime.backend._spacemit.ops.conv2d")
    for px in (256, 576, 784, 900, 1024, 1156, 2025, 2304, 3136, 4096):
        assert cf._dx_guard_chunk(px) <= 1024
    assert cf._dx_guard_chunk(1024) == 512
    assert cf._dx_guard_chunk(1156) == 1024
    assert cf._dx_guard_chunk(4096) == 1024


def test_dx_guard_buffer_reused_and_zero_guarded():
    """wave201: the stack is cached per shape, with both guards still zero."""
    cf = importlib.import_module(
        "flag_gems.runtime.backend._spacemit.ops.conv2d")
    cf._DX_GUARD_BUFS.clear()
    b1 = cf._dx_guard_buffer("cpu", torch.float32, 4096, 64)
    b2 = cf._dx_guard_buffer("cpu", torch.float32, 4096, 64)
    assert b1 is b2
    assert b1.numel() == 2 * 64 + 4096
    assert float(b1[:64].abs().sum()) == 0.0
    assert float(b1[-64:].abs().sum()) == 0.0
    other = cf._dx_guard_buffer("cpu", torch.float16, 4096, 64)
    assert other is not b1 and other.dtype is torch.float16
    cf._DX_GUARD_BUFS.clear()


KNOB_DWP = "FLAGGEMS_SPACEMIT_CONV_DW_PLANE"

# pad 0 exercises the flat per-plane copy, an odd og keeps pad 1 off the direct
# route so the 2-D tile copy and the rounded stride are what runs there.
PLANE_GEOM = [
    ((2, 8, 18, 18), 3, 0, 2),
    ((2, 8, 18, 18), 3, 1, 3),
    ((2, 8, 16, 16), 5, 0, 2),
    ((2, 8, 16, 16), 5, 2, 2),
    ((2, 8, 12, 12), 3, 0, 4),
]


@pytest.mark.parametrize("shape,k,p,ocg", PLANE_GEOM)
@pytest.mark.parametrize("dt", [torch.float32, torch.float16])
def test_group_dw_plane_plumbing_is_bitwise(shape, k, p, ocg, dt):
    """wave206: the copy plumbing is layout preserving, so it is bitwise.

    The channel stride rounding, the 64-row copy tiles, the flat pad-0 copy
    and the cached planes all keep the same numbers on every tap, so dW must
    equal the wave205 route exactly, not just within a tolerance.
    """
    wc = shape[1] // 2
    x, wt, _, _ = _build(shape, k, dt, 2, wc, ocg)

    def gw_of():
        xx = x.clone().requires_grad_(True)
        ww = wt.clone().requires_grad_(True)
        with flag_gems.use_gems():
            y = F.conv2d(xx, ww, None, padding=p, groups=2)
            _, gw = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
        return gw

    os.environ[KNOB_DWP] = "0"
    try:
        gw_old = gw_of()
    finally:
        del os.environ[KNOB_DWP]
    gw_new = gw_of()
    assert torch.equal(gw_new, gw_old), (shape, k, p, dt)


@pytest.mark.parametrize("shape,k,p,ocg", PLANE_GEOM)
def test_group_dw_plane_workspace_reused(shape, k, p, ocg):
    """wave206: one cached plane pair per layout, guards still zero, same dW."""
    cf = importlib.import_module(
        "flag_gems.runtime.backend._spacemit.ops.conv2d")
    wc = shape[1] // 2
    x, wt, _, _ = _build(shape, k, torch.float32, 2, wc, ocg)

    def gw_of():
        xx = x.clone().requires_grad_(True)
        ww = wt.clone().requires_grad_(True)
        with flag_gems.use_gems():
            y = F.conv2d(xx, ww, None, padding=p, groups=2)
            _, gw = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
        return gw

    cf._DW_PLANES.clear()
    gw1 = gw_of()
    assert len(cf._DW_PLANES) == 1
    xp, dyp = next(iter(cf._DW_PLANES.values()))
    gw2 = gw_of()
    assert len(cf._DW_PLANES) == 1
    xp2, dyp2 = next(iter(cf._DW_PLANES.values()))
    assert xp is xp2 and dyp is dyp2
    assert torch.equal(gw1, gw2)
    # the row guard above the input and the slack after the last chunk are
    # never written, so they must still be zero after two calls
    w2 = shape[3] + 2 * p
    assert float(xp[:, :(k - 1 + p) * w2].abs().sum()) == 0.0
    assert float(xp[:, -32:].abs().sum()) == 0.0
    assert float(dyp[:, -32:].abs().sum()) == 0.0
    assert xp.shape[1] % 32 == 0
    cf._DW_PLANES.clear()


# wave207: the tap kernel loads before its mask multiplies the value to zero,
# so every lane consumes whatever the guard holds (0 * NaN is NaN).  The guard
# therefore has to span the whole offset range at both ends of the plane
# stack; pad 0 has the largest head and no tail, which wave205 introduced.
@pytest.mark.parametrize("kh,kw", [(3, 3), (5, 5), (3, 5), (5, 3), (7, 7)])
@pytest.mark.parametrize("iw", [8, 20, 56])
def test_dx_guard_span_covers_both_ends(kh, kw, iw):
    cf = importlib.import_module(
        "flag_gems.runtime.backend._spacemit.ops.conv2d")
    for ph in range(kh // 2 + 1):
        for pw in range(kw // 2 + 1):
            span = cf.dx_guard_span(ph, pw, iw, kh, kw)
            head = (kh - 1 - ph) * iw + (kw - 1 - pw)
            tail = ph * iw + pw
            assert span % 64 == 0
            assert span >= head and span >= tail
            assert max(head, tail) == 0 or span - max(head, tail) < 64


def test_dx_guard_lanes_consume_the_guard():
    """A poisoned guard reaches dX, so it must be zero and wide enough.

    Called straight, not through conv2d, so the guard is under the test's
    control.  The pad-0 k5 cell is the one whose head span (84 elements at
    IW 20) the wave205 guard of 0 did not cover at all.
    """
    cf = importlib.import_module(
        "flag_gems.runtime.backend._spacemit.ops.conv2d")
    from flag_gems.runtime import torch_device_fn

    torch.manual_seed(0)
    kh = kw = 5
    ih = iw = 20
    oh = ow = 16
    g, og, ic, n = 2, 2, 4, 2
    p = ih * iw
    npl = n * g * og
    span = cf.dx_guard_span(0, 0, iw, kh, kw)
    assert span == 128
    w = torch.randn(g * og, ic, kh, kw, dtype=torch.float16) * 0.25
    dy = torch.randn(npl, oh, ow, dtype=torch.float16)

    def run(guard_fill):
        buf = torch.zeros(2 * span + npl * p, dtype=torch.float16)
        for pl in range(npl):
            off = span + pl * p
            buf[off:off + oh * iw].view(oh, iw)[:, :ow] = dy[pl]
        if guard_fill is not None:
            buf[:span] = guard_fill
            buf[span + npl * p:] = guard_fill
        dx = torch.empty((n, g * ic, ih, iw), dtype=torch.float32)
        chunk = min(cf._dx_guard_chunk(p), 1 << (p.bit_length() - 1))
        with torch_device_fn.device("cpu"):
            cf._dx_guard_kernel[(n * g, (p + chunk - 1) // chunk)](
                buf, w, dx, G=g, OG=og, IC=ic, P=p, IW=iw, IH=ih, PH=0, PW=0,
                KH=kh, KW=kw, CHUNK=chunk, POW2W=False, GUARD=span,
                num_warps=2)
        return dx

    poisoned = run(float("nan"))
    assert int(torch.isnan(poisoned).sum()) > 0
    dx = run(0.0)
    assert int(torch.isnan(dx).sum()) == 0
    xa = np.zeros((n, g * ic, ih, iw), np.float64)
    dyn = dy.double().numpy().reshape(n, g * og, oh, ow)
    dxr, _ = _bwd_oracle2(xa, w.double().numpy(), dyn,
                          1, 1, 0, 0, 1, 1)
    assert _rel(dx.numpy(), dxr) < 1e-2


@pytest.mark.parametrize("geom", [GEOM_PAD0[1], GEOM_PAD0[4]])
def test_group_bwd_pad0_f16_repeats_are_bitwise(geom):
    """wave207: the pad-0 f16 cells were reading outside the guard stack."""
    shape, kh, kw, ph, pw, g, ocg = geom
    wc = shape[1] // g
    x, wt, _, _ = _build2(shape, kh, kw, torch.float16, g, wc, ocg)
    outs = []
    for _ in range(4):
        xx = x.clone().requires_grad_(True)
        ww = wt.clone().requires_grad_(True)
        with flag_gems.use_gems():
            y = F.conv2d(xx, ww, None, padding=(ph, pw), groups=g)
            gx, gw = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
        assert int(torch.isnan(gx).sum()) == 0
        outs.append((gx, gw))
    for gx, gw in outs[1:]:
        assert torch.equal(gx, outs[0][0])
        assert torch.equal(gw, outs[0][1])


# wave208: the non-square cells still on the unfold path.  A 3x5 is a 5x5 with
# one zero row above and below and the row pad one larger, so the square
# kernels run on the padded geometry and the real 15 taps slice back out.
GEOM_NS = [
    ((2, 8, 18, 20), 3, 5, 1, 2, 2, 2),
    ((2, 8, 20, 18), 5, 3, 2, 1, 2, 2),
    ((2, 8, 18, 20), 3, 5, 0, 0, 2, 2),     # pad 0 in both axes
    ((2, 8, 20, 18), 5, 3, 2, 0, 2, 2),     # one axis centred, one at 0
    ((2, 8, 18, 18), 3, 5, 0, 2, 2, 4),     # og 4, uneven pads
]


@pytest.mark.parametrize("geom", GEOM_NS)
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 3e-5),
                                       (torch.float16, 5e-3)])
def test_group_bwd_nonsquare_dw_matches_f64(geom, dtype, tol):
    """wave208: dX and dW of a 3x5 / 5x3 kernel against the f64 oracle."""
    shape, kh, kw, ph, pw, g, ocg = geom
    wc = shape[1] // g
    x, wt, xa, wa = _build2(shape, kh, kw, dtype, g, wc, ocg)
    xx = x.clone().requires_grad_(True)
    ww = wt.clone().requires_grad_(True)
    with flag_gems.use_gems():
        y = F.conv2d(xx, ww, None, padding=(ph, pw), groups=g)
        gx, gw = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
    dxr, dwr = _bwd_oracle2(xa, wa, np.ones(tuple(y.shape)), 1, 1, ph, pw,
                            1, 1)
    assert int(torch.isnan(gw).sum()) == 0
    assert _rel(gx.float().numpy(), dxr) < tol
    assert _rel(gw.float().numpy(), dwr) < tol


@pytest.mark.parametrize("geom", GEOM_NS[:4])
def test_group_bwd_nonsquare_dw_routes_agree(geom):
    """The padded-square route and the unfold path differ only by tap order."""
    shape, kh, kw, ph, pw, g, ocg = geom
    wc = shape[1] // g
    x, wt, _, _ = _build2(shape, kh, kw, torch.float32, g, wc, ocg)

    def gw(flat):
        os.environ[KNOB_WFLAT] = "1" if flat else "0"
        xx = x.clone().requires_grad_(True)
        ww = wt.clone().requires_grad_(True)
        with flag_gems.use_gems():
            y = F.conv2d(xx, ww, None, padding=(ph, pw), groups=g)
            _, g_ = torch.autograd.grad(y, (xx, ww), torch.ones_like(y))
        del os.environ[KNOB_WFLAT]
        return g_

    a = gw(True)
    b = gw(False)
    scale = b.abs().max().item() or 1.0
    assert (a - b).abs().max().item() / scale < 1e-6
