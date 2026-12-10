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
"""The grouped-conv forward tap route (wave189).

Thin grouped 3x3 stride-1 convs used to run through the dense block-diagonal
rewrite (``dense_g_applies``): groups x the MACs of the real convolution and a
tap kernel that streams the whole C channel axis per tap.  The new route
(``_spacemit/ops/conv2d.py: fwd_group_tap``) runs one program per
(sample, group, row block), loads the zero-padded input plane once per IC
channel per tap, and broadcasts over the group's output rows.

Measured interleaved A/B, ms (dense -> tap): (8,64,32,32) g16 oc64 34.7 ->
15.8, (8,64,56,56) 84.9 -> 55.3, (8,128,28,28) g16 oc128 171.5 -> 62.7,
(8,32,32,32) g16 oc64 25.9 -> 7.2, (8,64,32,32) g8 oc16 91.9 -> 33.1,
(8,128,32,32) g16 oc128 187.6 -> 66.9.  Regression guard: pad 2, CG 4 / OG
16 and OG > 8 stay on the old route (0.57-1.00x).  wave203 lifted the cg/og
bands for same-size cells (pad == (k-1)/2, og <= 8): the flat kernel won
3.3-35x on every cell tried, so those bands only constrain the padded-plane
kernel now.

The oracle is a numpy float64 grouped convolution, because this backend has no
f64 conv2d and its CPU reference path is unusably slow.
"""

import importlib
import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import flag_gems

conv_mod = importlib.import_module("flag_gems.ops.conv2d")
fast_mod = importlib.import_module(
    "flag_gems.runtime.backend._spacemit.ops.conv2d_fast")

pytestmark = pytest.mark.skipif(
    getattr(flag_gems, "vendor_name", "spacemit") != "spacemit",
    reason="the grouped-conv tap route is a spacemit-backend op",
)

KNOB = "FLAGGEMS_SPACEMIT_CONV_GTAP"
# wave204: the generic-geometry flat tap (pad below the centre, non-square k,
# og 9..16 in two passes)
KNOB_GFG = "FLAGGEMS_SPACEMIT_CONV_GFG"


def _oracle(x, w, b, p, pw=None):
    """f64 grouped forward, one einsum per (group, tap).

    wave204: pw defaults to p; non-square kernels pass both.
    """
    pw = p if pw is None else pw
    xn = x.double().numpy()
    wn = w.double().numpy()
    n, c, h, ww = xn.shape
    oc, cg, kh, kw = wn.shape
    groups = c // cg
    og = oc // groups
    oh = h + 2 * p - kh + 1
    ow = ww + 2 * pw - kw + 1
    xp = np.pad(xn, ((0, 0), (0, 0), (p, p), (pw, pw)))
    y = np.zeros((n, oc, oh, ow))
    for gi in range(groups):
        xs = xp[:, gi * cg:(gi + 1) * cg]
        ws = wn[gi * og:(gi + 1) * og]
        for i in range(kh):
            for j in range(kw):
                sl = xs[:, :, i:i + oh, j:j + ow]
                y[:, gi * og:(gi + 1) * og] += np.einsum(
                    "nchw,oc->nohw", sl, ws[:, :, i, j], optimize=True)
    if b is not None:
        y += b.double().numpy()[None, :, None, None]
    return torch.from_numpy(y)


def _rel(got, want):
    d = (got.float() - want.float()).abs().max().item()
    s = want.float().abs().max().item()
    return d / s if s > 0 else d


def _gate(n, c, oc, oh, ow, groups, p=1, k=3, s=1, dtype=torch.float32,
          kw=None, pw=None):
    """wave204: kw/pw default to k/p (square kernel, same pad both axes)."""
    kw = k if kw is None else kw
    pw = p if pw is None else pw
    return fast_mod.group_tap_applies(
        n, c, oc, oh, ow, k, kw, s, s, p, pw, 1, 1, groups, dtype, dtype)


def test_gate_boundaries():
    # measured wins
    assert _gate(8, 64, 64, 32, 32, 16)
    assert _gate(8, 64, 64, 56, 56, 16)
    assert _gate(8, 128, 128, 28, 28, 16)
    assert _gate(8, 32, 64, 32, 32, 16)      # CG 2
    assert _gate(8, 64, 32, 32, 32, 8)       # CG 8 / OG 4
    assert _gate(8, 96, 96, 28, 28, 12)      # CG 8 / OG 8 with c >= 96
    assert _gate(8, 128, 128, 32, 32, 16)    # CG 8 / OG 8, c=128
    assert _gate(8, 64, 64, 32, 32, 16, p=0)
    # wave196: CG 2..6 at OG 2..4 and CG 16 at OG 4 - the band the public
    # gate used to send to the im2col fallback (41 ms at 32x32, 168-172 at
    # 64x64) against 1.2-13.6 ms here.
    assert _gate(8, 64, 32, 32, 32, 16)      # CG 4 / OG 2: 42 -> 3.9 ms
    assert _gate(2, 32, 16, 64, 64, 8)       # CG 4 / OG 2: 170 -> 4.6 ms
    assert _gate(2, 16, 16, 64, 64, 8)       # CG 2 / OG 2: 168 -> 2.2 ms
    assert _gate(2, 24, 16, 64, 64, 8)       # CG 3 / OG 2: 169 -> 3.2 ms
    assert _gate(2, 64, 16, 32, 32, 8)       # CG 8 / OG 2
    assert _gate(1, 16, 8, 16, 16, 4)        # 72k MACs, the new floor: 3.1 -> 0.7

    # wave203: same-size cells skip the wave189 cg/og bands (they now run the
    # flat kernel, which measured 3.3-35x against what those bands fall back
    # to); only the padded-plane route keeps them.
    assert _gate(8, 64, 64, 32, 32, 8)             # cg8 og8 c=64: 35.1 -> 5.0
    assert _gate(8, 64, 64, 16, 16, 8)             # 16x16: 8.6 -> 2.6
    assert _gate(2, 36, 36, 56, 56, 6)             # cg6 og6 k3: 73.1 -> 2.4
    assert _gate(2, 36, 36, 56, 56, 6, k=5, p=2)   # cg6 og6 k5: 146 -> 5.4
    assert _gate(2, 64, 64, 56, 56, 8, k=7, p=3)   # k7 same band
    assert _gate(2, 256, 128, 28, 28, 16)          # cg16 og8: 45.9 -> 4.3

    # measured losses / outside the band
    assert not _gate(8, 64, 64, 32, 32, 16, p=2)   # pad above the centre
    # wave204: the flat kernel indexes the input plane and drops the extra
    # rows/cols at the store, so pad below the centre, non-square kernels, and
    # OG 9..16 (two 8-accumulator passes) are all in: og16 56x56 43.4 -> 18.1,
    # og12 32x32 20.4 -> 4.2, og16 28x28 14.8 -> 4.3.
    assert _gate(8, 64, 256, 32, 32, 16)           # OG 16, two passes
    assert _gate(8, 64, 128, 56, 56, 8)            # og 16 two passes
    assert not _gate(8, 64, 64, 14, 14, 16)        # below the pixel floor
    # wave213: the same cell in f16 is now admitted - the flat kernels keep the
    # 16-bit plane and widen on load, bit-identical to the old carrier route.
    assert _gate(8, 64, 64, 32, 32, 16, dtype=torch.float16)
    assert _gate(8, 64, 64, 32, 32, 16, dtype=torch.bfloat16)
    # wave203: CG 16 at OG 3/5/7 wins on the flat kernel too (32x32 og3
    # 6.8 -> 0.8, 64x64 13.5 -> 1.4, og5/og7 11.7/12.0 -> 1.7/1.9)
    assert _gate(8, 32, 8, 32, 32, 2)              # CG 16 / OG 4
    assert _gate(2, 32, 6, 32, 32, 2)              # CG 16 / OG 3
    # kernel size and stride classes the kernel does not serve
    assert not _gate(8, 64, 64, 32, 32, 16, k=5, p=3)   # pad above centre
    assert not _gate(8, 64, 64, 32, 32, 16, s=2)
    # wave197: 5x5 / 7x7 same-size groups (measured 4-110x on the flat tap
    # kernel), OG 2..8 only
    assert _gate(8, 64, 64, 32, 32, 16, k=5, p=2)
    assert _gate(2, 96, 96, 64, 64, 12, k=5, p=2)
    assert _gate(2, 64, 64, 64, 64, 16, k=7, p=3)
    assert _gate(8, 64, 256, 32, 32, 16, k=5, p=2)      # OG 16, two passes
    assert _gate(8, 64, 64, 32, 32, 16, k=5, p=1)       # pad below centre
    assert not _gate(8, 64, 64, 32, 32, 16, k=4, p=1)    # even kernels never
    # wave204: non-square kernels and every pad from 0 to the centre
    assert _gate(8, 64, 64, 34, 34, 16, k=3, kw=5, p=1, pw=2)
    assert _gate(2, 64, 32, 28, 28, 16, k=5, kw=3, p=2, pw=1)
    assert _gate(4, 64, 32, 32, 32, 8, k=3, kw=7, p=1, pw=3)
    assert _gate(8, 64, 64, 32, 32, 16, k=3, p=0)        # pad 0
    assert _gate(4, 64, 64, 34, 34, 16, k=5, p=0)        # k5 pad 0
    assert not _gate(8, 64, 64, 32, 32, 16, k=3, kw=5, p=2, pw=3)
    # OG 18 is beyond the two-pass band
    assert not _gate(2, 128, 144, 32, 32, 8)


@pytest.mark.parametrize("shape,oc,groups,p,bias", [
    ((4, 32, 16, 16), 32, 8, 1, False),
    ((4, 64, 16, 16), 64, 16, 1, True),
    ((2, 32, 32, 32), 64, 16, 1, False),
    ((2, 32, 32, 32), 64, 16, 0, True),
    ((2, 96, 28, 28), 96, 12, 1, False),
    ((4, 64, 16, 16), 32, 8, 1, False),
    # wave203: the band the cg/og rules used to exclude now runs the flat
    # kernel; these four cover cg8 og8, cg6 og6, cg16 og3 and cg16 og8.
    ((4, 64, 32, 32), 64, 8, 1, False),
    ((2, 36, 56, 56), 36, 6, 1, False),
    ((2, 32, 32, 32), 6, 2, 1, False),
    ((2, 256, 28, 28), 128, 16, 1, False),
])
def test_forward_matches_f64(shape, oc, groups, p, bias):
    n, c, h, w = shape
    gen = torch.Generator().manual_seed(31)
    x = torch.randn(shape, generator=gen)
    wt = (torch.randn((oc, c // groups, 3, 3), generator=gen) * 0.1)
    b = torch.randn(oc, generator=gen) * 0.1 if bias else None

    old = os.environ.get(KNOB)
    try:
        with flag_gems.use_gems():
            os.environ[KNOB] = "0"
            y0 = F.conv2d(x, wt, b, stride=1, padding=p, groups=groups)
            os.environ[KNOB] = "1"
            y1 = F.conv2d(x, wt, b, stride=1, padding=p, groups=groups)
    finally:
        if old is None:
            os.environ.pop(KNOB, None)
        else:
            os.environ[KNOB] = old

    ry = _oracle(x, wt, b, p)
    assert y0.shape == y1.shape == ry.shape
    assert _rel(y1, ry) <= 1e-5
    assert _rel(y0, ry) <= 1e-5
    # both arms are f32; the tap route only reorders the accumulation
    assert y1.dtype == torch.float32


def test_training_forward_matches_f64():
    """The training forward picks the same route; grads stay identical."""
    n, c, h, w, oc, groups = 4, 32, 16, 16, 32, 8
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(n, c, h, w, generator=gen)
    wt = (torch.randn((oc, c // groups, 3, 3), generator=gen) * 0.1)

    with flag_gems.use_gems():
        xg = x.clone().requires_grad_(True)
        wg = wt.clone().requires_grad_(True)
        y = F.conv2d(xg, wg, None, stride=1, padding=1, groups=groups)
        y.sum().backward()

    ry = _oracle(x, wt, None, 1)
    assert _rel(y, ry) <= 1e-5
    # dX = dy ones convolved with the flipped weight; check against torch's
    # reference autograd on the same input (f32 tolerance)
    xr = x.clone().requires_grad_(True)
    wr = wt.clone().requires_grad_(True)
    yr = torch.nn.functional.conv2d(xr, wr, None, stride=1, padding=1,
                                    groups=groups)
    yr.sum().backward()
    assert _rel(y, yr) <= 1e-5
    assert _rel(xg.grad, xr.grad) <= 1e-4
    assert _rel(wg.grad, wr.grad) <= 1e-4


def test_declined_shape_is_bitwise_unchanged():
    """Outside the gate the knob must not change a single bit.

    wave204: CG 16 / OG 16 is inside the gate now (two flat passes), so this
    uses a CG 8 / OG 54 cell, whose only route is the im2col fallback.

    Note: a 4x4 kernel cell here was deterministic but state-dependent (it
    matched bitwise in a fresh process and differed by 24.5 in one element
    class after this file's earlier tests), and that route never enters the
    tap/dense predicates - pre-existing, tracked separately.
    """
    gen = torch.Generator().manual_seed(5)
    x = torch.randn(4, 64, 32, 32, generator=gen)
    wt = torch.randn(432, 8, 3, 3, generator=gen) * 0.1  # OG 54, outside
    old = os.environ.get(KNOB)
    outs = {}
    try:
        with flag_gems.use_gems():
            for arm in ("0", "1"):
                os.environ[KNOB] = arm
                outs[arm] = F.conv2d(x, wt, None, stride=1, padding=1,
                                     groups=8)
    finally:
        if old is None:
            os.environ.pop(KNOB, None)
        else:
            os.environ[KNOB] = old
    assert torch.equal(outs["0"], outs["1"])


KNOB_GF4 = "FLAGGEMS_SPACEMIT_CONV_GF4"


@pytest.mark.parametrize("shape,oc,groups", [
    ((8, 64, 32, 32), 64, 16),
    ((4, 64, 64, 64), 64, 16),
    ((2, 64, 32, 32), 64, 16),
])
def test_flat4_forward_matches_oracle(shape, oc, groups):
    """wave190: OG == 4 on power-of-two planes runs the flat 1-D tap route."""
    gen = torch.Generator().manual_seed(11)
    x = torch.randn(shape, generator=gen)
    wt = torch.randn((oc, shape[1] // groups, 3, 3), generator=gen) * 0.1
    old = os.environ.get(KNOB_GF4)
    old_g = os.environ.get("FLAGGEMS_SPACEMIT_CONV_GFN_GUARD")
    outs = {}
    try:
        with flag_gems.use_gems():
            for arm in ("0", "1"):
                os.environ[KNOB_GF4] = arm
                # wave202: the guarded flatn build takes these cells whenever
                # it is on, so pin it off here to keep the wave190 kernel
                # itself under test
                os.environ["FLAGGEMS_SPACEMIT_CONV_GFN_GUARD"] = "0"
                outs[arm] = F.conv2d(x, wt, None, stride=1, padding=1,
                                     groups=groups)
    finally:
        for k, v in ((KNOB_GF4, old),
                     ("FLAGGEMS_SPACEMIT_CONV_GFN_GUARD", old_g)):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    ry = _oracle(x, wt, None, 1)
    assert _rel(outs["1"], ry) <= 1e-5
    assert _rel(outs["0"], ry) <= 1e-5
    # only the accumulation order changes between the two arms
    assert _rel(outs["1"], outs["0"]) <= 1e-5


def test_flat4_declined_shapes_are_bitwise_unchanged():
    """The flat4 knob must not touch the shapes flat4 declines.

    pad 0 (OH != IH) stays on wave189 either way; 56x56 is not a power of two
    so wave190 declines it and wave197's masked flat route takes it - that
    route is not behind the flat4 knob, so both arms are still identical.
    """
    gen = torch.Generator().manual_seed(3)
    cases = [((8, 64, 32, 32), 0), ((8, 64, 56, 56), 1)]
    old = os.environ.get(KNOB_GF4)
    try:
        with flag_gems.use_gems():
            for shape, p in cases:
                x = torch.randn(shape, generator=gen)
                wt = torch.randn((64, 4, 3, 3), generator=gen) * 0.1
                outs = {}
                for arm in ("0", "1"):
                    os.environ[KNOB_GF4] = arm
                    outs[arm] = F.conv2d(x, wt, None, stride=1, padding=p,
                                         groups=16)
                assert torch.equal(outs["0"], outs["1"]), (shape, p)
    finally:
        if old is None:
            os.environ.pop(KNOB_GF4, None)
        else:
            os.environ[KNOB_GF4] = old


KNOB_GFN = "FLAGGEMS_SPACEMIT_CONV_GFN"


@pytest.mark.parametrize("shape,cg,oc,groups,bias", [
    ((8, 64, 28, 28), 4, 64, 16, False),
    ((8, 128, 28, 28), 8, 128, 16, True),
    ((4, 64, 56, 56), 4, 64, 16, False),
    ((2, 32, 32, 32), 4, 16, 8, True),
    ((2, 64, 64, 64), 8, 16, 8, False),
])
def test_flatn_forward_matches_oracle(shape, cg, oc, groups, bias):
    """wave197: OG 2..8 on any plane size takes the masked flat tap route."""
    gen = torch.Generator().manual_seed(13)
    x = torch.randn(shape, generator=gen)
    wt = torch.randn((oc, cg, 3, 3), generator=gen) * 0.1
    b = (torch.randn(oc, generator=gen) * 0.1) if bias else None
    old = os.environ.get(KNOB_GFN)
    outs = {}
    try:
        with flag_gems.use_gems():
            for arm in ("0", "1"):
                os.environ[KNOB_GFN] = arm
                outs[arm] = F.conv2d(x, wt, b, stride=1, padding=1,
                                     groups=groups)
    finally:
        if old is None:
            os.environ.pop(KNOB_GFN, None)
        else:
            os.environ[KNOB_GFN] = old
    ry = _oracle(x, wt, b, 1)
    assert _rel(outs["1"], ry) <= 1e-5
    # the tap order is the wave189 kernel's, so the two arms are bit-identical
    assert torch.equal(outs["1"], outs["0"])


@pytest.mark.parametrize("k,p,shape,cg,oc,groups", [
    (5, 2, (2, 24, 32, 32), 4, 24, 6),
    (5, 2, (1, 16, 32, 32), 4, 16, 4),
    (7, 3, (2, 16, 24, 24), 4, 16, 4),
])
def test_flatn_5x5_7x7_matches_oracle(k, p, shape, cg, oc, groups):
    """wave197: same-size 5x5 / 7x7 groups ride the same flat tap kernel."""
    gen = torch.Generator().manual_seed(17)
    x = torch.randn(shape, generator=gen)
    wt = torch.randn((oc, cg, k, k), generator=gen) * 0.1
    old = os.environ.get(KNOB_GFN)
    outs = {}
    try:
        with flag_gems.use_gems():
            for arm in ("0", "1"):
                os.environ[KNOB_GFN] = arm
                outs[arm] = F.conv2d(x, wt, None, stride=1, padding=p,
                                     groups=groups)
    finally:
        if old is None:
            os.environ.pop(KNOB_GFN, None)
        else:
            os.environ[KNOB_GFN] = old
    ry = _oracle(x, wt, None, p)
    assert _rel(outs["1"], ry) <= 1e-5
    # the wave189 fallback counts the taps in the same order
    assert torch.equal(outs["1"], outs["0"])


def test_flatn_declines_keep_the_wave189_kernel():
    """pad 0 and OG 9..16 stay off the flatn kernel.

    wave204: flatg now owns both classes, so pin it off here to keep the
    wave189 padded-plane kernel under test.
    """
    gen = torch.Generator().manual_seed(5)
    x = torch.randn((8, 96, 28, 28), generator=gen)
    # (weight shape, padding, groups): pad 0 keeps OH != IH; groups 12 / CG 8
    # gives OG 12, which the tap gate admits and the flatn kernel does not.
    cases = [((96, 4, 3, 3), 0, 16), ((144, 8, 3, 3), 1, 12)]
    old = os.environ.get(KNOB_GFN)
    oldg = os.environ.get(KNOB_GFG)
    try:
        with flag_gems.use_gems():
            os.environ[KNOB_GFG] = "0"
            for wshape, p, groups in cases:
                wt = torch.randn(wshape, generator=gen) * 0.1
                xx = x[:, :wshape[1] * groups]
                outs = {}
                for arm in ("0", "1"):
                    os.environ[KNOB_GFN] = arm
                    outs[arm] = F.conv2d(xx, wt, None, stride=1, padding=p,
                                         groups=groups)
                assert torch.equal(outs["0"], outs["1"]), (wshape, p)
    finally:
        for k, v in ((KNOB_GFN, old), (KNOB_GFG, oldg)):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# wave202: the flat forward routes read the input off one contiguous copy with
# GUARD zeros at each end instead of filling a padded plane.  The taps keep
# their wave189 order, so the two builds must agree bit for bit.
KNOB_GFN_GUARD = "FLAGGEMS_SPACEMIT_CONV_GFN_GUARD"


@pytest.mark.parametrize("shape,cg,oc,groups,k,p,bias", [
    ((8, 64, 32, 32), 4, 64, 16, 3, 1, False),    # pow2, the flat4 cell
    ((8, 64, 28, 28), 4, 64, 16, 3, 1, False),
    ((4, 64, 56, 56), 4, 64, 16, 3, 1, True),
    ((2, 64, 96, 96), 4, 64, 16, 3, 1, False),    # non-pow2 plane
    ((4, 64, 33, 31), 4, 64, 16, 3, 1, False),    # odd plane
    ((2, 32, 64, 64), 4, 16, 8, 3, 1, False),     # og 2
    ((4, 64, 56, 56), 4, 64, 16, 5, 2, False),
    ((2, 16, 24, 24), 4, 16, 4, 7, 3, False),
])
def test_flatn_guard_matches_the_padded_plane(shape, cg, oc, groups, k, p,
                                              bias):
    gen = torch.Generator().manual_seed(23)
    x = torch.randn(shape, generator=gen)
    wt = torch.randn((oc, cg, k, k), generator=gen) * 0.1
    b = (torch.randn(oc, generator=gen) * 0.1) if bias else None
    old = os.environ.get(KNOB_GFN_GUARD)
    old4 = os.environ.get("FLAGGEMS_SPACEMIT_CONV_GF4")
    outs = {}
    try:
        with flag_gems.use_gems():
            # wave202: with the guard off the og==4 pow2 cells fall back to the
            # wave190 flat4 kernel, not to the plane build, so pin flat4 off
            os.environ["FLAGGEMS_SPACEMIT_CONV_GF4"] = "0"
            for arm in ("1", "0"):
                os.environ[KNOB_GFN_GUARD] = arm
                outs[arm] = F.conv2d(x, wt, b, stride=1, padding=p,
                                     groups=groups)
    finally:
        for k, v in ((KNOB_GFN_GUARD, old),
                     ("FLAGGEMS_SPACEMIT_CONV_GF4", old4)):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    ry = _oracle(x, wt, b, p)
    assert _rel(outs["1"], ry) <= 1e-5
    assert torch.equal(outs["1"], outs["0"])


def test_guard_supersedes_flat4_on_pow2_og4():
    """OG 4 / pow2 / k3 / pad 1 goes through the flatn guard kernel, not flat4.

    Same route as the flatn arm behind GF4=0 (bitwise), and a different
    accumulation order than the wave190 kernel (which the guard knob restores).
    """
    gen = torch.Generator().manual_seed(29)
    x = torch.randn((8, 64, 32, 32), generator=gen)
    wt = torch.randn((64, 4, 3, 3), generator=gen) * 0.1
    knobs = ("FLAGGEMS_SPACEMIT_CONV_GF4", KNOB_GFN_GUARD)
    old = {k: os.environ.get(k) for k in knobs}
    outs = {}
    try:
        with flag_gems.use_gems():
            for name, gf4, guard in (("guard", "1", "1"),
                                     ("flatn", "0", "1"),
                                     ("flat4", "1", "0")):
                os.environ[knobs[0]] = gf4
                os.environ[knobs[1]] = guard
                outs[name] = F.conv2d(x, wt, None, stride=1, padding=1,
                                      groups=16)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    assert torch.equal(outs["guard"], outs["flatn"])
    assert _rel(outs["guard"], outs["flat4"]) <= 1e-5


def test_guard_buffer_is_zeroed_and_reused():
    """The cached guard stack keeps its zero ends and is not reallocated."""
    conv_ops = importlib.import_module(
        "flag_gems.runtime.backend._spacemit.ops.conv2d")
    dev = torch.device("cpu")
    b1 = conv_ops._dx_guard_buffer(dev, torch.float32, 1024, 128)
    b2 = conv_ops._dx_guard_buffer(dev, torch.float32, 1024, 128)
    assert b1 is b2 and b1.numel() == 1280
    assert float(b1[:128].abs().max()) == 0.0
    assert float(b1[-128:].abs().max()) == 0.0

    gen = torch.Generator().manual_seed(37)
    x = torch.randn((2, 16, 28, 28), generator=gen)
    wt = torch.randn((16, 4, 3, 3), generator=gen) * 0.1
    with flag_gems.use_gems():
        F.conv2d(x, wt, None, stride=1, padding=1, groups=4)
    b3 = conv_ops._dx_guard_buffer(dev, torch.float32, 2 * 4 * 4 * 28 * 28,
                                   ((2 * 28 + 3 + 63) // 64) * 64)
    guard = ((2 * 28 + 3 + 63) // 64) * 64
    assert float(b3[:guard].abs().max()) == 0.0
    assert float(b3[-guard:].abs().max()) == 0.0


# wave204: the flat tap covers the whole gate now - any pad up to (k-1)/2
# (output plane a sub-rectangle of the input plane), non-square 3/5/7 x 3/5/7
# kernels, and OG 9..16 as two 8-accumulator passes.  Measured through the
# public entry, ms (old -> new): k3 pad0 34x34 g16 og4 32.9 -> 8.1, 56x56 g8
# og8 61.0 -> 18.9, 64x64 g8 og8 79.2 -> 19.1, k5 pad0 34x34 20.1 -> 8.9,
# k(3,5) pad(1,2) 34x34 g16 og4 270 -> 8.7, k(5,3) pad(2,1) 28x28 g16 og2
# 43.6 -> 2.5, k(3,7) pad(1,3) 32x32 g8 og4 50.6 -> 3.5, og16 56x56 43.3 ->
# 18.1, og12 32x32 20.4 -> 4.2, og16 28x28 14.8 -> 4.3.
@pytest.mark.parametrize("shape,oc,groups,kh,kw,ph,pw,bias", [
    ((2, 64, 34, 34), 64, 16, 3, 3, 0, 0, False),   # pad 0, OH < IH
    ((2, 64, 34, 34), 64, 16, 3, 3, 0, 0, True),
    ((2, 64, 64, 64), 64, 8, 3, 3, 0, 0, False),    # pad 0, plane 64
    ((2, 32, 32, 32), 16, 8, 3, 3, 0, 0, False),    # pad 0, OG 2
    ((2, 64, 34, 34), 64, 16, 5, 5, 0, 0, False),   # k5 pad 0
    ((2, 64, 34, 34), 64, 16, 5, 5, 1, 1, False),   # k5 pad 1 (below centre)
    ((2, 64, 34, 34), 64, 16, 3, 5, 1, 2, False),   # non-square, same size
    ((2, 64, 28, 28), 32, 16, 5, 3, 2, 1, False),
    ((2, 64, 32, 32), 32, 8, 3, 7, 1, 3, False),
    ((2, 64, 30, 26), 32, 8, 3, 5, 0, 1, True),     # non-square, pad 0 row
    ((2, 64, 56, 56), 64, 4, 3, 3, 1, 1, False),    # OG 16, two passes
    ((2, 64, 32, 32), 96, 8, 3, 3, 1, 1, False),    # OG 12, two passes
    ((2, 128, 28, 28), 128, 8, 3, 3, 1, 1, False),  # OG 16, CG 16
    ((2, 36, 28, 28), 72, 6, 3, 3, 1, 1, True),     # OG 12, CG 6
])
def test_flatg_forward_matches_oracle(shape, oc, groups, kh, kw, ph, pw, bias):
    n, c, h, w = shape
    gen = torch.Generator().manual_seed(41)
    x = torch.randn(shape, generator=gen)
    wt = torch.randn((oc, c // groups, kh, kw), generator=gen) * 0.1
    b = (torch.randn(oc, generator=gen) * 0.1) if bias else None
    old = os.environ.get(KNOB_GFG)
    outs = {}
    try:
        with flag_gems.use_gems():
            for arm in ("0", "1"):
                os.environ[KNOB_GFG] = arm
                outs[arm] = F.conv2d(x, wt, b, stride=1, padding=(ph, pw),
                                     groups=groups)
    finally:
        if old is None:
            os.environ.pop(KNOB_GFG, None)
        else:
            os.environ[KNOB_GFG] = old
    ry = _oracle(x, wt, b, ph, pw)
    assert outs["1"].shape == ry.shape
    assert outs["0"].shape == ry.shape
    assert _rel(outs["1"], ry) <= 1e-5
    assert _rel(outs["0"], ry) <= 1e-5
    assert outs["1"].dtype == torch.float32


def test_flatg_16bit_plane_matches_oracle():
    """wave213: f16 keeps its own dtype through the flatg kernel."""
    gen = torch.Generator().manual_seed(43)
    x = (torch.randn((2, 64, 34, 34), generator=gen) * 0.5).to(torch.float16)
    wt = (torch.randn((64, 4, 3, 3), generator=gen) * 0.25).to(torch.float16)
    with flag_gems.use_gems():
        y = F.conv2d(x, wt, None, stride=1, padding=0, groups=16)
    ry = _oracle(x, wt, None, 0)
    assert y.dtype == torch.float16
    assert _rel(y, ry) <= 5e-3


def test_flatg_controls_are_bitwise_unchanged():
    """Same-size square cells keep flatn: the GFG knob must not touch them."""
    gen = torch.Generator().manual_seed(47)
    cases = [((4, 64, 56, 56), (64, 8, 3, 3), 1, 8),
             ((8, 64, 32, 32), (64, 4, 3, 3), 1, 16),
             ((2, 64, 32, 32), (64, 4, 7, 7), 3, 16)]
    old = os.environ.get(KNOB_GFG)
    try:
        with flag_gems.use_gems():
            for shape, wshape, p, groups in cases:
                x = torch.randn(shape, generator=gen)
                wt = torch.randn(wshape, generator=gen) * 0.1
                outs = {}
                for arm in ("0", "1"):
                    os.environ[KNOB_GFG] = arm
                    outs[arm] = F.conv2d(x, wt, None, stride=1, padding=p,
                                         groups=groups)
                assert torch.equal(outs["0"], outs["1"]), (shape, wshape)
    finally:
        if old is None:
            os.environ.pop(KNOB_GFG, None)
        else:
            os.environ[KNOB_GFG] = old


def test_flatg_declines_are_bitwise_unchanged():
    """Shapes outside the widened gate must not move with the knob."""
    gen = torch.Generator().manual_seed(53)
    x = torch.randn((4, 64, 32, 32), generator=gen)
    cases = [((64, 16, 4, 4), 1, 4),      # k4
             ((64, 16, 3, 3), 2, 4),      # pad above the centre
             ((432, 8, 3, 3), 1, 8)]      # OG 54 -> rejected by og <= 16
    old = os.environ.get(KNOB_GFG)
    try:
        with flag_gems.use_gems():
            for wshape, p, groups in cases:
                wt = torch.randn(wshape, generator=gen) * 0.1
                outs = {}
                for arm in ("0", "1"):
                    os.environ[KNOB_GFG] = arm
                    outs[arm] = F.conv2d(x, wt, None, stride=1, padding=p,
                                         groups=groups)
                assert torch.equal(outs["0"], outs["1"]), (wshape, p)
    finally:
        if old is None:
            os.environ.pop(KNOB_GFG, None)
        else:
            os.environ[KNOB_GFG] = old


KNOB_GF16 = "FLAGGEMS_SPACEMIT_CONV_GF16"


def _with_env(pairs):
    """Temporarily set env keys, restoring the old values afterwards."""
    old = {k: os.environ.get(k) for k in pairs}
    for k, v in pairs.items():
        os.environ[k] = v

    class _Ctx:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    return _Ctx()


def _gate16(n, c, oc, oh, ow, groups, p=1, k=3, dt=torch.float16):
    return _gate(n, c, oc, oh, ow, groups, p=p, k=k, dtype=dt)


def test_gate_16bit_entries_and_declines():
    """wave213: 16-bit operands enter only through the flat routes."""
    assert _gate16(4, 64, 64, 56, 56, 4)               # flatg, OG 16
    assert _gate16(8, 64, 64, 28, 28, 8)               # flatn, OG 8
    assert _gate16(4, 64, 64, 56, 56, 4, dt=torch.bfloat16)
    # mixed dtypes never take it
    assert not fast_mod.group_tap_applies(
        4, 64, 64, 56, 56, 3, 3, 1, 1, 1, 1, 1, 1, 4,
        torch.float16, torch.float32)
    # OG 17 is outside the class for every dtype
    assert not _gate16(4, 68, 68, 56, 56, 4)
    # the padded-plane tap kernel is f32 only and stops at OG 8: with both flat
    # routes off, a cg16/og4 f32 cell stays in and the f16 cell is declined
    with _with_env({KNOB_GFG: "0", KNOB_GFN: "0"}):
        assert _gate(2, 256, 64, 56, 56, 16)
        assert not _gate16(2, 256, 64, 56, 56, 16)


@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16])
def test_flat_16bit_plane_is_bitwise_the_carrier(dt):
    """wave213: a 16-bit plane is bit-identical to the f32 carrier route."""
    gen = torch.Generator().manual_seed(59)
    cases = [
        ((4, 64, 56, 56), (64, 16, 3, 3), 4, 1, False),   # flatg, OG 16
        ((4, 64, 34, 34), (64, 16, 3, 3), 4, 0, False),   # compact store
        ((8, 64, 28, 28), (64, 8, 3, 3), 8, 1, False),    # flatn, OG 8
        ((2, 32, 32, 32), (16, 4, 5, 5), 8, 2, True),     # flatn k5, bias
    ]
    tol = 5e-3 if dt == torch.float16 else 2e-2
    with _with_env({KNOB_GF16: "1"}):
        with flag_gems.use_gems():
            for shape, wshape, groups, p, use_bias in cases:
                x = (torch.randn(shape, generator=gen) * 0.5).to(dt)
                wt = (torch.randn(wshape, generator=gen) * 0.25).to(dt)
                b = ((torch.randn(wshape[0], generator=gen) * 0.1).to(dt)
                     if use_bias else None)
                outs = {}
                for arm in ("1", "0"):
                    os.environ[KNOB_GF16] = arm
                    outs[arm] = F.conv2d(x, wt, b, stride=1, padding=p,
                                         groups=groups)
                os.environ[KNOB_GF16] = "1"
                assert outs["1"].dtype == dt
                assert torch.equal(outs["1"], outs["0"]), (shape, wshape)
                ry = _oracle(x, wt, b, p)
                assert _rel(outs["1"], ry) <= tol, (shape, wshape)


def test_flat_16bit_declines_keep_the_carrier():
    """16-bit shapes outside the flat gate must not move with the knob."""
    gen = torch.Generator().manual_seed(61)
    x = (torch.randn((2, 64, 32, 32), generator=gen) * 0.5).to(torch.float16)
    cases = [((64, 4, 3, 3), 1, 16, 2),     # stride 2 -> not the flat route
             ((264, 16, 3, 3), 1, 4, 1),    # OG 66 -> outside the class
             ((64, 16, 4, 4), 2, 4, 1)]     # k4 -> outside the class
    with _with_env({KNOB_GF16: "1"}):
        with flag_gems.use_gems():
            for wshape, p, groups, stride in cases:
                wt = (torch.randn(wshape, generator=gen) * 0.1).to(
                    torch.float16)
                outs = {}
                for arm in ("1", "0"):
                    os.environ[KNOB_GF16] = arm
                    outs[arm] = F.conv2d(x, wt, None, stride=stride,
                                         padding=p, groups=groups)
                os.environ[KNOB_GF16] = "1"
                assert torch.equal(outs["1"], outs["0"]), (wshape, p, stride)
