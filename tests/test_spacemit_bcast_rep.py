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

"""Regression tests for the SpacemiT periodic-multiplier mul kernel (wave219).

A per-head mask with a narrow row -- ``(B,H,S,64) x (B,H,1,64)`` and friends,
last dim 16/32/64 -- used to run the row kernel at BLOCK=last.  A 64-lane
block is under what this backend vectorises for arithmetic (a 64-lane copy is
fine at 12.5 GB/s, a 64-lane multiply is 3-6x a 128-lane one), and every
in-kernel way to build a 128-lane periodic multiplier costs more than it saves
(reshape 20-26 ms, 2-D tile 28-46, where chain 4.4-4.7, flat modulo 27-44 for
4M elements).  The kernel now materialises SPAN=128/last copies of each slab's
row vector once (``slabs*SPAN*last`` elements, 16 KB typical, one extra launch)
and runs a dense 128-lane multiply.

The tests pin:

* the gate: last must be 16/32/64 and at most 128 bytes per row, ``b`` must be
  exactly the output shape with the row dim 1 (dense), ``a``/``out`` dense,
  row count a multiple of SPAN, and the scratch buffer at most a quarter of the
  output;
* bit-exactness against aten for every shape/dtype that routes, including
  uneven row groups, 5-D shapes, special values and int32;
* ``out=`` (including an f32 destination) and in-place take the same path;
* the build kernel writes SPAN copies of the row vector per slab.
"""

import numpy as np
import pytest


def _spacemit():
    flag_gems = pytest.importorskip("flag_gems")
    if getattr(flag_gems, "vendor_name", None) != "spacemit":
        pytest.skip("SpacemiT backend not active")
    return flag_gems


def _backend_module():
    _spacemit()
    return pytest.importorskip("flag_gems.runtime.backend._spacemit.ops.mul")


def _np_tensor(shape, dt, seed, scale=1.0):
    import torch

    np_dt = {
        torch.float32: np.float32,
        torch.float16: np.float16,
        torch.bfloat16: np.float32,
        torch.int32: np.int32,
    }[dt]
    rng = np.random.default_rng(seed)
    arr = (rng.standard_normal(shape) * scale).astype(np_dt)
    t = torch.from_numpy(arr)
    if dt == torch.int32:
        return (t * 100).to(torch.int32)
    return t.to(dt) if dt == torch.bfloat16 else t


def _words(t):
    import torch

    if t.dtype == torch.float32:
        return t.view(torch.int32)
    if t.dtype in (torch.float16, torch.bfloat16):
        return t.view(torch.int16)
    return t


def _assert_same(ref, got):
    import torch

    assert got.shape == ref.shape
    assert got.dtype == ref.dtype
    assert torch.equal(_words(ref), _words(got))


# (a shape, b shape): per-head masks whose last dim is 16/32/64 and whose row
# dim is a multiple of SPAN = 128/last.
REP_SHAPES = [
    ((2, 32, 1024, 64), (2, 32, 1, 64)),      # the attention-mask shape
    ((1, 8, 4096, 64), (1, 8, 1, 64)),        # few slabs, long rows
    ((2, 3, 258, 64), (2, 3, 1, 64)),         # rows not divisible by 4
    ((4, 16, 512, 32), (4, 16, 1, 32)),       # span 4
    ((4, 16, 512, 16), (4, 16, 1, 16)),       # span 8
    ((2, 2, 2, 256, 64), (2, 2, 2, 1, 64)),   # 5-D
    ((3, 7, 520, 32), (3, 7, 1, 32)),         # odd slab count
]


@pytest.mark.parametrize("shape_pair", REP_SHAPES)
@pytest.mark.parametrize("dt", ["float16", "bfloat16", "float32"])
def test_rep_matches_aten(shape_pair, dt):
    import torch

    flag_gems = _spacemit()
    shape_a, shape_b = shape_pair
    dtype = getattr(torch, dt)
    a = _np_tensor(shape_a, dtype, 31)
    b = _np_tensor(shape_b, dtype, 32)
    ref = torch.mul(a, b)
    with flag_gems.use_gems():
        got = torch.mul(a, b)
        got2 = torch.multiply(a, b)
    _assert_same(ref, got)
    _assert_same(ref, got2)


@pytest.mark.parametrize("shape_pair", [REP_SHAPES[0], REP_SHAPES[3], REP_SHAPES[4]])
def test_rep_matches_aten_int32(shape_pair):
    import torch

    flag_gems = _spacemit()
    shape_a, shape_b = shape_pair
    a = _np_tensor(shape_a, torch.int32, 33)
    b = _np_tensor(shape_b, torch.int32, 34)
    ref = torch.mul(a, b)
    with flag_gems.use_gems():
        got = torch.mul(a, b)
    _assert_same(ref, got)


@pytest.mark.parametrize("dt", ["float16", "bfloat16", "float32"])
def test_rep_special_values(dt):
    """NaN / inf / -0.0 in the mask must land exactly where aten puts them.

    last 32 so every dtype here stays at or under 128 bytes per row and takes
    the periodic path (f32 at 64 columns is 256 bytes and stays on the row
    kernel).
    """
    import torch

    flag_gems = _spacemit()
    dtype = getattr(torch, dt)
    a = torch.ones(2, 4, 128, 32, dtype=dtype)
    a.view(-1)[::7] = -2.0
    b = torch.ones(2, 4, 1, 32, dtype=dtype)
    b.view(-1)[:4] = float("nan")
    b.view(-1)[4:8] = float("inf")
    b.view(-1)[8:12] = -0.0
    ref = torch.mul(a, b)
    with flag_gems.use_gems():
        got = torch.mul(a, b)
    _assert_same(ref, got)


def test_rep_gate_accepts():
    import torch

    mod = _backend_module()
    a = torch.empty(2, 32, 1024, 64, dtype=torch.float16)
    assert mod._bcast_rep_shape(a, torch.empty(2, 32, 1, 64, dtype=torch.float16)) == (
        (2, 32, 1024, 64), 2)
    a32 = torch.empty(4, 16, 512, 32, dtype=torch.float16)
    assert mod._bcast_rep_shape(a32, torch.empty(4, 16, 1, 32, dtype=torch.float16)) == (
        (4, 16, 512, 32), 4)
    a16 = torch.empty(4, 16, 512, 16, dtype=torch.float16)
    assert mod._bcast_rep_shape(a16, torch.empty(4, 16, 1, 16, dtype=torch.float16)) == (
        (4, 16, 512, 16), 8)
    # f32 at 32 columns is exactly 128 bytes and still routes
    af = torch.empty(2, 8, 256, 32, dtype=torch.float32)
    assert mod._bcast_rep_shape(af, torch.empty(2, 8, 1, 32, dtype=torch.float32)) == (
        (2, 8, 256, 32), 4)


def test_rep_gate_rejects():
    import torch

    mod = _backend_module()
    # last 128 is the row kernel's own block, 96 is not a power of two
    a = torch.empty(2, 8, 512, 128, dtype=torch.float16)
    assert mod._bcast_rep_shape(a, torch.empty(2, 8, 1, 128, dtype=torch.float16)) is None
    a = torch.empty(2, 8, 512, 96, dtype=torch.float16)
    assert mod._bcast_rep_shape(a, torch.empty(2, 8, 1, 96, dtype=torch.float16)) is None
    # a 256-byte f32 row already runs at bandwidth at 64 lanes
    a = torch.empty(2, 8, 512, 64, dtype=torch.float32)
    assert mod._bcast_rep_shape(a, torch.empty(2, 8, 1, 64, dtype=torch.float32)) is None
    # f64 stays on the old path
    a = torch.empty(2, 8, 512, 32, dtype=torch.float64)
    assert mod._bcast_rep_shape(a, torch.empty(2, 8, 1, 32, dtype=torch.float64)) is None
    # b broadcast on more than the row dim
    a = torch.empty(2, 8, 512, 64, dtype=torch.float16)
    assert mod._bcast_rep_shape(a, torch.empty(1, 8, 1, 64, dtype=torch.float16)) is None
    assert mod._bcast_rep_shape(a, torch.empty(2, 8, 1, 64, dtype=torch.float16)[..., 0:1]) is None
    # row count not a multiple of SPAN, and too few chunks per slab
    a = torch.empty(2, 8, 511, 64, dtype=torch.float16)
    assert mod._bcast_rep_shape(a, torch.empty(2, 8, 1, 64, dtype=torch.float16)) is None
    a = torch.empty(2, 8, 4, 64, dtype=torch.float16)
    assert mod._bcast_rep_shape(a, torch.empty(2, 8, 1, 64, dtype=torch.float16)) is None
    # a strided operand and a tiny output
    a = torch.empty(2, 8, 1024, 128, dtype=torch.float16)[..., :64]
    assert mod._bcast_rep_shape(a, torch.empty(2, 8, 1, 64, dtype=torch.float16)) is None
    a = torch.empty(1, 1, 32, 64, dtype=torch.float16)
    assert mod._bcast_rep_shape(a, torch.empty(1, 1, 1, 64, dtype=torch.float16)) is None
    # kill switch
    a = torch.empty(2, 8, 512, 64, dtype=torch.float16)
    b = torch.empty(2, 8, 1, 64, dtype=torch.float16)
    import os

    os.environ["FLAGGEMS_SPACEMIT_MUL_BCAST_REP"] = "0"
    try:
        assert mod._bcast_rep_shape(a, b) is None
    finally:
        del os.environ["FLAGGEMS_SPACEMIT_MUL_BCAST_REP"]
    assert mod._bcast_rep_shape(a, b) == ((2, 8, 512, 64), 2)


def test_rep_route_is_taken(monkeypatch):
    """The dispatcher's module copy sees the launch call.

    The backend loader imports the op module twice (``flag_gems.runtime.
    backend._spacemit.ops.mul`` and the short ``_spacemit.ops.mul`` alias), so
    a patch has to be applied to every copy in ``sys.modules``.
    """
    import sys

    import torch

    flag_gems = _spacemit()
    a = torch.randn(2, 8, 512, 64, dtype=torch.float16)
    b = torch.randn(2, 8, 1, 64, dtype=torch.float16)
    calls = []
    with flag_gems.use_gems():
        mods = [m for n, m in sys.modules.items()
                if n.endswith("_spacemit.ops.mul") and hasattr(m, "_mul_bcast_rep_launch")]
        assert mods
        for m in mods:
            orig = m._mul_bcast_rep_launch

            def spy(*args, _orig=orig, **kwargs):
                calls.append(1)
                return _orig(*args, **kwargs)

            monkeypatch.setattr(m, "_mul_bcast_rep_launch", spy)
        torch.mul(a, b)
    assert calls == [1]


def test_rep_inplace_and_out():
    import torch

    flag_gems = _spacemit()
    a = torch.randn(2, 16, 512, 64, dtype=torch.float16)
    b = torch.randn(2, 16, 1, 64, dtype=torch.float16)
    ref = torch.mul(a, b)
    with flag_gems.use_gems():
        c = a.clone()
        c.mul_(b)
        _assert_same(ref, c)
        o = torch.empty_like(a)
        torch.mul(a, b, out=o)
        _assert_same(ref, o)
        o32 = torch.empty(a.shape, dtype=torch.float32)
        torch.mul(a, b, out=o32)
        _assert_same(ref.to(torch.float32), o32)
        # a strided destination keeps the common path and the same bits
        big = torch.empty(2, 16, 512, 128, dtype=torch.float16)
        dst = big[..., :64]
        torch.mul(a, b, out=dst)
        _assert_same(ref, dst)


def test_rep_build_kernel_writes_span_copies():
    import torch

    mod = _backend_module()
    flag_gems = _spacemit()
    b = torch.randn(6, 64, dtype=torch.float16)
    rep = torch.empty(6 * 2 * 64, dtype=torch.float16)
    mod._mul_bcast_rep_build[(6,)](b, rep, LAST=64, SPAN=2)
    assert torch.equal(rep.view(6, 2, 64), b.unsqueeze(1).expand(6, 2, 64))
    del flag_gems


def test_rep_buffer_bound():
    """The scratch buffer never exceeds a quarter of the output."""
    import torch

    mod = _backend_module()
    a = torch.empty(2, 8, 8, 64, dtype=torch.float16)
    b = torch.empty(2, 8, 1, 64, dtype=torch.float16)
    shape, span = mod._bcast_rep_shape(a, b)
    numel = a.numel()
    assert span == 2 and (numel // (8 * 64)) * span * 64 * 4 <= numel
    # rows = 4 is below the four-chunk floor
    a = torch.empty(2, 8, 4, 64, dtype=torch.float16)
    assert mod._bcast_rep_shape(a, b) is None
