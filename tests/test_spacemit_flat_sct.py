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

"""Regression tests for the SpacemiT rank-1 fold split and 0-dim operands.

Two blind spots, both fixed in wave161:

* ``_bc_fold`` only folded trailing dims, so a rank-1 output longer than the
  4M column cap had nothing to fold to and every op fell back to the generic
  pointwise path (masked_fill with a full 1-D mask 113 ms at 16.8M against
  24.4 for aten, maximum against a 0-dim tensor 56.5 against 6.9, gt 25.9
  against 5.8).  ``_split_flat`` splits the single dim into (rows, cols), so
  the same kernels now cover rank 1.  Lengths that do not divide by any
  candidate block still take the generic path and must stay correct.
* A 0-dim tensor operand is a wrapped number for torch's promotion rules, but
  it was routed through pointwise_dynamic's broadcast machinery (rank-2 i64
  addptr refused by PtrAnalysis): add 4096x4096 f32 + 0-dim 57.96 ms against
  8.88 through the scalar kernel, mul 153.3 against 7.1 for aten.  add/sub/
  subtract and mul/multiply now hand the scalar value to the scalar kernel;
  the value is cast to the tensor dtype first, which is what torch's
  wrapped-number promotion does.

Assertions compare storage words: the max/min and masked_fill fast paths are
bit-selects and must keep NaN payloads and -0.0 exact.
"""

import numpy as np
import pytest


def _spacemit():
    flag_gems = pytest.importorskip("flag_gems")
    if getattr(flag_gems, "vendor_name", None) != "spacemit":
        pytest.skip("SpacemiT backend not active")
    return flag_gems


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
    return t.to(dt) if dt == torch.bfloat16 else t


def _np_mask(shape, seed, prob=0.5):
    import torch

    rng = np.random.default_rng(seed)
    return torch.from_numpy(rng.random(shape) < prob)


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


# above the 4M column cap so the split is what routes the op
N_BIG = (1 << 22) + 1024        # 4195328 = 4097 * 1024: only the 1024 block divides
N_POW = 1 << 23                 # 8388608 = 256 * 32768: the widest block


def _fill_special(x):
    x[0] = -0.0
    x[1] = float("nan")
    x[2] = float("inf")
    x[3] = float("-inf")
    x[4] = 1e-40
    x[5] = -3.5
    return x


@pytest.mark.parametrize("n", [N_BIG, N_POW])
@pytest.mark.parametrize("op", ["eq", "ne", "lt", "le", "gt", "ge"])
@pytest.mark.parametrize("dt", ["float32", "float16"])
def test_flat_cmp_scalar0(n, op, dt):
    import torch

    flag_gems = _spacemit()
    a = _fill_special(_np_tensor((n,), getattr(torch, dt), 41))
    v = torch.tensor(0.25, dtype=getattr(torch, dt))
    fn = getattr(torch, op)
    ref = fn(a, v)
    with flag_gems.use_gems():
        got = fn(a, v)
    _assert_same(ref, got)


@pytest.mark.parametrize("n", [N_BIG, N_POW])
@pytest.mark.parametrize("op", ["maximum", "minimum"])
@pytest.mark.parametrize("dt", ["float32", "float16", "bfloat16"])
def test_flat_maxmin_scalar0(n, op, dt):
    import torch

    flag_gems = _spacemit()
    a = _fill_special(_np_tensor((n,), getattr(torch, dt), 42))
    v = torch.tensor(-0.0, dtype=getattr(torch, dt))
    fn = getattr(torch, op)
    ref = fn(a, v)
    with flag_gems.use_gems():
        got = fn(a, v)
    _assert_same(ref, got)


@pytest.mark.parametrize("n", [N_BIG, N_POW])
@pytest.mark.parametrize("case", ["full", "scalar0", "scalar1", "inplace"])
@pytest.mark.parametrize("value", [2.5, float("nan"), float("inf"), -0.0])
@pytest.mark.parametrize("dt", ["float32", "float16"])
def test_flat_masked_fill(n, case, value, dt):
    import torch

    flag_gems = _spacemit()
    a = _fill_special(_np_tensor((n,), getattr(torch, dt), 43))
    if case in ("full", "inplace"):
        mask = _np_mask((n,), 44)
    else:
        mask = torch.tensor(case == "scalar1")
    if case == "inplace":
        ref = torch.masked_fill(a.clone(), mask, value)
        got = a.clone()
        with flag_gems.use_gems():
            out = got.masked_fill_(mask, value)
        assert out.data_ptr() == got.data_ptr()
    else:
        ref = torch.masked_fill(a, mask, value)
        with flag_gems.use_gems():
            got = torch.masked_fill(a, mask, value)
    _assert_same(ref, got)


@pytest.mark.parametrize("n", [N_BIG, N_POW])
@pytest.mark.parametrize("op", ["add", "sub", "subtract", "mul", "multiply"])
@pytest.mark.parametrize("alpha", [1, -2.5])
def test_flat_binary_scalar0(n, op, alpha):
    import torch

    flag_gems = _spacemit()
    a = _fill_special(_np_tensor((n,), torch.float32, 45))
    v = torch.tensor(0.75, dtype=torch.float32)
    fn = getattr(torch, op)
    if op in ("mul", "multiply"):
        ref = fn(a, v)
        with flag_gems.use_gems():
            got = fn(a, v)
    else:
        ref = fn(a, v, alpha=alpha)
        with flag_gems.use_gems():
            got = fn(a, v, alpha=alpha)
    _assert_same(ref, got)


@pytest.mark.parametrize("op", ["add_", "sub_", "subtract_", "mul_", "multiply_"])
@pytest.mark.parametrize("dt", ["float32", "float16"])
def test_flat_binary_scalar0_inplace(op, dt):
    import torch

    flag_gems = _spacemit()
    a = _fill_special(_np_tensor((N_BIG,), getattr(torch, dt), 46))
    v = torch.tensor(0.5, dtype=getattr(torch, dt))
    ref = getattr(a.clone(), op)(v)
    got = a.clone()
    with flag_gems.use_gems():
        out = getattr(got, op)(v)
    assert out.data_ptr() == got.data_ptr()
    _assert_same(ref, got)


@pytest.mark.parametrize("sdt", ["float32", "float16", "int64"])
def test_flat_binary_scalar0_mixed(sdt):
    import torch

    flag_gems = _spacemit()
    a = _np_tensor((N_BIG,), torch.float16, 47)
    v = torch.tensor(1.25, dtype=getattr(torch, sdt))
    ref = torch.mul(a, v)
    with flag_gems.use_gems():
        got = torch.mul(a, v)
    _assert_same(ref, got)


def test_flat_prime_length_falls_back():
    """1000003 has no dividing candidate block: the generic path must still be
    correct for every op that can reach the fold."""
    import torch

    flag_gems = _spacemit()
    n = 1000003
    a = _np_tensor((n,), torch.float32, 48)
    v = torch.tensor(0.5, dtype=torch.float32)
    mask = _np_mask((n,), 49)
    ref_gt = torch.gt(a, v)
    ref_mx = torch.maximum(a, v)
    ref_mf = torch.masked_fill(a, mask, 1.0)
    ref_add = torch.add(a, v)
    with flag_gems.use_gems():
        _assert_same(ref_gt, torch.gt(a, v))
        _assert_same(ref_mx, torch.maximum(a, v))
        _assert_same(ref_mf, torch.masked_fill(a, mask, 1.0))
        _assert_same(ref_add, torch.add(a, v))


def test_flat_int32_mul_scalar0():
    import torch

    flag_gems = _spacemit()
    a = _np_tensor((N_BIG,), torch.int32, 50, scale=1000.0)
    v = torch.tensor(-3, dtype=torch.int32)
    ref = torch.mul(a, v)
    with flag_gems.use_gems():
        got = torch.mul(a, v)
    _assert_same(ref, got)


@pytest.mark.parametrize("n", [256, 4096, 1 << 20, N_BIG])
@pytest.mark.parametrize("op", ["maximum", "minimum"])
@pytest.mark.parametrize("dt", ["float32", "float16"])
def test_maxmin_tie_takes_second(n, op, dt):
    """Both fast kernels used to keep the first operand's bits on a tie; aten
    keeps the second from n=256 up (probe w161/10), for f16 as well as f32.
    This is the same-shape kernel, which covers n >= 256; the broadcast route
    only reaches our kernel from 1<<18 (see the test below)."""
    import torch

    flag_gems = _spacemit()
    a = torch.zeros(n, dtype=getattr(torch, dt))
    b = torch.zeros(n, dtype=getattr(torch, dt))
    a[0], b[0] = 0.0, -0.0
    a[1], b[1] = -0.0, 0.0
    a[2], b[2] = -0.0, -0.0
    fn = getattr(torch, op)
    ref = fn(a, b)
    with flag_gems.use_gems():
        got = fn(a, b)
    _assert_same(ref, got)


@pytest.mark.parametrize("n", [1 << 18, 1 << 20, N_BIG])
@pytest.mark.parametrize("op", ["maximum", "minimum"])
@pytest.mark.parametrize("dt", ["float32", "float16"])
def test_maxmin_tie_broadcast_scalar0(n, op, dt):
    """0-dim operand through the fold: also second-on-ties.  Below 1<<18 the
    broadcast gate keeps the upstream generic kernel, whose tie bits are its
    own (pre-existing, not this path)."""
    import torch

    flag_gems = _spacemit()
    a = torch.zeros(n, dtype=getattr(torch, dt))
    a[0] = 0.0
    a[1] = -0.0
    s = torch.tensor(-0.0, dtype=getattr(torch, dt))
    fn = getattr(torch, op)
    ref = fn(a, s)
    with flag_gems.use_gems():
        got = fn(a, s)
    _assert_same(ref, got)
