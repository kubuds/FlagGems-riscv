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

"""Broadcast add/sub on the wave221 fold path.

Before this wave every broadcast add/sub fell to pointwise_dynamic: a
(4096,4096)+(1,4096) f32 add took 57 ms against 5.1 for the same-shape flat
kernel, and the 4-D residual add (2,32,1024,64)+(1,32,1,64) took 30 ms at
4.2M elements.  ``_bc_fold`` (wave158/159) folds the trailing output dims into
one column block and the row index into <= 3 levels; add/sub reuse it with the
arithmetic kept in the element dtype.

The tests pin:
* bits against aten for residual, row-, column- and channel-broadcast shapes in
  f32/f16/bf16, including a masked (non power-of-two) column width;
* in-place add_/sub_ where the row count is not a multiple of rows-per-program
  (the wave221 clamp/alias bug: an unmasked edge rewrote the last row);
* the out= entry, a mismatched out dtype and non-contiguous (all fall back or
  copy, never a silent wrong answer);
* alpha != 1 (wave223): the fold and periodic paths carry ``x +/- y * alpha``
  for f32/f16/bf16 with the same arithmetic the generic path uses (f32 alpha,
  one rounding), so the fast route changes no numbers -- verified bit for bit
  against elemwise_nested, not aten (aten rounds f16/bf16 alpha to the element
  dtype and contracts its f32 scalar tail, probe w223/11-16).  f32 needs 16-lane
  aligned columns and a 1024-multiple length to stay on the fast route;
* a run that does not tile the block (wave225): the periodic kernel keeps the
  wide block and masks its last 1..SPAN-1 rows, pinned with specials in exactly
  those rows;
* the gate itself.
"""

import numpy as np
import pytest


def _spacemit():
    flag_gems = pytest.importorskip("flag_gems")
    if getattr(flag_gems, "vendor_name", None) != "spacemit":
        pytest.skip("SpacemiT backend not active")
    return flag_gems


def _bin_mod():
    _spacemit()
    return pytest.importorskip(
        "flag_gems.runtime.backend._spacemit.ops.binary_fast"
    )


def _np_tensor(shape, dt, seed):
    import torch

    rng = np.random.default_rng(seed)
    arr = rng.standard_normal(shape).astype(np.float32)
    return torch.from_numpy(arr).to(dt)


def _words(t):
    import torch

    if t.dtype == torch.float32:
        return t.view(torch.int32)
    return t.view(torch.int16)


def _assert_same(ref, got):
    import torch

    assert got.shape == ref.shape
    assert got.dtype == ref.dtype
    assert torch.equal(_words(ref), _words(got))


PAIRS = [
    ((2, 32, 1024, 64), (1, 32, 1, 64)),   # 4.19M residual, 2 broadcast dims
    ((2048, 2048), (1, 2048)),             # 4.19M row vector
    ((2048, 2048), (2048, 1)),             # 4.19M column vector
    ((8, 512, 1024), (8, 1, 1024)),        # 4.19M channel mask, levels 2
    ((1024, 3000), (1, 3000)),             # 3.07M masked column width
]


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("ash,bsh", PAIRS)
def test_bcast_add_sub_bits(ash, bsh, dtype):
    import torch

    flag_gems = _spacemit()
    dt = getattr(torch, dtype)
    a = _np_tensor(ash, dt, 31)
    b = _np_tensor(bsh, dt, 32)
    ref_add = torch.add(a, b)
    ref_sub = torch.sub(a, b)
    with flag_gems.use_gems():
        got_add = torch.add(a, b)
        got_sub = torch.sub(a, b)
        got_subtract = torch.subtract(a, b)
    _assert_same(ref_add, got_add)
    _assert_same(ref_sub, got_sub)
    _assert_same(ref_sub, got_subtract)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_bcast_inplace_odd_rows(dtype):
    """3000 rows with 16 rows/program: the clamp used to rewrite row 2999 from
    an out-of-range program whose loads were unmasked (wave221 probe 5)."""
    import torch

    flag_gems = _spacemit()
    dt = getattr(torch, dtype)
    a = _np_tensor((3000, 4096), dt, 33)
    b = _np_tensor((3000, 1), dt, 34)
    ref_add = torch.add(a, b)
    ref_sub = torch.sub(a, b)
    x = a.clone()
    with flag_gems.use_gems():
        x.add_(b)
    _assert_same(ref_add, x)
    y = a.clone()
    with flag_gems.use_gems():
        y.sub_(b)
    _assert_same(ref_sub, y)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_bcast_out_param(dtype):
    import torch

    flag_gems = _spacemit()
    dt = getattr(torch, dtype)
    a = _np_tensor((2048, 2048), dt, 35)
    b = _np_tensor((1, 2048), dt, 36)
    ref = torch.add(a, b)
    out = torch.zeros_like(a)
    with flag_gems.use_gems():
        got = torch.add(a, b, out=out)
    assert got is out
    _assert_same(ref, out)


def test_bcast_out_mismatched_dtype_falls_back():
    import torch

    flag_gems = _spacemit()
    a = _np_tensor((2048, 2048), torch.bfloat16, 37)
    b = _np_tensor((1, 2048), torch.bfloat16, 38)
    ref = torch.add(a, b, out=torch.empty(a.shape, dtype=torch.float32))
    out = torch.zeros_like(ref)
    with flag_gems.use_gems():
        torch.add(a, b, out=out)
    _assert_same(ref, out)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_bcast_specials(dtype):
    import torch

    flag_gems = _spacemit()
    dt = getattr(torch, dtype)
    vals = torch.tensor(
        [float("nan"), float("inf"), -float("inf"), 0.0, -0.0, 1.0, -1.0, 2.0,
         1.0009765625, 7.0, 0.5, -0.5, 3.0, 1e-8, -3.0, 65504.0],
        dtype=torch.float32,
    ).to(dt)
    a = vals.repeat_interleave(16).reshape(16, 16).repeat(1024, 1)
    b = vals.reshape(1, 16)
    ref_add = torch.add(a, b)
    ref_sub = torch.sub(a, b)
    with flag_gems.use_gems():
        got_add = torch.add(a, b)
        got_sub = torch.sub(a, b)
    _assert_same(ref_add, got_add)
    _assert_same(ref_sub, got_sub)


def test_bcast_noncontig_falls_back():
    import torch

    flag_gems = _spacemit()
    b = _np_tensor((1, 2048), torch.float32, 40)
    at = _np_tensor((2048, 2048), torch.float32, 41).t()
    ref_t = torch.add(at, b)
    with flag_gems.use_gems():
        got_t = torch.add(at, b)
    _assert_same(ref_t, got_t)


def test_bcast_gate():
    import torch

    bf = _bin_mod()
    big = torch.empty(4096, 4096, dtype=torch.float32)
    row = torch.empty(1, 4096, dtype=torch.float32)
    assert bf._as_bc_try(big, row, 0) is not None
    assert bf._as_bc_try(
        torch.empty(256, 256, dtype=torch.float32),
        torch.empty(1, 256, dtype=torch.float32), 0) is None
    assert bf._as_bc_try(big, big.t(), 0) is None
    assert bf._as_bc_try(
        torch.ones(4096, 4096, dtype=torch.int32),
        torch.ones(1, 4096, dtype=torch.int32),
        0,
    ) is None


def test_bcast_kill_switch():
    import torch

    flag_gems = _spacemit()
    a = _np_tensor((2048, 2048), torch.bfloat16, 42)
    b = _np_tensor((1, 2048), torch.bfloat16, 43)
    ref = torch.add(a, b)
    import os

    old = os.environ.get("FLAGGEMS_SPACEMIT_BINARY_FAST")
    os.environ["FLAGGEMS_SPACEMIT_BINARY_FAST"] = "0"
    try:
        with flag_gems.use_gems():
            got = torch.add(a, b)
    finally:
        if old is None:
            os.environ.pop("FLAGGEMS_SPACEMIT_BINARY_FAST", None)
        else:
            os.environ["FLAGGEMS_SPACEMIT_BINARY_FAST"] = old
    _assert_same(ref, got)


# --- wave222: periodic-operand path ------------------------------------------

REP_PAIRS = [
    ((2, 32, 1024, 64), (1, 32, 1, 64)),   # two broadcast dims, last 64
    ((2, 32, 1024, 32), (1, 32, 1, 32)),   # last 32
    ((2, 32, 1024, 16), (1, 32, 1, 16)),   # last 16
    ((4096, 64), (1, 64)),                 # rank-2 row vector
    ((2, 32, 1022, 64), (1, 32, 1, 64)),   # run not a multiple of SPAN
    ((2, 32, 1023, 64), (1, 32, 1, 64)),   # odd run: masked tail (wave225)
    ((2, 32, 1021, 64), (1, 32, 1, 64)),   # odd run, three-row tail
    ((8, 1023, 64), (8, 1, 64)),           # odd run, one broadcast dim
    ((3, 5, 1024, 32), (1, 5, 1, 32)),     # odd slab count
]


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("ash,bsh", REP_PAIRS)
def test_rep_bits(ash, bsh, dtype):
    """Narrow trailing dims on the periodic buffer: bits against aten."""
    import torch

    flag_gems = _spacemit()
    dt = getattr(torch, dtype)
    a = _np_tensor(ash, dt, 51)
    b = _np_tensor(bsh, dt, 52)
    ref_add = torch.add(a, b)
    ref_sub = torch.sub(a, b)
    with flag_gems.use_gems():
        got_add = torch.add(a, b)
        got_sub = torch.sub(a, b)
        got_subtract = torch.subtract(a, b)
    _assert_same(ref_add, got_add)
    _assert_same(ref_sub, got_sub)
    _assert_same(ref_sub, got_subtract)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_rep_inplace_and_out(dtype):
    import torch

    flag_gems = _spacemit()
    dt = getattr(torch, dtype)
    a = _np_tensor((2, 32, 1024, 64), dt, 53)
    b = _np_tensor((1, 32, 1, 64), dt, 54)
    ref_add = torch.add(a, b)
    ref_sub = torch.sub(a, b)
    out = torch.zeros_like(a)
    x = a.clone()
    y = a.clone()
    with flag_gems.use_gems():
        x.add_(b)
        y.sub_(b)
        got = torch.add(a, b, out=out)
    _assert_same(ref_add, x)
    _assert_same(ref_sub, y)
    assert got is out
    _assert_same(ref_add, out)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_rep_operand_order(dtype):
    """The periodic operand can be the first argument (sub is not symmetric)."""
    import torch

    flag_gems = _spacemit()
    dt = getattr(torch, dtype)
    a = _np_tensor((1, 32, 1, 64), dt, 55)
    b = _np_tensor((2, 32, 1024, 64), dt, 56)
    ref_add = torch.add(a, b)
    ref_sub = torch.sub(a, b)
    with flag_gems.use_gems():
        got_add = torch.add(a, b)
        got_sub = torch.sub(a, b)
    _assert_same(ref_add, got_add)
    _assert_same(ref_sub, got_sub)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_rep_specials(dtype):
    import torch

    flag_gems = _spacemit()
    dt = getattr(torch, dtype)
    vals = torch.tensor(
        [float("nan"), float("inf"), -float("inf"), 0.0, -0.0, 1.0, -1.0, 2.0,
         1.0009765625, 7.0, 0.5, -0.5, 3.0, 1e-8, -3.0, 65504.0],
        dtype=torch.float32,
    ).to(dt)
    a = vals.repeat(2 * 32 * 1024 * 64 // 16).reshape(2, 32, 1024, 64)
    b = vals.repeat(128).reshape(1, 32, 1, 64).contiguous()
    ref_add = torch.add(a, b)
    ref_sub = torch.sub(a, b)
    with flag_gems.use_gems():
        got_add = torch.add(a, b)
        got_sub = torch.sub(a, b)
    _assert_same(ref_add, got_add)
    _assert_same(ref_sub, got_sub)


def test_rep_odd_run_masks_tail():
    """wave225: the last block of a group is masked, not dropped.

    1023 rows at 64 columns used to halve the block down to SPAN=1 just to
    tile the run (64 lanes, 8.4 ms against 1.5).  The kernel keeps the wide
    block and masks its last 1..SPAN-1 rows; specials sit in exactly those
    rows, so a leaked read of the next slab -- or a dropped store -- shows up
    as a bit difference against the generic path.
    """
    import torch

    from flag_gems.runtime.backend._spacemit.ops import elemwise_nested as en

    flag_gems = _spacemit()
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        a = _np_tensor((2, 32, 1023, 64), dt, 73)
        b = _np_tensor((1, 32, 1, 64), dt, 74)
        a.view(-1)[-3 * 64:] = float("nan")
        b.view(-1)[-1] = float("inf")
        for al in (1.0, 1.7):
            ref = en.add(a, b, alpha=al)
            ref_sub = en.sub(a, b, alpha=al)
            with flag_gems.use_gems():
                got = torch.add(a, b, alpha=al)
                got_sub = torch.sub(a, b, alpha=al)
            _assert_same(ref, got)
            _assert_same(ref_sub, got_sub)


def test_rep_noncontig_small_falls_back():
    """A strided periodic operand keeps the generic answer."""
    import torch

    flag_gems = _spacemit()
    wide = _np_tensor((1, 32, 1, 128), torch.bfloat16, 57)
    b = wide[..., ::2]
    a = _np_tensor((2, 32, 1024, 64), torch.bfloat16, 58)
    ref = torch.add(a, b)
    with flag_gems.use_gems():
        got = torch.add(a, b)
    _assert_same(ref, got)


def test_rep_gate():
    import torch

    bf = _bin_mod()
    a = torch.empty(2, 32, 1024, 64, dtype=torch.bfloat16)
    b = torch.empty(1, 32, 1, 64, dtype=torch.bfloat16)
    assert bf._as_bc_rep_try(a, b, 0) is not None
    assert bf._as_bc_rep_try(a, b, 1) is not None
    # last dim outside the narrow set
    assert (
        bf._as_bc_rep_try(
            torch.empty(2, 32, 1024, 128, dtype=torch.bfloat16),
            torch.empty(1, 32, 1, 128, dtype=torch.bfloat16),
            0,
        )
        is None
    )
    # neither operand is the dense output
    assert (
        bf._as_bc_rep_try(
            torch.empty(2, 32, 1, 64, dtype=torch.bfloat16),
            torch.empty(1, 32, 1024, 64, dtype=torch.bfloat16),
            0,
        )
        is None
    )
    # below the size floor
    assert (
        bf._as_bc_rep_try(
            torch.empty(2, 32, 16, 64, dtype=torch.bfloat16),
            torch.empty(1, 32, 1, 64, dtype=torch.bfloat16),
            0,
        )
        is None
    )
    # integer dtypes stay on the generic path
    assert (
        bf._as_bc_rep_try(
            torch.ones(2, 32, 1024, 64, dtype=torch.int32),
            torch.ones(1, 32, 1, 64, dtype=torch.int32),
            0,
        )
        is None
    )


def test_rep_kill_switch():
    import os

    import torch

    flag_gems = _spacemit()
    a = _np_tensor((2, 32, 1024, 64), torch.bfloat16, 59)
    b = _np_tensor((1, 32, 1, 64), torch.bfloat16, 60)
    ref = torch.add(a, b)
    old = os.environ.get("FLAGGEMS_SPACEMIT_AS_BC_REP")
    os.environ["FLAGGEMS_SPACEMIT_AS_BC_REP"] = "0"
    try:
        with flag_gems.use_gems():
            got = torch.add(a, b)
    finally:
        if old is None:
            os.environ.pop("FLAGGEMS_SPACEMIT_AS_BC_REP", None)
        else:
            os.environ["FLAGGEMS_SPACEMIT_AS_BC_REP"] = old
    _assert_same(ref, got)


# --- wave223: alpha != 1 on the broadcast paths ------------------------------
#
# The fast paths must reproduce the generic elemwise_nested answer bit for bit
# (f32 alpha, one rounding).  aten is NOT the oracle here: its f16/bf16 kernel
# rounds alpha to the element dtype first, so on f16/bf16 it differs from the
# generic path by 1 ulp on ~30% of the elements (probe w223/16), and its f32
# scalar tail contracts into an fma per thread chunk (probe w223/11).

ALPHA_PAIRS = [
    ((2048, 2048), (1, 2048)),             # fold path, row vector
    ((2048, 2048), (2048, 1)),             # fold path, column vector
    ((1024, 3008), (1, 3008)),             # fold path, masked width
    ((2, 32, 1024, 64), (1, 32, 1, 64)),   # periodic path
    ((2, 32, 1023, 64), (1, 32, 1, 64)),   # periodic path, masked tail (wave225)
    ((2, 32, 1024, 16), (1, 32, 1, 16)),   # periodic path, narrower
    ((4096, 64), (1, 64)),                 # rank-2 row vector
]
ALPHAS = [2.0, 3.0, 0.5, -1.5, 0.0, 1.7]


@pytest.fixture()
def _t8():
    """The probes behind the gates ran at 8 threads."""
    import torch

    old = torch.get_num_threads()
    torch.set_num_threads(8)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("ash,bsh", ALPHA_PAIRS)
def test_alpha_bcast_bits(ash, bsh, dtype, _t8):
    """x +/- y*alpha on the fold and periodic paths, bits against the generic
    path they replace."""
    import torch

    from flag_gems.runtime.backend._spacemit.ops import elemwise_nested as en

    flag_gems = _spacemit()
    dt = getattr(torch, dtype)
    a = _np_tensor(ash, dt, 61)
    b = _np_tensor(bsh, dt, 62)
    for al in ALPHAS:
        ref_add = en.add(a, b, alpha=al)
        ref_sub = en.sub(a, b, alpha=al)
        with flag_gems.use_gems():
            got_add = torch.add(a, b, alpha=al)
            got_sub = torch.sub(a, b, alpha=al)
            got_subtract = torch.subtract(a, b, alpha=al)
        _assert_same(ref_add, got_add)
        _assert_same(ref_sub, got_sub)
        _assert_same(ref_sub, got_subtract)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_alpha_operand_order(dtype, _t8):
    """The small operand can be the first argument: torch scales the second
    one, so sub is not symmetric and the scaled operand changes sides."""
    import torch

    from flag_gems.runtime.backend._spacemit.ops import elemwise_nested as en

    flag_gems = _spacemit()
    dt = getattr(torch, dtype)
    small = _np_tensor((1, 32, 1, 64), dt, 63)
    big = _np_tensor((2, 32, 1024, 64), dt, 64)
    for al in (2.0, -1.5):
        ref_add = en.add(small, big, alpha=al)
        ref_sub = en.sub(small, big, alpha=al)
        with flag_gems.use_gems():
            got_add = torch.add(small, big, alpha=al)
            got_sub = torch.sub(small, big, alpha=al)
        _assert_same(ref_add, got_add)
        _assert_same(ref_sub, got_sub)
    # fold path with the small operand first
    row = _np_tensor((1, 2048), dt, 65)
    plane = _np_tensor((2048, 2048), dt, 66)
    ref = en.sub(row, plane, alpha=2.0)
    with flag_gems.use_gems():
        got = torch.sub(row, plane, alpha=2.0)
    _assert_same(ref, got)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_alpha_inplace_and_out(dtype, _t8):
    import torch

    from flag_gems.runtime.backend._spacemit.ops import elemwise_nested as en

    flag_gems = _spacemit()
    dt = getattr(torch, dtype)
    a = _np_tensor((2, 32, 1024, 64), dt, 67)
    b = _np_tensor((1, 32, 1, 64), dt, 68)
    ref_add = en.add(a, b, alpha=2.0)
    ref_sub = en.sub(a, b, alpha=3.0)
    out = torch.zeros_like(a)
    x = a.clone()
    y = a.clone()
    with flag_gems.use_gems():
        x.add_(b, alpha=2.0)
        y.sub_(b, alpha=3.0)
        got = torch.add(a, b, alpha=2.0, out=out)
    _assert_same(ref_add, x)
    _assert_same(ref_sub, y)
    assert got is out
    _assert_same(ref_add, out)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_alpha_specials(dtype, _t8):
    """alpha 0 turns inf into NaN; every special must round-trip bit-exactly."""
    import torch

    from flag_gems.runtime.backend._spacemit.ops import elemwise_nested as en

    flag_gems = _spacemit()
    dt = getattr(torch, dtype)
    vals = torch.tensor(
        [float("nan"), float("inf"), -float("inf"), 0.0, -0.0, 1.0, -1.0, 2.0,
         1.0009765625, 7.0, 0.5, -0.5, 3.0, 1e-8, -3.0, 65504.0],
        dtype=torch.float32,
    ).to(dt)
    a = vals.repeat_interleave(16).reshape(16, 16).repeat(1024, 1)
    b = vals.reshape(1, 16)
    for al in (2.0, 0.0, -1.0, 0.5, 1.7):
        ref_add = en.add(a, b, alpha=al)
        ref_sub = en.sub(a, b, alpha=al)
        with flag_gems.use_gems():
            got_add = torch.add(a, b, alpha=al)
            got_sub = torch.sub(a, b, alpha=al)
        _assert_same(ref_add, got_add)
        _assert_same(ref_sub, got_sub)


def test_alpha_gate():
    import torch

    bf = _bin_mod()
    a32 = torch.empty(2, 32, 1024, 64, dtype=torch.float32)
    b32 = torch.empty(1, 32, 1, 64, dtype=torch.float32)
    assert bf._as_bc_rep_try(a32, b32, 0, alpha=2.0) is not None
    assert bf._as_bc_rep_try(a32, b32, 1, alpha=-1.5) is not None
    for dt in (torch.float16, torch.bfloat16):
        a = a32.to(dt)
        b = b32.to(dt)
        assert bf._as_bc_rep_try(a, b, 0, alpha=2.0) is not None
        assert bf._as_bc_rep_try(a, b, 0, alpha=1.7) is not None
    wide = torch.empty(4096, 4096, dtype=torch.float32)
    row = torch.empty(1, 4096, dtype=torch.float32)
    assert bf._as_bc_try(wide, row, 0, alpha=2.0) is not None
    for dt in (torch.float16, torch.bfloat16):
        assert bf._as_bc_try(wide.to(dt), row.to(dt), 0, alpha=1.7) is not None
    # f32 alpha keeps the wave223 width rule: a fold whose column block is not
    # 16-lane aligned (or whose length is not a 1024-multiple) stays generic
    f32_odd = torch.empty(1024, 3000, dtype=torch.float32)
    row_odd = torch.empty(1, 3000, dtype=torch.float32)
    assert bf._as_bc_try(f32_odd, row_odd, 0) is not None
    assert bf._as_bc_try(f32_odd, row_odd, 0, alpha=1.7) is None
    assert bf._as_bc_try(f32_odd.to(torch.float16), row_odd.to(torch.float16),
                         0, alpha=1.7) is not None


def test_alpha_f32_odd_width_falls_back(_t8):
    """The f32 width rule above must fall back without changing an answer."""
    import torch

    from flag_gems.runtime.backend._spacemit.ops import elemwise_nested as en

    flag_gems = _spacemit()
    a = _np_tensor((1024, 3000), torch.float32, 71)
    b = _np_tensor((1, 3000), torch.float32, 72)
    ref = en.add(a, b, alpha=1.7)
    ref_sub = en.sub(a, b, alpha=1.7)
    with flag_gems.use_gems():
        got = torch.add(a, b, alpha=1.7)
        got_sub = torch.sub(a, b, alpha=1.7)
    _assert_same(ref, got)
    _assert_same(ref_sub, got_sub)


def test_alpha_huge_alpha_matches_generic(_t8):
    """f16 cannot hold 1e30 but the stack never raised for it: the generic path
    computes with the f32 alpha and so must the fast path."""
    import torch

    from flag_gems.runtime.backend._spacemit.ops import elemwise_nested as en

    flag_gems = _spacemit()
    a = _np_tensor((2, 32, 1024, 64), torch.float16, 69)
    b = _np_tensor((1, 32, 1, 64), torch.float16, 70)
    for al in (1e30, -1e30):
        ref = en.add(a, b, alpha=al)
        with flag_gems.use_gems():
            got = torch.add(a, b, alpha=al)
        _assert_same(ref, got)
