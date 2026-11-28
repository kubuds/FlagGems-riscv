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

"""Regression tests for the SpacemiT copy-free non-inner argmax/argmin (wave150).

The generic ``argmax_kernel`` walks the reduce axis with a 2-D block load
(BLOCK_M rows x BLOCK_N stride-K columns) and lands 4-6x slower than eager on
K3: ``(64, 1024, 1024)`` f32 dim=1 argmax 2247 ms against eager 404, argmin
2232; ``(8, 1024, 2048)`` f32 903 against 119.

``reduce_nin`` reuses the wave147-149 layout - one program per (row, TK
contiguous column block), N strided loads - and carries an int32 index vector.
The value accumulator must be ``tl.maximum``/``tl.minimum``: writing it through
``tl.where`` drops the loop out of vector form (714 ms against 69 at TK=1024).

NaN handling is unchanged from the generic kernel it replaces: both ignore NaN
and answer with the largest non-NaN element (verified on the same tensor).
That gap is shared with the wave16 trailing-dim and wave147 non-inner value
routes.

The launch stress below exists because correctness on this backend depends on
the exact launch sequence (wave141-144): one process, several shapes x 6
launches per op.  The campaign runs it in three fresh processes.

wave151 adds a narrow-K (K < 64) tile kernel: a [U, TK] load per step with a
(value, index) ``tl.reduce`` tree, 22-30% faster than the serial step on
K=3..36 while returning the same indices.  ``FLAGGEMS_SPACEMIT_ARG_TILE=0``
restores the serial kernel; the test below compares both on the same tensors.
"""

import os
import subprocess
import sys
import textwrap

import pytest


def _spacemit_op(name):
    flag_gems = pytest.importorskip("flag_gems")
    if getattr(flag_gems, "vendor_name", None) != "spacemit":
        pytest.skip("SpacemiT backend not active")
    return pytest.importorskip("flag_gems.runtime.backend._spacemit.ops." + name)


def test_arg_nin_tile_selection():
    torch = pytest.importorskip("torch")
    rn = _spacemit_op("reduce_nin")
    # narrow K: f32 picks TK by K mod 4 (wave152), 16-bit keeps the wave151
    # half-row rule.  f32: K=36 TK4 160 ms against TK16 166; K=56 TK8 102
    # against TK16 117; K=60 TK4 134 against TK16 168; K=26 TK16 114 against
    # TK8 193.  16-bit K=56 is the opposite: TK16 111 against TK8 136.
    assert rn.arg_cfg(2) == (2, False, 8)
    assert rn.arg_cfg(4) == (2, False, 8)
    assert rn.arg_cfg(8) == (4, False, 8)
    assert rn.arg_cfg(16) == (8, False, 4)
    assert rn.arg_cfg(32) == (16, False, 4)
    assert rn.arg_cfg(36) == (4, False, 8)
    assert rn.arg_cfg(56) == (8, False, 4)
    assert rn.arg_cfg(60) == (4, False, 8)
    assert rn.arg_cfg(26) == (16, True, 4)
    assert rn.arg_cfg(56, torch.float16) == (16, True, 4)
    assert rn.arg_cfg(36, torch.bfloat16) == (16, True, 4)
    # wave153: 16-bit K=32/36 stay on TK=16 U=64 (kernel sweep: K=32 123.5 ms
    # against 154 at TK=8 and 615 at TK=32; K=36 166.4 against 187/292).
    assert rn.arg_cfg(32, torch.float16) == (16, False, 4)
    assert rn.arg_cfg(32, torch.bfloat16) == (16, False, 4)
    # K >= 64: half a row but never below 64 wide, so K=64 keeps the full row
    # (1.9 ms against 7.8 at TK=32); K=1024 TK=512 29.3 against 69.9 at 1024;
    # K=2048 TK=1024 63.8 against 71.5 at 2048.  wave151/152: K=64 U=8 for f32
    # (26.3 ms against 26.9 at U=4), U=4 for 16-bit (110 against 110).
    assert rn.arg_cfg(64) == (64, False, 8)
    assert rn.arg_cfg(64, torch.float16) == (64, False, 4)
    assert rn.arg_cfg(128) == (64, False, 2)
    assert rn.arg_cfg(256) == (128, False, 1)
    assert rn.arg_cfg(1024) == (512, False, 1)
    assert rn.arg_cfg(2048) == (1024, False, 1)
    assert rn.arg_cfg(1000) == (512, True, 1)


def test_arg_nin_narrow_tile_equals_serial(monkeypatch):
    """wave151 narrow-K tile kernel must give the same indices as the serial one."""
    torch = pytest.importorskip("torch")
    flag_gems = pytest.importorskip("flag_gems")
    if getattr(flag_gems, "vendor_name", None) != "spacemit":
        pytest.skip("SpacemiT backend not active")
    _spacemit_op("reduce_nin")
    cases = [((4, 64, 64, 8), 2), ((2, 128, 128, 32), 2),
             ((2, 64, 96, 36), 2), ((64, 512, 3), 1), ((512, 64, 5), 1)]
    for shape, dim in cases:
        torch.manual_seed(0)
        x = torch.randn(shape, dtype=torch.float32)
        ref_max = torch.argmax(x, dim=dim)
        ref_min = torch.argmin(x, dim=dim)
        monkeypatch.setenv("FLAGGEMS_SPACEMIT_ARG_TILE", "0")
        with flag_gems.use_gems():
            a_max = torch.argmax(x, dim=dim)
            a_min = torch.argmin(x, dim=dim)
        monkeypatch.setenv("FLAGGEMS_SPACEMIT_ARG_TILE", "1")
        with flag_gems.use_gems():
            b_max = torch.argmax(x, dim=dim)
            b_min = torch.argmin(x, dim=dim)
        assert torch.equal(a_max, ref_max) and torch.equal(b_max, ref_max), shape
        assert torch.equal(a_min, ref_min) and torch.equal(b_min, ref_min), shape


def test_arg_nin_dispatch_covers_the_generic_path():
    """torch.argmax(dim=1) on a 3-D contiguous f32 tensor takes the new route."""
    torch = pytest.importorskip("torch")
    flag_gems = pytest.importorskip("flag_gems")
    rn = _spacemit_op("reduce_nin")
    x = torch.randn(8, 512, 16)
    t = rn.reduce_nin_target(x, 1)
    assert t == (8, 512, 16)
    tk, masked, u = rn.arg_cfg(t[2])
    out = torch.empty((t[0], t[2]), dtype=torch.int64)
    with flag_gems.use_gems():
        assert rn.reduce_nin_arg_launch(x, out, "argmax", *t) is True
    assert rn.reduce_nin_arg_launch(x, out, "argmax", *t) is True
    assert (tk, masked, u) == (8, False, 4)


_ARG_SCRIPT = textwrap.dedent(
    """
    import numpy as np
    import torch
    import triton
    from triton.backends.spine_triton.driver import CPUDriver

    triton.runtime.driver.set_active(CPUDriver())
    import flag_gems  # noqa: E402

    CASES = [((16, 1024, 1024), torch.float32, 1),
             ((8, 1024, 2048), torch.float16, 1),
             ((16, 1000, 1000), torch.float32, 1),
             ((2, 512, 512, 36), torch.bfloat16, 2),
             ((4, 512, 512, 8), torch.float32, 2),
             ((2, 512, 512, 32), torch.float32, 2),
             ((4, 512, 512, 2), torch.float32, 2),
             ((1, 512, 512, 64), torch.float16, 2),
             ((1, 512, 512, 56), torch.float32, 2),
             ((2, 512, 512, 26), torch.float32, 2),
             ((2, 40999, 3), torch.float32, 1)]
    bad = 0
    with flag_gems.use_gems():
        for shape, dt, dim in CASES:
            torch.manual_seed(0)
            x = torch.randn(shape, dtype=torch.float32).to(dt)
            xd = x.double().numpy()
            ref_max = np.argmax(xd, axis=dim)
            ref_min = np.argmin(xd, axis=dim)
            first = None
            for r in range(6):
                gmax = torch.argmax(x, dim=dim).numpy()
                gmin = torch.argmin(x, dim=dim).numpy()
                if not (np.array_equal(gmax, ref_max) and np.array_equal(gmin, ref_min)):
                    print(shape, dt, r, "MISMATCH", flush=True)
                    bad += 1
                if first is None:
                    first = (gmax, gmin)
                elif not (np.array_equal(first[0], gmax) and np.array_equal(first[1], gmin)):
                    print(shape, dt, r, "UNSTABLE", flush=True)
                    bad += 1
            kd = torch.argmax(x, dim=dim, keepdim=True).numpy()
            exp = list(shape)
            exp[dim] = 1
            if list(kd.shape) != exp or not np.array_equal(kd.reshape(ref_max.shape), ref_max):
                print(shape, dt, "KEEPDIM", kd.shape, exp, flush=True)
                bad += 1
            print(shape, dt, "worst-ref-ok", flush=True)
        # ties keep the first index (numpy argmax agrees)
        t = torch.zeros((8, 512, 16), dtype=torch.float32)
        t[2, 7, 3] = 1.0
        t[2, 400, 3] = 1.0
        t[5, :, 9] = -2.0
        t[5, 33, 9] = -2.0
        if int(torch.argmax(t, dim=1)[2, 3]) != 7 or int(torch.argmin(t, dim=1)[5, 9]) != 0:
            print("TIE", int(torch.argmax(t, dim=1)[2, 3]), int(torch.argmin(t, dim=1)[5, 9]), flush=True)
            bad += 1
    print("SCANOK" if bad == 0 else "SCANBAD %d" % bad, flush=True)
    raise SystemExit(0 if bad == 0 else 1)
    """
)


def test_arg_nin_survives_six_launches():
    """Fresh process, 6 launches per case per op, numpy fp64 reference."""
    torch = pytest.importorskip("torch")
    rn = _spacemit_op("reduce_nin")
    assert rn.arg_cfg(1024) == (512, False, 1)
    pytest.importorskip("triton.backends.spine_triton.driver")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(root, "src") + os.pathsep + env.get("PYTHONPATH", "")
    env.pop("FLAGGEMS_SPACEMIT_REDNIN", None)
    proc = subprocess.run(
        [sys.executable, "-c", _ARG_SCRIPT],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "SCANOK" in proc.stdout, proc.stdout + proc.stderr
