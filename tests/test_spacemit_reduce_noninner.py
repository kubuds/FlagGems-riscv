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

"""Regression tests for the SpacemiT copy-free non-inner amax/amin/norm (wave147).

A non-last reduce in the generic route runs ``dim_compress`` first - a permute +
contiguous copy of the whole tensor - and under ``use_gems()`` that copy runs at
43 MB/s on the gems copy kernel, so the copy alone cost more than the eager op:
``(64, 1024, 1024)`` f32 dim=1 amax was 2551-5736 ms against eager 157, and
``(2, 512, 4096)`` (4 MB!) was 402-6956 ms against eager 6.0.

``reduce_nin`` reads the original layout instead: one program per (row block, TK
column block), N strided loads of TK contiguous elements, f32 accumulator.  The
masked variant covers K without a 128-wide divisor (1000, 999).  wave149 adds
row unrolling (U rows per iteration, U=8/4/2/1 by tile width) and an f64 outer
accumulator for f32 sums over axes longer than 4096.

The launch stress below exists because correctness on this backend depends on
the exact launch sequence (wave141-144): one process, several shapes x 6
launches per op.  The campaign runs it in three fresh processes.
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


def test_reduce_nin_tile_selection():
    torch = pytest.importorskip("torch")
    rn = _spacemit_op("reduce_nin")
    # f32 min(K, 2048); 16-bit clamp(K//2, 256, 2048); power-of-two divisors
    assert rn._tile(1024, torch.float32) == 1024
    assert rn._tile(2048, torch.float32) == 2048
    assert rn._tile(16384, torch.float32) == 2048
    assert rn._tile(4096, torch.float32) == 2048
    assert rn._tile(1024, torch.float16) == 512
    assert rn._tile(4096, torch.bfloat16) == 2048
    assert rn._tile(512, torch.float16) == 256
    # K without a 128-wide divisor -> masked twin, not dim_compress
    assert rn.nin_cfg(1000, torch.float32) == (512, True)
    assert rn.nin_cfg(999, torch.bfloat16) == (512, True)
    # wave148: narrow K follows the half-row rule clamp(floor_pow2(K/2), 2, 16)
    assert rn.nin_cfg(2, torch.float32) == (2, False)
    assert rn.nin_cfg(4, torch.float16) == (2, False)
    assert rn.nin_cfg(6, torch.float32) == (2, False)
    assert rn.nin_cfg(8, torch.float32) == (4, False)
    assert rn.nin_cfg(12, torch.bfloat16) == (4, False)
    assert rn.nin_cfg(24, torch.float32) == (8, False)
    assert rn.nin_cfg(32, torch.float16) == (16, False)
    assert rn.nin_cfg(36, torch.float32) == (16, True)
    assert rn.nin_cfg(48, torch.float32) == (16, False)
    assert rn.nin_cfg(56, torch.float16) == (16, True)
    # K >= 64 keeps the wave147 tiers; wave149 gives 16-bit K in [64, 128)
    # a half row (full row was 172.6 ms at K=64)
    assert rn.nin_cfg(64, torch.float32) == (64, False)
    assert rn.nin_cfg(64, torch.float16) == (32, False)
    assert rn.nin_cfg(96, torch.bfloat16) == (32, False)
    assert rn.nin_cfg(128, torch.float16) == (128, False)
    assert rn.nin_cfg(128, torch.float32) == (128, False)
    assert rn.nin_cfg(1000, torch.float32) == (512, True)
    # wave149 unroll rule: 8 (TK<=8), 4 (TK<=64), 2 (16-bit sums, TK>=128), 1
    assert rn.nin_unroll(4, torch.float32, False) == 8
    assert rn.nin_unroll(16, torch.float32, False) == 4
    assert rn.nin_unroll(64, torch.bfloat16, True) == 4
    assert rn.nin_unroll(128, torch.float16, True) == 2
    assert rn.nin_unroll(128, torch.float32, True) == 1
    assert rn.nin_unroll(2048, torch.float16, False) == 1


def test_reduce_nin_target_shapes():
    torch = pytest.importorskip("torch")
    rn = _spacemit_op("reduce_nin")
    x = torch.empty(64, 1024, 1024)
    assert rn.reduce_nin_target(x, 1) == (64, 1024, 1024)
    assert rn.reduce_nin_target(x, -2) == (64, 1024, 1024)
    y = torch.empty(4, 2048, 2048, 8)
    assert rn.reduce_nin_target(y, 1) == (4, 2048, 16384)
    # wave148: a trailing width of 8 now rides the narrow-K route
    assert rn.reduce_nin_target(y, 2) == (8192, 2048, 8)
    assert rn.reduce_nin_target(torch.empty(2, 64, 64, 1), 2) is None
    # last dim / 1-D / flat are out of scope
    assert rn.reduce_nin_target(y, 3) is None
    assert rn.reduce_nin_target(torch.empty(4096, 4096), 1) is None
    assert rn.reduce_nin_target(torch.empty(65536), 0) is None
    # non-contiguous input is left alone
    z = torch.empty(64, 1024, 2048).transpose(1, 2)
    assert rn.reduce_nin_target(z, 1) is None
    # tiny tensors are left alone
    assert rn.reduce_nin_target(torch.empty(2, 8, 64), 1) is None


_NIN_SCRIPT = textwrap.dedent(
    """
    import numpy as np
    import torch
    import triton
    from triton.backends.spine_triton.driver import CPUDriver

    triton.runtime.driver.set_active(CPUDriver())
    import flag_gems  # noqa: E402

    CASES = [((16, 1024, 1024), torch.float32, 1), ((8, 1024, 2048), torch.float16, 1),
             ((16, 1000, 1000), torch.float32, 1), ((16, 999, 999), torch.bfloat16, 1),
             ((1024, 4096), torch.float32, 0)]
    TOL = {torch.float32: 1e-5, torch.float16: 6e-4, torch.bfloat16: 5e-3}
    bad = 0
    with flag_gems.use_gems():
        for shape, dt, dim in CASES:
            torch.manual_seed(0)
            x = torch.randn(shape, dtype=torch.float32).to(dt)
            xd = x.double().numpy()
            ref = {
                "amax": xd.max(axis=dim),
                "amin": xd.min(axis=dim),
                "norm": np.sqrt((xd * xd).sum(axis=dim)),
            }
            worst = {"amax": 0.0, "amin": 0.0, "norm": 0.0}
            for r in range(6):
                got = {
                    "amax": torch.amax(x, dim=dim).double().numpy(),
                    "amin": torch.amin(x, dim=dim).double().numpy(),
                    "norm": torch.norm(x, p=2, dim=dim).double().numpy(),
                }
                for name, o in got.items():
                    if np.isnan(o).any() or np.isinf(o).any():
                        print(shape, name, r, "NAN", flush=True)
                        bad += 1
                        continue
                    rel = float(np.abs(o - ref[name]).max()) / max(
                        1e-30, float(np.abs(ref[name]).max())
                    )
                    worst[name] = max(worst[name], rel)
                    if not (rel < TOL[dt]):
                        print(shape, name, r, "rel %.2e" % rel, flush=True)
                        bad += 1
            print(shape, "worst", {k: "%.2e" % v for k, v in worst.items()}, flush=True)
    print("SCANOK" if bad == 0 else "SCANBAD %d" % bad, flush=True)
    raise SystemExit(0 if bad == 0 else 1)
    """
)


def test_reduce_nin_survives_six_launches():
    """Fresh process, 6 launches per case per op, numpy fp64 reference."""
    torch = pytest.importorskip("torch")
    rn = _spacemit_op("reduce_nin")
    assert rn.nin_cfg(1000, torch.float32) == (512, True)
    pytest.importorskip("triton.backends.spine_triton.driver")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(root, "src") + os.pathsep + env.get("PYTHONPATH", "")
    env.pop("FLAGGEMS_SPACEMIT_REDNIN", None)
    proc = subprocess.run(
        [sys.executable, "-c", _NIN_SCRIPT],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=1200,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "SCANOK" in proc.stdout, proc.stdout + proc.stderr


# wave148: narrow trailing dims (K < 64) and the non-inner ord=1 / +-inf
# orders.  (4,256,256,8) is the same family as the 537 MB (4,2048,2048,8)
# case that motivated the narrow route, scaled down to test size.
_NIN_NARROW_SCRIPT = textwrap.dedent(
    """
    import numpy as np
    import torch
    import triton
    from triton.backends.spine_triton.driver import CPUDriver

    triton.runtime.driver.set_active(CPUDriver())
    import flag_gems  # noqa: E402

    CASES = [((4, 256, 256, 8), torch.float32, 2), ((2, 256, 256, 8), torch.float16, 2),
             ((2, 256, 256, 36), torch.float32, 2), ((2, 256, 256, 56), torch.bfloat16, 2),
             ((16, 256, 512), torch.float32, 1), ((8, 512, 256), torch.float16, 1),
             ((2, 40999, 3), torch.float32, 1), ((4, 8192, 128), torch.float32, 1)]
    TOL = {torch.float32: 2e-5, torch.float16: 1e-3, torch.bfloat16: 8e-3}
    bad = 0
    with flag_gems.use_gems():
        for shape, dt, dim in CASES:
            torch.manual_seed(0)
            x = torch.randn(shape, dtype=torch.float32).to(dt)
            xd = x.double().numpy()
            xa = np.abs(xd)
            ref = {
                "amax": xd.max(axis=dim),
                "amin": xd.min(axis=dim),
                "p2": np.sqrt((xd * xd).sum(axis=dim)),
                "p1": xa.sum(axis=dim),
                "pinf": xa.max(axis=dim),
                "pninf": xa.min(axis=dim),
            }
            worst = {k: 0.0 for k in ref}
            for r in range(6):
                got = {
                    "amax": torch.amax(x, dim=dim).double().numpy(),
                    "amin": torch.amin(x, dim=dim).double().numpy(),
                    "p2": torch.norm(x, p=2, dim=dim).double().numpy(),
                    "p1": torch.norm(x, p=1, dim=dim).double().numpy(),
                    "pinf": torch.linalg.vector_norm(
                        x, ord=float("inf"), dim=dim
                    ).double().numpy(),
                    "pninf": torch.linalg.vector_norm(
                        x, ord=float("-inf"), dim=dim
                    ).double().numpy(),
                }
                for name, o in got.items():
                    if np.isnan(o).any() or np.isinf(o).any():
                        print(shape, name, r, "NAN", flush=True)
                        bad += 1
                        continue
                    rel = float(np.abs(o - ref[name]).max()) / max(
                        1e-30, float(np.abs(ref[name]).max())
                    )
                    worst[name] = max(worst[name], rel)
                    if not (rel < TOL[dt]):
                        print(shape, name, r, "rel %.2e" % rel, flush=True)
                        bad += 1
            print(shape, "worst", {k: "%.2e" % v for k, v in worst.items()}, flush=True)
    print("SCANOK" if bad == 0 else "SCANBAD %d" % bad, flush=True)
    raise SystemExit(0 if bad == 0 else 1)
    """
)


def test_reduce_nin_long_f32_axis_accuracy():
    """Long f32 axes ride the fast route with the f64 outer accumulator.

    wave148 needed a guard here: the single-pass f32 accumulator drifted to
    6.9e-6 relative on (200, 40999, 3) dim=1 ord=2, over the 1.3e-6 norm
    contract.  wave149 keeps the fast route with a two-level accumulator (f32
    part of at most U rows, f64 outer), which measured 3.7e-8.
    """
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    rn = _spacemit_op("reduce_nin")
    torch.manual_seed(0)
    x = torch.randn(2, 40999, 3)
    out = torch.empty(2, 3)
    assert rn.reduce_nin_launch(x, out, "ssq", 2, 40999, 3) is True
    assert rn.reduce_nin_launch(x, out, "abssum", 2, 40999, 3) is True
    # exact ops are unaffected
    assert rn.reduce_nin_launch(x, out, "max", 2, 40999, 3) is True
    # masked f32 sum over a long axis (K=999 has no 128-wide divisor)
    y = torch.randn(2, 8192, 999)
    outy = torch.empty(2, 999)
    assert rn.reduce_nin_launch(y, outy, "ssq", 2, 8192, 999) is True
    rn.reduce_nin_launch(y, outy, "ssq", 2, 8192, 999)
    xd = y.numpy().astype(np.float64)
    ref = np.sqrt((xd * xd).sum(axis=1))
    rel = float(np.abs(outy.numpy() - ref).max() / np.abs(ref).max())
    assert rel < 1e-6, "masked long-axis ssq rel %.2e" % rel
    # N at the limit still rides the fast route
    z = torch.randn(2, 4096, 256)
    assert rn.reduce_nin_launch(z, torch.empty(2, 256), "ssq", 2, 4096, 256) is True


def test_reduce_nin_narrow_and_ord_launch_stress():
    """Fresh process: narrow K (8/36/56), 16-bit K=64, long f32 axes, ord=1/+-inf."""
    torch = pytest.importorskip("torch")
    rn = _spacemit_op("reduce_nin")
    assert rn.nin_cfg(8, torch.float32) == (4, False)
    assert rn.nin_cfg(36, torch.float32) == (16, True)
    assert rn.reduce_nin_target(torch.empty(4, 256, 256, 8), 2) == (1024, 256, 8)
    pytest.importorskip("triton.backends.spine_triton.driver")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(root, "src") + os.pathsep + env.get("PYTHONPATH", "")
    env.pop("FLAGGEMS_SPACEMIT_REDNIN", None)
    proc = subprocess.run(
        [sys.executable, "-c", _NIN_NARROW_SCRIPT],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=1200,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "SCANOK" in proc.stdout, proc.stdout + proc.stderr
