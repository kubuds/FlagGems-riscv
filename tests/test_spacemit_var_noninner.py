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

"""Regression tests for the SpacemiT copy-free middle-axis var/std/var_mean
(wave146).

``var(x, dim=d)`` with ``d`` neither the first nor the last axis used to fall
through to the generic route, which pays ``dim_compress`` first - a permute +
contiguous copy of the whole tensor - and under ``use_gems()`` that copy runs
on the gems copy kernel at 43 MB/s: ``(64, 1024, 1024)`` f32 dim=1 cost 5775 ms
against 563 ms for eager torch (var_mean 5769 vs 536, f16 830 vs 210,
``(8, 4096, 4096)`` f32 12489 vs 1829).  ``_var_nin_kernel`` reads the original
layout instead - one program per (row block, TK column block), a mean pass and
a squared-deviation pass over N strided loads of TK contiguous elements, both
f32-accumulated.  ``_var_nin_kernel_m`` is the masked twin for K without a
128-wide divisor (``(16, 1000, 1000)`` 685 -> 33 ms).

The mean store inside the kernel is NOT optional: without it the compiler drops
the mean-pass accumulator out of vector form and the second pass goes per-lane
(38.4 -> 122.1 ms on (64,1024,1024) f32).  var/std pass a scratch f32 slab.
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


def test_vnin_cfg_rules():
    torch = pytest.importorskip("torch")
    vf = _spacemit_op("var_fast")
    # 128-wide divisor exists -> mask-free kernel
    assert vf._vnin_cfg(1024, torch.float32) == (1024, False)
    assert vf._vnin_cfg(4096, torch.float32) == (1024, False)
    assert vf._vnin_cfg(1024, torch.float16) == (512, False)
    assert vf._vnin_cfg(512, torch.bfloat16) == (512, False)
    assert vf._vnin_cfg(256, torch.bfloat16) == (256, False)
    # no 128 divisor -> masked, never wider than next_pow2(K): a single
    # mostly-masked block measured 3x slower (K=1000 at TK=1024: 102.7 ms)
    assert vf._vnin_cfg(1000, torch.float32) == (512, True)
    assert vf._vnin_cfg(999, torch.float32) == (512, True)
    assert vf._vnin_cfg(3000, torch.float32) == (1024, True)
    # below 128 lanes there is no vector width worth it - fall through
    assert vf._vnin_cfg(8, torch.float32) is None
    assert vf._vnin_cfg(100, torch.float32) is None


def test_vnin_target_takes_middle_dims_only():
    torch = pytest.importorskip("torch")
    vr = _spacemit_op("var")
    x = torch.randn(8, 512, 1024)
    assert vr._nin_target(x, 1) == (8, 512, 1024)
    assert vr._nin_target(x, [1]) == (8, 512, 1024)
    assert vr._nin_target(x, 0) is None  # _col_target's job
    assert vr._nin_target(x, 2) is None  # trailing
    assert vr._nin_target(x, [0, 1]) is None  # multi-dim: generic
    assert vr._nin_target(torch.randn(512, 1024), 0) is None  # 2-D col
    assert vr._nin_target(x.transpose(0, 1).contiguous().transpose(0, 1), 1) is None


_VNIN_SCRIPT = textwrap.dedent(
    """
    import numpy as np
    import torch
    import triton
    from triton.backends.spine_triton.driver import CPUDriver

    triton.runtime.driver.set_active(CPUDriver())
    import flag_gems  # noqa: E402

    CASES = [
        ("var", (64, 1024, 1024), torch.float32, 1, {}),
        ("var_mean", (64, 1024, 1024), torch.float32, 1, {}),
        ("std", (64, 1024, 1024), torch.float32, 1, {}),
        ("var", (64, 1024, 1024), torch.float32, 1, {"keepdim": True}),
        ("var", (16, 1024, 1024), torch.float32, 1, {"correction": 0}),
        ("var", (32, 1024, 1024), torch.float16, 1, {}),
        ("var_mean", (32, 1024, 1024), torch.bfloat16, 1, {}),
        ("var", (16, 1000, 1000), torch.float32, 1, {}),
        ("var", (16, 999, 999), torch.float32, 1, {}),
        ("var_mean", (2, 1000, 8), torch.float32, 1, {}),
    ]
    bad = 0
    for opname, shape, dt, dim, kw in CASES:
        torch.manual_seed(0)
        x = torch.randn(shape, dtype=dt)
        xd = x.double().numpy()
        corr = float(kw.get("correction", 1.0))
        n = xd.shape[dim]
        rm = xd.mean(axis=dim)
        rv = ((xd - np.expand_dims(rm, dim)) ** 2).sum(axis=dim) / (n - corr)
        if opname == "std":
            rv = np.sqrt(rv)
        tol = 3e-5 if dt is torch.float32 else (3e-3 if dt is torch.float16 else 3e-2)
        f = getattr(torch, opname)
        for r in range(4):
            with flag_gems.use_gems():
                o = f(x, dim=dim, **kw)
            v = o[0] if isinstance(o, tuple) else o
            if kw.get("keepdim"):
                vn = np.squeeze(v.double().numpy(), axis=dim)
            else:
                vn = v.double().numpy()
            ev = float(np.abs(vn - rv).max())
            em = 0.0
            if isinstance(o, tuple):
                if kw.get("keepdim"):
                    mn = np.squeeze(o[1].double().numpy(), axis=dim)
                else:
                    mn = o[1].double().numpy()
                em = float(np.abs(mn - rm).max())
            print(opname, shape, dt, r, "v %.2e m %.2e" % (ev, em), flush=True)
            if not (ev < tol and em < tol):
                bad += 1
        del x, xd
    print("SCANOK" if bad == 0 else "SCANBAD %d" % bad, flush=True)
    raise SystemExit(0 if bad == 0 else 1)
    """
)


def test_vnin_middle_var_survives_four_launches():
    """Fresh process, 4 launches per case through the public op, numpy fp64.

    wave144/145: correctness on this backend depends on the exact launch
    sequence, so a config counts only after several fresh processes.  This runs
    ten cases x 4 launches in one process; the campaign check runs it three
    times.
    """
    pytest.importorskip("torch")
    vf = _spacemit_op("var_fast")
    torch = pytest.importorskip("torch")
    assert vf._vnin_cfg(1024, torch.float32) == (1024, False)
    pytest.importorskip("triton.backends.spine_triton.driver")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(root, "src") + os.pathsep + env.get("PYTHONPATH", "")
    env.pop("FLAGGEMS_SPACEMIT_VAR_FAST", None)
    proc = subprocess.run(
        [sys.executable, "-c", _VNIN_SCRIPT],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "SCANOK" in proc.stdout, proc.stdout + proc.stderr
