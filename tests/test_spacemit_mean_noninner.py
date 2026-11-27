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

"""Regression tests for the SpacemiT copy-free non-inner mean (wave145).

``mean(x, dim=d)`` with ``d`` not the last axis used to run ``dim_compress``
first - a permute + contiguous copy of the whole tensor - and under
``use_gems()`` that copy runs at 43 MB/s on the gems copy kernel, which is what
made ``(1024, 1024, 1024)`` dim=1 cost 92 s.  ``_mean_nin_kernel`` reads the
original layout instead (one program per (row block, TK column block)).

The generic ``flag_gems.ops.mean.mean_dim`` was the first candidate and is the
same speed class, but it returned wrong values depending on process history
(0/16384 elements wrong in one process, 7.7e-2 absolute in another, 6/6
launches in a third, bf16 produced NaN).  Do not switch back to it: the launch
stress below is what caught it.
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


def test_nin_tile_selection():
    torch = pytest.importorskip("torch")
    mn = _spacemit_op("mean")
    # wave146: the tile scales with K - f32 min(K, 2048), 16-bit
    # clamp(K//2, 256, 2048); a flat 1024/512 was only right at K=1024
    assert mn._nin_tile(1024, torch.float32) == 1024
    assert mn._nin_tile(512, torch.float32) == 512
    assert mn._nin_tile(2048, torch.float32) == 2048
    assert mn._nin_tile(4096, torch.float32) == 2048
    assert mn._nin_tile(20480, torch.float32) == 2048
    assert mn._nin_tile(1024, torch.float16) == 512
    assert mn._nin_tile(2048, torch.float16) == 1024
    assert mn._nin_tile(4096, torch.bfloat16) == 2048
    assert mn._nin_tile(512, torch.float16) == 256
    assert mn._nin_tile(256, torch.bfloat16) == 256
    # nothing divides -> the kernel cannot run without masks, stay on the copy
    assert mn._nin_tile(1000, torch.float32) is None
    assert mn._nin_tile(96, torch.float16) is None
    # wave147: K without a 128-wide divisor now rides the masked twin
    assert mn._nin_masked_tile(1000) == 512
    assert mn._nin_masked_tile(3000) == 1024


_NIN_SCRIPT = textwrap.dedent(
    """
    import numpy as np
    import torch
    import triton
    from triton.backends.spine_triton.driver import CPUDriver

    triton.runtime.driver.set_active(CPUDriver())
    import flag_gems  # noqa: E402

    CASES = [((64, 1024, 1024), torch.float32, 1), ((64, 1024, 1024), torch.float16, 1),
             ((16, 512, 512), torch.bfloat16, 1), ((1024, 4096), torch.float32, 0),
             ((16, 1024, 2048), torch.float32, 1), ((8, 4096, 4096), torch.float16, 1),
             ((16, 1000, 1000), torch.float32, 1), ((16, 1000, 1000), torch.bfloat16, 1),
             ((8, 3000, 3000), torch.float32, 1)]
    bad = 0
    with flag_gems.use_gems():
        for shape, dt, dim in CASES:
            torch.manual_seed(0)
            x = torch.randn(shape, dtype=dt)
            ref = x.double().numpy().mean(axis=dim)
            tol = 1e-5 if dt is torch.float32 else (6e-4 if dt is torch.float16 else 5e-3)
            for r in range(6):
                o = torch.mean(x, dim=dim).double().numpy()
                nan = bool(np.isnan(o).any() or np.isinf(o).any())
                rel = float(np.abs(o - ref).max()) / max(1e-30, float(np.abs(ref).max()))
                print(shape, r, "rel %.2e nan %d" % (rel, int(nan)), flush=True)
                if nan or not (rel < tol):
                    bad += 1
    print("SCANOK" if bad == 0 else "SCANBAD %d" % bad, flush=True)
    raise SystemExit(0 if bad == 0 else 1)
    """
)


def test_nin_mean_survives_six_launches():
    """Fresh process, 6 launches per case through the public op, numpy fp64.

    wave144/145: correctness on this backend depends on the exact launch
    sequence, so a config counts only after several fresh processes.  This runs
    one process with four cases x 6 launches; the campaign check runs it three
    times.
    """
    pytest.importorskip("torch")
    mn = _spacemit_op("mean")
    torch = pytest.importorskip("torch")
    assert mn._nin_tile(1024, torch.float32) == 1024
    pytest.importorskip("triton.backends.spine_triton.driver")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(root, "src") + os.pathsep + env.get("PYTHONPATH", "")
    env.pop("FLAGGEMS_SPACEMIT_MEANNIN", None)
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
