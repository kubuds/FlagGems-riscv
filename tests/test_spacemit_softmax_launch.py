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

"""Regression tests for the SpacemiT softmax apply block choice.

A 16-bit ``_smk_*_apply`` kernel compiled with ``BLOCK=4096`` computes the
first stream block of rows wrong on its *second* launch inside a process
(dx error ~8e-2 against 2e-5 normally; the forward row sums stay at 1.0, so
nothing downstream notices).  The backend keeps 16-bit apply kernels off 4096
for that reason.  ``test_smallk_16bit_apply_never_uses_block_4096`` and
``test_smallk_block_4096_escape_hatch`` fail if that choice is undone;
``test_smallk_second_launch_is_correct`` replays the failing sequence through
the public entries in a fresh process, where the apply kernel really is among
the first kernels compiled.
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


def test_smallk_16bit_apply_never_uses_block_4096():
    torch = pytest.importorskip("torch")
    smk = _spacemit_op("softmax_smallk")
    for dtype in (torch.float16, torch.bfloat16):
        for k in (2, 4, 8, 16, 32):
            for nc_k in (8192, 16384, 20480, 61440, 131072):
                blk, nch = smk._apply_cfg(k, nc_k, dtype)
                assert blk != 4096, (dtype, k, nc_k, blk, nch)
                assert nch >= 1


def test_smallk_f32_apply_config():
    torch = pytest.importorskip("torch")
    smk = _spacemit_op("softmax_smallk")
    # f32 is clean at 4096 and keeps the wave134 configuration for K >= 4.
    assert smk._apply_cfg(8, 20480, torch.float32) == (4096, 4)
    # K=2 f32: 2048 with NCH >= 4 hits the second-launch miscompile (wave143),
    # 4096 does not (wave145), so K=2 rides 4096 one program per outer slab.
    assert smk._apply_cfg(2, 16384, torch.float32) == (4096, 4)
    assert smk._apply_cfg(2, 8192, torch.float32) == (4096, 2)
    assert smk._apply_cfg(2, 32768, torch.float32) == (4096, 4)   # capped at 4
    # Narrow slabs stay on the wave134 chunk for every dtype.
    assert smk._apply_cfg(2, 4096, torch.float32) == (2048, 3)
    assert smk._apply_cfg(8, 4096, torch.float16) == (2048, 3)


def test_smallk_k2_16bit_one_program_per_outer():
    torch = pytest.importorskip("torch")
    smk = _spacemit_op("softmax_smallk")
    for dtype in (torch.float16, torch.bfloat16):
        for nc_k in (8192, 16384, 32768):
            assert smk._apply_cfg(2, nc_k, dtype) == (2048, nc_k // 2048)
        # wide slabs stop unrolling at 16 chunks
        assert smk._apply_cfg(2, 1 << 21, dtype) == (2048, 16)
        # narrow slabs keep the wave134 chunk
        assert smk._apply_cfg(2, 4096, dtype) == (2048, 3)


def test_smallk_block_4096_escape_hatch(monkeypatch):
    torch = pytest.importorskip("torch")
    smk = _spacemit_op("softmax_smallk")
    monkeypatch.setenv("FLAGGEMS_SPACEMIT_SMK4096", "1")
    # The A/B escape hatch must still reach 4096, otherwise the switch is dead
    # and nobody can reproduce the bug it works around.
    assert smk._apply_cfg(8, 20480, torch.float16) == (4096, 4)


_LAUNCH_SCRIPT = textwrap.dedent(
    """
    import torch
    import triton
    from triton.backends.spine_triton.driver import CPUDriver

    triton.runtime.driver.set_active(CPUDriver())
    import flag_gems  # noqa: E402

    torch.manual_seed(0)
    x = torch.randn((200, 2560, 8), dtype=torch.float16)
    g = torch.randn_like(x)
    ref = torch.softmax(x.double(), 1)
    refd = ref * (g.double() - (ref * g.double()).sum(1, keepdim=True))
    bad = 0
    with flag_gems.use_gems():
        for r in range(4):
            y = torch.softmax(x, 1)
            dx = torch.ops.aten._softmax_backward_data(g, y, 1, torch.float16)
            ey = (y.double() - ref).abs().max().item()
            ed = (dx.double() - refd).abs().max().item()
            print("r%d y=%.2e dx=%.2e" % (r, ey, ed), flush=True)
            if ey > 1e-2 or ed > 2e-3:
                bad += 1
    print("SCANOK" if bad == 0 else "SCANBAD %d" % bad, flush=True)
    raise SystemExit(0 if bad == 0 else 1)
    """
)


def test_smallk_second_launch_is_correct():
    pytest.importorskip("torch")
    _spacemit_op("softmax_smallk")
    pytest.importorskip("triton.backends.spine_triton.driver")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(root, "src") + os.pathsep + env.get("PYTHONPATH", "")
    env.pop("FLAGGEMS_SPACEMIT_SMK4096", None)
    proc = subprocess.run(
        [sys.executable, "-c", _LAUNCH_SCRIPT],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "SCANOK" in proc.stdout, proc.stdout + proc.stderr


def test_smalln_32768_tier_selection():
    """wave144: the 16-bit 32768 chunk tier is a fill-rate rule, not a size rule."""
    smn = _spacemit_op("softmax_smalln")
    assert smn._apply_block(61440, 2) == 32768   # K=24, 2560 cols, fill 0.94
    assert smn._apply_block(98304, 2) == 32768   # K=24, 4096 cols, fill 1.00
    assert smn._apply_block(33280, 2) == 16384   # K=13, fill 0.51
    assert smn._apply_block(61440, 4) == 16384   # f32 keeps 16384



_K2F_SCRIPT = textwrap.dedent(
    """
    import torch
    import triton
    from triton.backends.spine_triton.driver import CPUDriver

    triton.runtime.driver.set_active(CPUDriver())
    import flag_gems  # noqa: E402

    torch.manual_seed(0)
    x = torch.randn((200, 8192, 2), dtype=torch.float32)
    g = torch.randn_like(x)
    ref = torch.softmax(x.double(), 1)
    refd = ref * (g.double() - (ref * g.double()).sum(1, keepdim=True))
    bad = 0
    with flag_gems.use_gems():
        for r in range(6):
            y = torch.softmax(x, 1)
            dx = torch.ops.aten._softmax_backward_data(g, y, 1, torch.float32)
            ey = (y.double() - ref).abs().max().item()
            ed = (dx.double() - refd).abs().max().item()
            print("r%d y=%.2e dx=%.2e" % (r, ey, ed), flush=True)
            if ey > 1e-5 or ed > 1e-5:
                bad += 1
    print("SCANOK" if bad == 0 else "SCANBAD %d" % bad, flush=True)
    raise SystemExit(0 if bad == 0 else 1)
    """
)


def test_smallk_k2_f32_slab_config_is_clean():
    """wave145: the f32 K=2 one-program-per-slab config must survive the
    second launch in a fresh process (public entries, 6 launches)."""
    pytest.importorskip("torch")
    smk = _spacemit_op("softmax_smallk")
    import torch as _t
    assert smk._apply_cfg(2, 16384, _t.float32)[0] == 4096
    pytest.importorskip("triton.backends.spine_triton.driver")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(root, "src") + os.pathsep + env.get("PYTHONPATH", "")
    env.pop("FLAGGEMS_SPACEMIT_SMK2F", None)
    env.pop("FLAGGEMS_SPACEMIT_SMK4096", None)
    proc = subprocess.run(
        [sys.executable, "-c", _K2F_SCRIPT],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "SCANOK" in proc.stdout, proc.stdout + proc.stderr


_SMN8_SCRIPT = textwrap.dedent(
    """
    import numpy as np
    import torch
    import triton
    from triton.backends.spine_triton.driver import CPUDriver

    triton.runtime.driver.set_active(CPUDriver())
    import flag_gems  # noqa: E402

    CASES = [(torch.float16, (200, 4096, 24)), (torch.bfloat16, (200, 2560, 24))]
    bad = 0
    with flag_gems.use_gems():
        for dt, shape in CASES:
            torch.manual_seed(0)
            x = torch.randn(shape, dtype=dt)
            g = torch.randn_like(x)
            xn = x.double().numpy()
            m = xn.max(1, keepdims=True)
            e_ = np.exp(xn - m)
            ref = e_ / e_.sum(1, keepdims=True)
            refd = ref * (g.double().numpy() - (ref * g.double().numpy()).sum(1, keepdims=True))
            for r in range(8):
                y = torch.softmax(x, 1)
                dx = torch.ops.aten._softmax_backward_data(g, y, 1, dt)
                ey = float(np.abs(y.double().numpy() - ref).max())
                ed = float(np.abs(dx.double().numpy() - refd).max())
                print("%s r%d y=%.2e dx=%.2e" % (shape, r, ey, ed), flush=True)
                if ey > 2e-2 or ed > 3e-2:
                    bad += 1
    print("SCANOK" if bad == 0 else "SCANBAD %d" % bad, flush=True)
    raise SystemExit(0 if bad == 0 else 1)
    """
)


def test_smalln_32768_tier_launch_stress():
    """wave145: the 16-bit 32768 chunk tier must survive 8 launches in a fresh
    process (wave144 measured 4 launches by hand; this pins it)."""
    pytest.importorskip("torch")
    smn = _spacemit_op("softmax_smalln")
    assert smn._apply_block(98304, 2) == 32768
    pytest.importorskip("triton.backends.spine_triton.driver")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(root, "src") + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", _SMN8_SCRIPT],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=1200,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "SCANOK" in proc.stdout, proc.stdout + proc.stderr


def test_row1d_tile_only_uses_the_fast_grains():
    """wave153: on this backend an f32 tile of 512 B-4 KB streams at ~5 GB/s,
    while exactly 256 B (64 lanes) and >=8 KB run 3-5x faster; ``num_warps``
    makes no difference (1/2/4/8 measured within noise).  The ROW1D rule must
    therefore emit only 64 lanes, the whole row, or a 2048-wide block --
    never 128..1024 unless that is the whole row."""
    pytest.importorskip("torch")
    hc = pytest.importorskip(
        "flag_gems.runtime.backend._spacemit.heuristics_config_utils"
    )
    for k in (64, 128, 256, 512):
        assert hc.softmax_heur_tile_k_bwd({"ROW1D": 1, "K": k, "M": 1}) == 64
    assert hc.softmax_heur_tile_k_bwd({"ROW1D": 1, "K": 1024, "M": 1}) == 1024
    assert hc.softmax_heur_tile_k_bwd({"ROW1D": 1, "K": 2048, "M": 1}) == 2048
    assert hc.softmax_heur_tile_k_bwd({"ROW1D": 1, "K": 7680, "M": 1}) == 2048
