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

"""Regression tests for the SpacemiT binary ``out=`` entry (wave154).

This build has no CPU kernel for ``aten::add.out`` / ``sub.out`` /
``subtract.out``: the call lands on the composite TensorIterator path, which
runs f16 at 1.8-1.9 GB/s against 19-20 for the direct kernel (f32 15-16 against
22).  ``binary_fast.add_out`` / ``sub_out`` / ``subtract_out`` write straight
into the given buffer and carry an alpha-scaled twin kernel for alpha != 1
(fused ``x + y*alpha``; generic add plus copy measured 23.6 ms f32 / 23.7 f16
against 9.8 / 5.0 at 16.8M elements).

The invariant under test is that ``op(a, b, alpha, out=o)`` equals
``op(a, b, alpha)`` bitwise.  Both entries compile the same fma, so a
non-power-of-two alpha differs from native aten by <= 1 ulp - that deviation is
pre-existing on the no-out entry, not introduced here.

Inputs are built from numpy: ``torch.randn`` is itself a gems op, so a
re-seeded torch generator does not reproduce a reference run.
"""

import os
import subprocess
import sys
import textwrap

import pytest


def _spacemit():
    flag_gems = pytest.importorskip("flag_gems")
    if getattr(flag_gems, "vendor_name", None) != "spacemit":
        pytest.skip("SpacemiT backend not active")
    return flag_gems


def _np_pair(shape, dt, seed):
    import numpy as np
    import torch

    np_dt = np.float32 if dt == torch.float32 else np.float16
    rng = np.random.default_rng(seed)
    a = torch.from_numpy(rng.standard_normal(shape).astype(np_dt))
    b = torch.from_numpy(rng.standard_normal(shape).astype(np_dt))
    return a, b


@pytest.mark.parametrize("shape", [(1 << 20,), (1 << 20) + 7, (3, 7, 4096), (65536,)])
@pytest.mark.parametrize("alpha", [1, 2, -0.5])
@pytest.mark.parametrize("dt", ["float32", "float16"])
def test_binary_out_equals_no_out(shape, alpha, dt):
    import torch

    flag_gems = _spacemit()
    dtype = getattr(torch, dt)
    a, b = _np_pair(shape, dtype, 11)
    with flag_gems.use_gems():
        for op in (torch.add, torch.sub, torch.subtract):
            ref = op(a, b, alpha=alpha)
            out = torch.empty(shape, dtype=dtype)
            op(a, b, alpha=alpha, out=out)
            assert torch.equal(ref, out), (op.__name__, shape, alpha, dt)


def test_binary_out_aliasing_and_fallbacks():
    """out=A, strided out, strided inputs, broadcast and mixed dtypes."""
    import torch

    flag_gems = _spacemit()
    a, b = _np_pair((1 << 20,), torch.float32, 12)
    ref = torch.add(a, b)

    # aliasing: out is one of the operands
    aa = a.clone()
    with flag_gems.use_gems():
        torch.add(aa, b, out=aa)
    assert torch.equal(aa, ref)

    # strided (transposed) out -> copy fallback
    x, y = _np_pair((4096, 512), torch.float32, 13)
    ref2 = torch.add(x, y)
    ot = torch.empty(512, 4096, dtype=torch.float32).t()
    with flag_gems.use_gems():
        torch.add(x, y, out=ot)
    assert torch.equal(ot.contiguous(), ref2)

    # strided inputs and broadcast are outside the direct gate
    x3, y3 = _np_pair((4096, 1024), torch.float32, 14)
    ref3 = torch.add(x3[:, ::2], y3[:, :512])
    o3 = torch.empty(4096, 512, dtype=torch.float32)
    hx, hy = _np_pair((2048, 512), torch.float16, 15)
    _, y1 = _np_pair((512,), torch.float16, 16)
    ref4 = torch.add(hx, y1)
    o4 = torch.empty(2048, 512, dtype=torch.float16)
    with flag_gems.use_gems():
        torch.add(x3[:, ::2], y3[:, :512], out=o3)
        torch.add(hx, y1, out=o4)
    assert torch.equal(o3, ref3)
    assert torch.equal(o4, ref4)

    # mixed dtype out: computed in the input dtype, then cast (same as aten)
    h, h2 = _np_pair((1 << 18,), torch.float16, 17)
    ref5 = torch.add(h, h2)
    o32 = torch.empty(1 << 18, dtype=torch.float32)
    with flag_gems.use_gems():
        torch.add(h, h2, out=o32)
    assert torch.equal(o32, ref5.float())

    # f64 and int64 keep a working route through the fallback
    d, e = _np_pair((1 << 17,), torch.float32, 18)
    o64 = torch.empty(1 << 17, dtype=torch.float64)
    i1 = torch.arange(1 << 17, dtype=torch.int64) - 5
    i2 = torch.arange(1 << 17, dtype=torch.int64) + 7
    oi = torch.empty(1 << 17, dtype=torch.int64)
    ref6 = torch.add(d, e)
    ref7 = torch.add(i1, i2, alpha=2)
    with flag_gems.use_gems():
        torch.add(d, e, out=o64)
        torch.add(i1, i2, alpha=2, out=oi)
    assert torch.equal(o64, ref6.double())
    assert torch.equal(oi, ref7)


@pytest.mark.parametrize("dt", ["float32", "float16"])
def test_binary_inplace_alpha_matches_generic(dt, monkeypatch):
    """a.add_(g, alpha=2) must equal the generic add_ it replaces, bitwise."""
    import torch

    flag_gems = _spacemit()
    dtype = getattr(torch, dt)
    a, g = _np_pair((1 << 20,), dtype, 21)
    monkeypatch.setenv("FLAGGEMS_SPACEMIT_BINARY_FAST", "0")
    with flag_gems.use_gems():
        ref = torch.add(a, g, alpha=2)
        ref_sub = torch.sub(a, g, alpha=-0.5)
    monkeypatch.setenv("FLAGGEMS_SPACEMIT_BINARY_FAST", "1")
    t = a.clone()
    with flag_gems.use_gems():
        t.add_(g, alpha=2)
    ts = a.clone()
    with flag_gems.use_gems():
        ts.sub_(g, alpha=-0.5)
    assert torch.equal(t, ref)
    assert torch.equal(ts, ref_sub)


_OUT_STRESS = textwrap.dedent(
    """
    import numpy as np
    import torch
    import triton
    from triton.backends.spine_triton.driver import CPUDriver

    triton.runtime.driver.set_active(CPUDriver())
    import flag_gems  # noqa: E402

    rng = np.random.default_rng(4242)
    CASES = []
    for shape, dt in (((1 << 20,), torch.float32), ((1 << 20) + 9, torch.float32),
                      ((1 << 20,), torch.float16), ((2, 3, 5, 9973), torch.float16),
                      ((65536,), torch.float32), ((131072,), torch.float16)):
        npdt = np.float32 if dt == torch.float32 else np.float16
        a = torch.from_numpy(rng.standard_normal(shape).astype(npdt))
        b = torch.from_numpy(rng.standard_normal(shape).astype(npdt))
        CASES.append((shape, dt, a, b,
                      (a.double() + b.double()).to(dt),
                      (a.double() - b.double()).to(dt),
                      (a.double() + 2.0 * b.double()).to(dt)))
    bad = 0
    with flag_gems.use_gems():
        for it in range(6):
            for shape, dt, a, b, ref_add, ref_sub, ref_a2 in CASES:
                o = torch.empty(shape, dtype=dt)
                torch.add(a, b, out=o)
                if not torch.equal(o, ref_add):
                    bad += 1
                torch.sub(a, b, out=o)
                if not torch.equal(o, ref_sub):
                    bad += 1
                torch.add(a, b, alpha=2, out=o)
                if not torch.equal(o, ref_a2):
                    bad += 1
                t = a.clone()
                t.add_(b, alpha=2)
                if not torch.equal(t, ref_a2):
                    bad += 1
    print("SCANOK" if bad == 0 else "SCANBAD %d" % bad, flush=True)
    raise SystemExit(0 if bad == 0 else 1)
    """
)


def test_binary_out_survives_six_launches():
    """Fresh process, 6 launches per case per op, numpy fp64 reference."""
    _spacemit()
    pytest.importorskip("triton.backends.spine_triton.driver")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(root, "src") + os.pathsep + env.get("PYTHONPATH", "")
    env.pop("FLAGGEMS_SPACEMIT_BINARY_FAST", None)
    proc = subprocess.run(
        [sys.executable, "-c", _OUT_STRESS],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "SCANOK" in proc.stdout, proc.stdout + proc.stderr
