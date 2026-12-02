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
"""The spacemit backend turns the oneDNN convolution path off (wave172).

The spine-torch build on this board ships oneDNN convolution kernels that
deadlock for batch >= 2 (``2x3x8x8`` never returned, with 16 threads and with
one) and are pathologically slow at batch 1 (a ``1x64x32x32`` f32 conv did not
finish in 100 s).  The im2col+gemm fallback is numerically correct and fast
enough, so ``_spacemit/__init__.py`` disables ``torch.backends.mkldnn`` unless
``FLAGGEMS_SPACEMIT_MKLDNN=1`` asks to keep it.

These tests pin the default, the opt-out and the fact that eager conv2d with
batch >= 2 agrees with the batch-1 slices and with the gems kernel.
"""

import os
import subprocess
import sys

import pytest
import torch

import flag_gems

pytestmark = pytest.mark.skipif(
    getattr(torch.backends, "mkldnn", None) is None
    or getattr(flag_gems, "vendor_name", "spacemit") != "spacemit",
    reason="oneDNN switch is a spacemit/CPU-backend behaviour",
)


def test_mkldnn_default_off():
    assert torch.backends.mkldnn.enabled is False


def test_eager_conv2d_batch_ge_2():
    torch.manual_seed(1234)
    for shp, oc, pad in [((2, 3, 8, 8), 4, 0), ((4, 3, 8, 8), 5, 1),
                         ((2, 3, 16, 16), 6, 1)]:
        x = torch.randn(*shp)
        w = torch.randn(oc, shp[1], 3, 3)
        y = torch.nn.functional.conv2d(x, w, None, 1, pad)
        y1 = torch.nn.functional.conv2d(x[:1], w, None, 1, pad)
        assert torch.equal(y[:1], y1)
        with flag_gems.use_gems():
            yg = torch.nn.functional.conv2d(x, w, None, 1, pad)
        assert torch.allclose(y, yg, atol=1e-5, rtol=1e-5)


def test_eager_conv2d_backward_batch_2():
    torch.manual_seed(7)
    x = torch.randn(2, 3, 8, 8, requires_grad=True)
    w = torch.randn(4, 3, 3, 3, requires_grad=True)
    y = torch.nn.functional.conv2d(x, w)
    gx, gw = torch.autograd.grad(y, [x, w], torch.ones_like(y))
    assert gx.shape == x.shape and gw.shape == w.shape
    assert torch.isfinite(gx).all() and torch.isfinite(gw).all()
    # dX through the same conv as a per-sample loop must agree.
    lone = []
    for i in range(2):
        xi = x[i:i + 1].detach().requires_grad_(True)
        yi = torch.nn.functional.conv2d(xi, w.detach())
        lone.append(torch.autograd.grad(yi, xi, torch.ones_like(yi))[0])
    assert torch.allclose(gx, torch.cat(lone, dim=0), atol=1e-6, rtol=1e-6)


def test_env_opt_out_keeps_mkldnn():
    env = dict(os.environ, FLAGGEMS_SPACEMIT_MKLDNN="1")
    code = "import torch, flag_gems; print(int(torch.backends.mkldnn.enabled))"
    out = subprocess.run([sys.executable, "-c", code], env=env,
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "1"
