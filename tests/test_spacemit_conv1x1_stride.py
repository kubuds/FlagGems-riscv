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
"""1x1 stride-2 conv availability (wave179).

``_conv1x1_strided`` used the unmasked 3-D strided load whenever the shape
divided evenly.  At ROWS >= 2 that load makes spine-opt abort with "different
memory spaces specified for base memref type ... #ptr.generic_space and view
memref type ..." - the same landmine the grouped kernel documents - so the
public entry died on the ResNet downsample shapes: (8,64,32,32) k1 s2,
(16,64,32,32), (4,128,32,32), (2,32,64,64) and (8,64,32,32)/o32 all failed to
compile.  NOMASK now stays only at ROWS == 1; everything else takes the masked
path, which measured 0-15% faster than the old unmasked arm on the shapes that
did compile and is 0.7-3.9 ms on the ones that did not.
"""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import flag_gems

pytestmark = pytest.mark.skipif(
    getattr(flag_gems, "vendor_name", "spacemit") != "spacemit",
    reason="the 1x1 strided route is a spacemit-backend op",
)


def _ref(x, w, stride):
    """f64 1x1 conv at a stride, as a gather over the sampled lattice."""
    xn = x.double().numpy()
    wn = w.double().numpy()[:, :, 0, 0]
    n, c, h, ww = xn.shape
    oh, ow = (h - 1) // stride + 1, (ww - 1) // stride + 1
    out = xn[:, :, :oh * stride:stride, :ow * stride:stride]
    return torch.from_numpy(np.einsum("nchw,oc->nohw", out, wn, optimize=True))


@pytest.mark.parametrize("shape,oc,stride", [
    ((8, 64, 32, 32), 64, 2),     # used to abort spine-opt (ROWS=8)
    ((4, 128, 32, 32), 128, 2),
    ((2, 32, 64, 64), 32, 2),
    ((8, 64, 32, 32), 32, 2),
    ((8, 64, 56, 56), 64, 2),
    ((1, 64, 112, 112), 64, 2),
    ((8, 64, 32, 32), 64, 1),     # stride 1 keeps its own route
])
def test_conv1x1_strided_matches_f64(shape, oc, stride):
    n, c, h, w = shape
    g = torch.Generator().manual_seed(13)
    x = torch.randn(n, c, h, w, generator=g)
    wt = torch.randn(oc, c, 1, 1, generator=g) * 0.1
    bias = torch.randn(oc, generator=g) * 0.1

    with flag_gems.use_gems():
        y = F.conv2d(x, wt, bias, stride=stride)

    ry = _ref(x, wt, stride) + bias.double()[None, :, None, None]
    rel = ((y.double() - ry).abs().max() / ry.abs().max()).item()
    assert rel <= 1e-5
