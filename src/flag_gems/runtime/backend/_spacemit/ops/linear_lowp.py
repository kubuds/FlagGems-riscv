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
"""f16/bf16 linear: mm(weight.t()) + bias.

The generic linear runs its own mm/add decomposition; on this stack the f16
gemm inside it is the slow scalar-dot path.  Routing through the spacemit mm
(which casts to f32 and uses the packed kernel) is 2x faster at 512 and also
keeps weight.t() as a strided cast instead of an aten::contiguous copy.
"""

import logging

import torch

from flag_gems.ops.linear import linear as _generic_linear

from .lowp_gemm import LOWP_DTYPES
from .mm import mm

logger = logging.getLogger(__name__)


def linear(inp, weight, bias=None):
    if inp.dtype in LOWP_DTYPES or weight.dtype in LOWP_DTYPES:
        logger.debug("GEMS_SPACEMIT LINEAR lowp")
        lead = inp.shape[:-1]
        out = mm(inp.reshape(-1, inp.shape[-1]), weight.t())
        if bias is not None:
            out = out + bias
        if len(lead) != 1:
            out = out.view(*lead, weight.shape[0])
        return out
    return _generic_linear(inp, weight, bias)
