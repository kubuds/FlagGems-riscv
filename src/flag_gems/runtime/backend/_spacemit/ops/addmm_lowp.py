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
"""f16/bf16 addmm through the f32 kernel.

The generic addmm kernel feeds f16 tiles straight to tl.dot, which lowers to
scalar f16 vector code here (9.4 ms vs 5.6 ms for the f32 kernel at 512^3).
Cast the operands to f32, run the generic f32 kernel, cast the result back;
f32 is also the accumulate type torch uses for CPU f16 addmm.  f32/bf16/f64
calls go straight to the generic implementation, unchanged.
"""

import logging

import torch

from flag_gems.ops.addmm import addmm as _generic_addmm

from .lowp_gemm import LOWP_DTYPES, cast_dtype

logger = logging.getLogger(__name__)


def addmm(bias, mat1, mat2, *, beta=1, alpha=1):
    if mat1.dtype in LOWP_DTYPES or mat2.dtype in LOWP_DTYPES:
        logger.debug("GEMS_SPACEMIT ADDMM lowp")
        out = _generic_addmm(
            cast_dtype(bias, torch.float32),
            cast_dtype(mat1, torch.float32),
            cast_dtype(mat2, torch.float32),
            beta=beta,
            alpha=alpha,
        )
        return cast_dtype(out, mat1.dtype)
    return _generic_addmm(bias, mat1, mat2, beta=beta, alpha=alpha)
