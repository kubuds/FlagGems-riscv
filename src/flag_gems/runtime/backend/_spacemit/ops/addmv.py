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

import logging

import numpy as np
import torch

from flag_gems.utils import broadcastable_to

from .lowp_gemm import LOWP_DTYPES, cast_dtype
from .mv import mv

logger = logging.getLogger(__name__)

F32 = torch.float32


def _cast(x, wd):
    return x if x.dtype == wd else cast_dtype(x, wd)


def _matvec(mat, vec, wd):
    return mv(_cast(mat, wd), _cast(vec, wd))


def _addmv_f64(self, mat, vec, beta, alpha):
    res = np.asarray(mat.detach().numpy()) @ np.asarray(vec.detach().numpy())
    out = alpha * res
    if beta != 0:
        out = out + beta * np.asarray(self.detach().numpy())
    return torch.from_numpy(np.ascontiguousarray(out))


def _addmv(self, mat, vec, beta, alpha):
    assert mat.shape[1] == vec.shape[0], "incompatible dimensions"
    assert broadcastable_to(self.shape, (mat.shape[0],)), "Incompatible self shape"
    # The generic kernel cannot run here at all (its autotune list contains a
    # 2 MB-accumulator config that aborts spine-opt).  f16/bf16 combine in f32
    # and round once: alpha/beta in half cost 2-4 f16 ULP on the large-|alpha|
    # cells, and aten::to is milliseconds, so both casts use the Triton cast.
    if mat.dtype == torch.float64:
        # no f64 dot/reduce codegen, and the elementwise kernels compute in f32
        return _addmv_f64(self, mat, vec, beta, alpha)
    wd = F32 if mat.dtype in LOWP_DTYPES else mat.dtype
    out = _matvec(mat, vec, wd)
    if alpha != 1:
        out.mul_(alpha)
    if beta != 0:
        out.add_(_cast(self, wd), alpha=beta)
    return out if wd == mat.dtype else cast_dtype(out, mat.dtype)


def addmv(self, mat, vec, *, beta=1, alpha=1):
    logger.debug("GEMS_SPACEMIT ADDMV")
    return _addmv(self, mat, vec, beta, alpha)


def addmv_out(self, mat, vec, *, beta=1, alpha=1, out=None):
    logger.debug("GEMS_SPACEMIT ADDMV_OUT")
    assert mat.shape[1] == vec.shape[0], "incompatible dimensions"
    assert broadcastable_to(self.shape, (mat.shape[0],)), "Incompatible self shape"
    if out is None:
        return _addmv(self, mat, vec, beta, alpha)
    return out.copy_(_addmv(self, mat, vec, beta, alpha))


def addmv_(self, mat, vec, *, beta=1, alpha=1):
    logger.debug("GEMS_SPACEMIT ADDMV_")
    return self.copy_(_addmv(self, mat, vec, beta, alpha))
