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

"""torch.clip is torch.clamp's alias.

aten::clip and aten::clamp are bit-identical on every bound form: 42 cases in
probe w171/2 (f32/f16/bf16; scalar, 0-dim tensor, same-shape tensor, broadcast
tensor, NaN/+-inf/-0 payloads, out=, in-place, int32) produced zero differing
bits.  This module used to carry its own copy of the pre-wave166 pointwise
kernels, which still replaced a NaN input with the bound, so it now delegates
to the clamp implementations instead of keeping a second, staler copy.
"""

import logging

import torch

from flag_gems.ops.clamp import clamp as _clamp
from flag_gems.ops.clamp import clamp_ as _clamp_
from flag_gems.ops.clamp import clamp_tensor as _clamp_tensor
from flag_gems.ops.clamp import clamp_tensor_ as _clamp_tensor_

logger = logging.getLogger(__name__)


def _tensor_bound(*bounds):
    return any(isinstance(b, torch.Tensor) for b in bounds)


def clip(A, mini=None, maxi=None):
    logger.debug("GEMS CLIP")
    if _tensor_bound(mini, maxi):
        return _clamp_tensor(A, mini=mini, maxi=maxi)
    return _clamp(A, mini=mini, maxi=maxi)


def clip_(A, mini=None, maxi=None):
    logger.debug("GEMS CLIP_")
    if _tensor_bound(mini, maxi):
        return _clamp_tensor_(A, mini=mini, maxi=maxi)
    return _clamp_(A, mini=mini, maxi=maxi)
