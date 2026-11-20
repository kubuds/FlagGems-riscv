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
"""broadcast_to as a view on the spacemit backend.

The generic implementation materializes the output through a generated Triton
kernel.  That kernel cannot be compiled by the spine pipeline ("operation being
parsed with an unregistered dialect", before that a pin_memory() call on a CPU
tensor), so aten::broadcast_to raised for every call with gems enabled, and any
model that routes a bias through it (addmm -> broadcast_to) failed.

torch.broadcast_to is a view op: the result shares storage with the input and
has stride 0 on the broadcast dims.  expand() is exactly that, so return it
directly; the shape validation from the generic version is kept so error
messages and edge cases (-1, rank mismatch) behave the same.
"""

import logging

import torch

logger = logging.getLogger(__name__)


def broadcast_to(x, size):
    logger.debug("GEMS_SPACEMIT BROADCAST_TO")

    if not isinstance(size, (list, tuple, torch.Size)):
        raise TypeError("broadcast_to size must be a list/tuple/torch.Size of ints")

    size = list(size)
    in_shape = list(x.shape)
    in_ndim = len(in_shape)
    out_ndim = len(size)

    if in_ndim > out_ndim:
        raise RuntimeError(
            f"broadcast_to: requested size has fewer dimensions ({out_ndim}) "
            f"than input ({in_ndim})"
        )

    # Pad the input shape on the left, the same way torch broadcasting does.
    if in_ndim < out_ndim:
        in_shape = [1] * (out_ndim - in_ndim) + in_shape

    out_shape = []
    for d in range(out_ndim):
        req = size[d]
        src = in_shape[d]
        target = src if req == -1 else int(req)
        if src != target and src != 1:
            raise RuntimeError(
                f"The expanded size of the tensor ({target}) must match the "
                f"existing size ({src}) at non-singleton dimension {d}. "
                f"Target sizes must be the same, or -1, or the size of "
                f"dimension in the original tensor must be 1."
            )
        out_shape.append(target)

    return x.expand(out_shape)
