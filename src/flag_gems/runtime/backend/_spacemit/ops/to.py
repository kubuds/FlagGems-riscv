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

"""to_copy that hands dense work to copy_ (wave228).

The generic implementation funnels every ``_to_copy`` through a pointwise
identity kernel: 1.8-2.4 ms on a contiguous 4.7M cast pair (its flat kernel is
fine), but 379 ms when the source is a transposed view (``x.t().to(f32)``) - the
rank-N pointwise kernel builds one int64 address vector per element and the
backend's PtrAnalysis gives up on the div/mod.  The same 4.19M cast through
copy_ costs 57-93 ms (the tiled transpose) and a contiguous one 1.7-4.6 ms.

So allocate exactly what the generic path allocates and, when copy_ has a fast
route for the pair, let copy_ do the work.  Everything else (complex, float8,
device moves, pinned memory, empty tensors, the dtype pairs copy_ refuses)
delegates to the generic implementation - same allocation, same values, same
errors.
"""

import torch

from flag_gems.ops.to import (
    _FLOAT8_E8M0FNU,
    _allocate_preserve_format,
    _normalize_memory_format,
    _resolve_device,
    _resolve_dtype,
)
from flag_gems.ops.to import to_copy as _generic_to_copy

from .copy import _fast_path_ok, _strided_copy_ok, copy_

_I32_MAX = 2**31 - 1


def _to_copy_fast_ok(x, dtype, device, memory_format):
    """True when copy_ owns this pair and the generic path would only be slower."""
    if not isinstance(x, torch.Tensor):
        return False
    if x.layout != torch.strided or x.is_quantized or x.dtype.is_complex:
        return False
    if device != x.device:
        return False
    if memory_format not in (torch.preserve_format, torch.contiguous_format):
        return False
    if x.numel() == 0 or x.numel() > _I32_MAX:
        return False
    if dtype.is_complex:
        return False
    if _FLOAT8_E8M0FNU is not None and (
        x.dtype == _FLOAT8_E8M0FNU or dtype == _FLOAT8_E8M0FNU
    ):
        return False
    return True


def to_copy(
    x,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
    non_blocking=False,
    memory_format=None,
):
    if (
        (layout is None or layout == torch.strided)
        and pin_memory is None
        and not non_blocking
        and isinstance(x, torch.Tensor)
    ):
        target_dtype = _resolve_dtype(x, dtype)
        target_device = _resolve_device(x, device)
        target_memory_format = _normalize_memory_format(memory_format)
        if _to_copy_fast_ok(x, target_dtype, target_device, target_memory_format):
            empty_kwargs = {"dtype": target_dtype, "device": target_device}
            if target_memory_format is torch.preserve_format:
                out = _allocate_preserve_format(x, empty_kwargs)
            else:
                out = torch.empty_like(
                    x, memory_format=target_memory_format, **empty_kwargs
                )
            if _fast_path_ok(out, x) or _strided_copy_ok(out, x):
                return copy_(out, x)
    return _generic_to_copy(
        x,
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
        non_blocking=non_blocking,
        memory_format=memory_format,
    )
