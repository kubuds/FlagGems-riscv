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
"""Host fallbacks for masked_select / masked_scatter on the spine backend.

spine-opt has no lowering for data-dependent (tensor) pointer offsets: the
gather in ``masked_scatter_single_pass_kernel`` collapses to the base pointer
(every selected element received ``src[0]``), and the scatter in
``masked_select_single_pass_kernel`` writes through a base pointer (the output
came back as uninitialised memory).  On this backend tensors are host memory
already (``flag_gems.device == "cpu"``), so compaction is done with numpy
boolean indexing instead of a Triton kernel.

The ops stay registered at the CPU dispatch key, so the autograd formulas
(``masked_select_backward`` and ``masked_scatter_backward``) are unaffected;
only the forward kernel is replaced.

wave160: a broadcast mask stays a stride-0 view all the way into numpy.
``mask.expand(...).contiguous()`` inside ``use_gems()`` runs the gems copy
kernel and measured 81 ms at 16.8M (1.0 ms outside the context), and
``np.nonzero`` on a stride-0 view returns one int64 index array per dimension
(213 ms against 24 ms for ``np.flatnonzero``).  Neither materialisation is
needed: numpy scans the broadcast view directly positionally.
"""

import numpy as np
import torch

from flag_gems.runtime import device as runtime_device

__all__ = [
    "use_host_masked_ops",
    "masked_select_host",
    "masked_scatter_host_",
    "masked_scatter_backward_host",
]


def use_host_masked_ops():
    """True on backends without data-dependent load/store lowering."""
    return getattr(runtime_device, "vendor_name", "") == "spacemit"


def _as_numpy(t):
    """numpy view sharing memory with a contiguous tensor (bf16 as int16 bits)."""
    t = t.detach().contiguous()
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16).numpy()
    return t.numpy()


def _from_numpy(arr, like):
    out = torch.from_numpy(np.ascontiguousarray(arr))
    if like.dtype == torch.bfloat16:
        out = out.view(torch.bfloat16)
    return out.to(like.device)


def _mask_flat(mask):
    """Flat bool view of ``mask``; keeps broadcast (stride-0) masks unmaterialised.

    wave160: numpy accepts the expanded torch view as-is, so the only copy left
    is ``np.ascontiguousarray`` for genuine non-contiguous layouts (1.7 ms at
    16.8M); the torch side would spend 81 ms in a gems copy kernel.
    """
    arr = mask.detach().numpy()
    if arr.dtype != np.bool_:
        arr = arr.astype(bool, copy=False)
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    return arr.reshape(-1)


def masked_select_host(inp, mask):
    """1-D compaction, row-major order, exact semantics of aten::masked_select."""
    vals = _as_numpy(inp).reshape(-1)[np.flatnonzero(_mask_flat(mask))]
    return _from_numpy(vals, inp)


def masked_scatter_host_(out, mask, source):
    """Fill the True positions of ``out`` (contiguous) from ``source`` in place."""
    idx = np.flatnonzero(_mask_flat(mask))
    if idx.size:
        vals = _as_numpy(source).reshape(-1)[: idx.size]
        # _as_numpy(out) is a view of the tensor storage: this assignment lands
        # in ``out`` itself.
        _as_numpy(out).reshape(-1)[idx] = vals
    return out


def masked_scatter_backward_host(grad_output, mask, sizes):
    """aten::masked_scatter_backward: compact grad, zero-pad, view to ``sizes``."""
    selected = _as_numpy(grad_output).reshape(-1)[_mask_flat(mask)]
    numel = 1
    for s in sizes:
        numel *= int(s)
    out = np.zeros(numel, dtype=selected.dtype)
    out[: selected.size] = selected
    return _from_numpy(out, grad_output).view(list(sizes))
