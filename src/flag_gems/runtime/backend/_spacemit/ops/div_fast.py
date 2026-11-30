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

"""0-dim tensor operands on div (wave162).

A 0-dim tensor is a wrapped number for promotion, but when it is one of the
two operands of true_divide both sides enter pointwise_dynamic as tensors and
the broadcast machinery builds a rank-2 i64 addptr that PtrAnalysis refuses,
so the kernel runs per lane: 16.8M f32 div takes 55.7-55.8 ms against 13.9 for
aten and 13.35 for the scalar entry (probe w162/3).

With the 0-dim operand first there is a correctness problem as well: an f32
0-dim against an f16 tensor is computed in f32 and loses the wrapped-number
cast (14.6k of 1M elements differ from aten), while the scalar entry after
``A.item()`` is bit-exact.

A 0-dim tensor is exactly a Python scalar of its own value for these ops
(probe w162/5: 0 mismatch against the Python-scalar call on either side,
f16 and bf16).  The conversion follows the side: the second operand keeps
f32 precision (``.item()``), the first is cast to the tensor dtype first.
That split is torch's own: div(x_f16, 0.1) uses 0.1 at f32 while
div(0.1, x_f16) uses the f16-rounded 0.1, and the two differ on 418k of 1M
elements for a scalar that f16 cannot represent.

The scalar entry (``elemwise_nested.true_divide``, the nested-dispatch wrapper
around the common implementation) is used rather than a dedicated x/v kernel:
a direct BLOCK=8192 kernel measured 25.4 ms, slower than the pointwise tile,
because fdiv on this core is latency-bound and the pointwise launcher keeps
more work in flight.  Python-scalar div is already at aten parity (13.35 vs
13.9) and is left alone.
"""

import os

import torch

from flag_gems.runtime.backend._spacemit.ops import elemwise_nested as _en

_MIN_N = 1 << 16
_FLT = (torch.float32, torch.float16, torch.bfloat16)
_SCT = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
)


def _enabled() -> bool:
    """FLAGGEMS_SPACEMIT_DIV_FAST=0 restores the wave161 behaviour, and
    FLAGGEMS_SPACEMIT_NESTED=0 (official-baseline mode) keeps the pristine
    dispatch for every op."""
    return (
        os.environ.get("FLAGGEMS_SPACEMIT_DIV_FAST", "1") != "0"
        and os.environ.get("FLAGGEMS_SPACEMIT_NESTED", "1") != "0"
    )


def _tensor_ok(t) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.dtype in _FLT
        and t.is_contiguous()
        and t.numel() >= _MIN_N
    )


def _sct0(v) -> bool:
    return isinstance(v, torch.Tensor) and v.dim() == 0 and v.dtype in _SCT


def _scalarize(A, B):
    """(tensor, Python scalar value) or None.

    A 0-dim tensor is exactly a Python scalar of its value, but torch's
    scalar-first div converts that value to the tensor dtype before dividing
    (f16: div(0.1, x) == div(f16(0.1), x), while div(x, 0.1) keeps f32
    precision; probe w162/6, 418k of 1M elements differ on the wrong one).
    """
    if _tensor_ok(A) and _sct0(B):
        return A, B.item()
    if _tensor_ok(B) and _sct0(A):
        v = A.item()
        if B.dtype in (torch.float16, torch.bfloat16):
            v = float(torch.tensor(v, dtype=B.dtype))
        return v, B
    return None


def true_divide(A, B):
    if _enabled():
        p = _scalarize(A, B)
        if p is not None:
            return _en.true_divide(*p)
    return _en.true_divide(A, B)


def true_divide_(A, B):
    if _enabled() and _tensor_ok(A) and _sct0(B):
        _en.true_divide_(A, B.to(A.dtype).item())
        return A
    return _en.true_divide_(A, B)
