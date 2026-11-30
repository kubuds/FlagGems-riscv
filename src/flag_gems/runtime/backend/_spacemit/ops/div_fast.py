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

"""0-dim tensor operands on div (wave162), every aten entry point (wave163).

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

wave163 adds the remaining aten entry points: ``div.out`` / ``true_divide.out``
(``true_divide_out``), ``true_divide.Tensor`` (``true_divide_tensor``) and
``divide.Tensor`` (``divide``).  The last two live in their own modules that
captured the pristine ``flag_gems.ops.div.true_divide`` at import time, so a
backend override of the name ``true_divide`` never reached them; they need
symbols of their own.  The out variant keeps the same side-dependent cast and
calls the nested out entry, whose output dtype handling is the one the
non-0-dim path already uses.
"""

import logging
import os

import torch

from flag_gems.runtime.backend._spacemit.ops import elemwise_nested as _en

# The upstream symbols these wrappers replace each log one debug line on their
# own logger, and the upstream dispatch tests assert it (tests/test_divide.py,
# tests/test_true_divide.py).  Keep the same logger names and messages so the
# wrappers stay observably identical.
_log_td = logging.getLogger("flag_gems.ops.true_divide")
_log_td_ = logging.getLogger("flag_gems.ops.true_divide_")
_log_div = logging.getLogger("flag_gems.ops.divide")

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
    # In-place: B is always the second operand, and aten computes in f32 opmath
    # with the wrapped scalar unrounded before casting the result back into A.
    # Rounding the scalar to A.dtype first is a different (1-ulp-off) result:
    # f16 tensor with an f32 0-dim 0.1 differed on 373k of 1M elements
    # (probe w163/10).  ``.item()`` matches aten for every mixed dtype pair.
    if _enabled() and _tensor_ok(A) and _sct0(B):
        _en.true_divide_(A, B.item())
        return A
    return _en.true_divide_(A, B)


def true_divide_out(A, B, out=None):
    """aten div.out / true_divide.out.

    Without the route the 0-dim operand took true_div_func (two tensors, rank-2
    broadcast) into ``out0=out``; the scalar entry is the same kernel family
    the tensor/scalar path already uses.  Output dtype conversion is left to
    the nested out entry so a mixed ``out`` dtype behaves as before.

    Only a same-dtype out may take the scalar entry: out is a promotion
    participant in aten, so with a wider out (f16 inputs, f32 out) aten computes
    at f32, while the nested tensor-scalar kernel computes at the tensor dtype
    and casts afterwards (probe w163/2: 1.05M of 1M words differ).  The
    two-tensor path computes at the promoted dtype and stays exact; it is only
    the mixed-dtype out case, so it keeps the old route.
    """
    if _enabled() and isinstance(out, torch.Tensor):
        p = _scalarize(A, B)
        if p is not None:
            t = p[0] if isinstance(p[0], torch.Tensor) else p[1]
            if out.dtype == t.dtype:
                return _en.true_divide_out(p[0], p[1], out)
    return _en.true_divide_out(A, B, out)


def true_divide_tensor(A, B):
    """aten true_divide.Tensor (and torch.true_divide(a, b))."""
    _log_td.debug("GEMS TRUE_DIVIDE")
    return true_divide(A, B)


def true_divide_tensor_(A, B):
    """aten true_divide_.Tensor."""
    _log_td_.debug("GEMS TRUE_DIVIDE_")
    return true_divide_(A, B)


def divide(A, B):
    """aten divide.Tensor (torch.divide(a, b) with two tensors)."""
    _log_div.debug("GEMS DIVIDE")
    return true_divide(A, B)
