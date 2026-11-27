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

"""vendor vector_norm: ord in {0, 1, 2, inf} fast paths; generic elsewhere.

torch.norm / torch.linalg.vector_norm dispatch to aten::linalg_vector_norm, so
this is the entry the norm benchmarks actually measure (probe168:
aten.norm.ScalarOpt_dim 2.70 ms vs linalg_vector_norm 12.95 ms at 2048^2).

wave18 wired ord=2. wave19 adds ord=1 and ord=inf with the same narrow-carrier
kernels (probe169b, rows f32): ord=1 generic 23.6/193.2/92.0/368.2 ->
0.347/2.419/1.038/4.356 ms; ord=inf generic 2.86/13.11/4.26/39.24 ->
0.350/2.400/1.044/4.231 ms at 512^2 / 2048^2 / 512x4096 / 8192x512.

wave20 adds ord=0 (non-zero count). This is also a bug fix: the generic
implementation does `len(dim)` on an int dim and raises
`TypeError: object of type 'int' has no len()` for every ord it does not
specialise (probe174 hit it on ord=0).

wave147: ord=2 over a non-inner axis reads the original layout (reduce_nin)
instead of letting `_generic_vector_norm` run dim_compress first - that copy is
43 MB/s under use_gems(), so (64,1024,1024) f32 dim=1 cost 5651 ms against
eager 346.  torch.norm(p=2) and torch.linalg.vector_norm both land here.
wave148: ord=1 / +inf / -inf over a non-inner axis take the same route
(abs-sum / abs-max / abs-min kernels); the wave19 row kernels only cover the
inner axis, so those orders still fell into the 43 MB/s copy.
"""

import torch

from flag_gems.ops.vector_norm import vector_norm as _generic_vector_norm

from .norm_fast import (
    l0_flat_launch,
    l0_rows_launch,
    l1_flat_launch,
    l1_rows_launch,
    l3_flat_launch,
    l3_rows_launch,
    linf_flat_launch,
    linf_rows_launch,
    lneg_flat_launch,
    lneg_rows_launch,
    norm_fast_enabled,
    norm_flat_launch,
    norm_rows_launch,
)
from .norm_pow import lp_flat_launch, lp_rows_launch
from .reduce_nin import reduce_nin_launch, reduce_nin_target

# wave22: generic p carriers.  mode -> (P, NEG)
# Negative orders cost 1.5x the positive ones because 1.0/x lowers through a
# slow scalar division (~5.5 ns/elem, probe202) but they still beat both the
# generic kernel and torch.  One unreproducible 0.87 relative error showed up
# on 8192x512 in the first pass; six consecutive trials afterwards stayed at
# 2e-6, so it is recorded as an open risk rather than a known defect.
_POW = {
    "lp4": (4, False),
    "lpm1": (1, True),
    "lpm2": (2, True),
    "lpm3": (3, True),
    "lpm4": (4, True),
}

# wave148: non-inner orders that ride the reduce_nin skeleton.
_NIN_OP = {"l2": "ssq", "l1": "abssum", "linf": "absmax", "lneg": "absmin"}

_ROW_LAUNCH = {
    "l2": norm_rows_launch,
    "l1": l1_rows_launch,
    "linf": linf_rows_launch,
    "l0": l0_rows_launch,
    "l3": l3_rows_launch,
    "lneg": lneg_rows_launch,
}
_FLAT_LAUNCH = {
    "l2": norm_flat_launch,
    "l1": l1_flat_launch,
    "linf": linf_flat_launch,
    "l0": l0_flat_launch,
    "l3": l3_flat_launch,
    "lneg": lneg_flat_launch,
}


def _mode(ord):
    if ord == 2 or ord == 2.0:
        return "l2"
    if ord == 1 or ord == 1.0:
        return "l1"
    if ord == float("inf"):
        return "linf"
    if ord == float("-inf"):
        return "lneg"
    if ord == 0 or ord == 0.0:
        return "l0"
    if ord == 3 or ord == 3.0:
        return "l3"
    if ord == 4 or ord == 4.0:
        return "lp4"
    if ord == -1 or ord == -1.0:
        return "lpm1"
    if ord == -2 or ord == -2.0:
        return "lpm2"
    if ord == -3 or ord == -3.0:
        return "lpm3"
    if ord == -4 or ord == -4.0:
        return "lpm4"
    return None


_FAST_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _fast_ok(x, dtype) -> bool:
    return (
        norm_fast_enabled()
        and isinstance(x, torch.Tensor)
        and x.is_contiguous()
        and x.numel() > 0
        and x.dtype in _FAST_DTYPES
        and (dtype is None or dtype == x.dtype)
    )


def _acc_dtype(x):
    """wave29: 16-bit inputs reduce through an f32 carrier and cast in torch.

    The kernels store with `.to(Out.dtype.element_ty)`; storing f16 straight
    out of a reduce path is the wave17 spine-opt abort, so 16-bit inputs get
    an f32 out buffer and a free torch cast (probe288).
    """
    return x.dtype if x.dtype == torch.float32 else torch.float32


def _cast(out, x):
    return out if out.dtype == x.dtype else out.to(x.dtype)


def vector_norm(x, ord=2, dim=None, keepdim=False, dtype=None):
    mode = _mode(ord)
    if mode is not None and _fast_ok(x, dtype):
        pow_spec = _POW.get(mode)
        nd = x.ndim
        if not dim or (isinstance(dim, (list, tuple)) and len(dim) == nd):
            out = torch.empty([], dtype=_acc_dtype(x), device=x.device)
            if pow_spec is not None:
                ok = lp_flat_launch(x, out, x.numel(), *pow_spec)
            else:
                ok = _FLAT_LAUNCH[mode](x, out, x.numel())
            if ok:
                out = _cast(out, x)
                return out.reshape([1] * nd) if keepdim else out
        else:
            dims = list(dim) if isinstance(dim, (list, tuple)) else [dim]
            if len(dims) == 1 and isinstance(dims[0], int):
                d = dims[0] % nd
                if d == nd - 1:
                    N = x.shape[nd - 1]
                    M = x.numel() // N if N else 0
                    shape = list(x.shape)
                    shape[nd - 1] = 1
                    out = torch.empty(shape, dtype=_acc_dtype(x), device=x.device)
                    if pow_spec is not None:
                        ok = lp_rows_launch(x, out.view(-1), M, N, *pow_spec)
                    else:
                        ok = _ROW_LAUNCH[mode](x, out.view(-1), M, N)
                    if ok:
                        out = _cast(out, x)
                        return out if keepdim else out.squeeze(nd - 1)
                elif mode in _NIN_OP:
                    # wave147/148: middle / first axis - read the original
                    # layout instead of paying dim_compress (43 MB/s) before
                    # reducing. (64,1024,1024) f32 dim=1 was 5651 ms against
                    # eager 346 for ord=2; ord=1/inf had no non-inner path at
                    # all until wave148.
                    t = reduce_nin_target(x, dim)
                    if t is not None:
                        M, N, K = t
                        shape = list(x.shape)
                        if keepdim:
                            shape[d] = 1
                        else:
                            del shape[d]
                        out = torch.empty(shape, dtype=_acc_dtype(x), device=x.device)
                        if reduce_nin_launch(x, out, _NIN_OP[mode], M, N, K):
                            return _cast(out, x)
    return _generic_vector_norm(x, ord=ord, dim=dim, keepdim=keepdim, dtype=dtype)
