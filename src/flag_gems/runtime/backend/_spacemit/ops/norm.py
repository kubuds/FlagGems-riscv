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

"""vendor norm: p=2 fast paths (wave18) + dim=None scalar fix + non-inner
copy-free route (wave147 for p=2, wave148 for p in {1, +inf, -inf}); generic
elsewhere."""

import torch

from flag_gems.ops.norm import norm as _generic_norm

from .norm_fast import norm_fast_enabled, norm_flat_launch, norm_rows_launch
from .reduce_nin import reduce_nin_launch, reduce_nin_target

_FAST_DTYPES = (torch.float32, torch.float16, torch.bfloat16)

# wave148: non-inner orders that ride the reduce_nin skeleton.  torch.norm
# lands in vector_norm for the usual benchmark, but aten::norm.ScalarOpt_dim
# reaches this wrapper directly, so both entries carry the route.
_P_OP = {2: "ssq", 1: "abssum", float("inf"): "absmax", float("-inf"): "absmin"}


def _fast_ok(x) -> bool:
    return (
        norm_fast_enabled()
        and isinstance(x, torch.Tensor)
        and x.is_contiguous()
        and x.numel() > 0
        and x.dtype in _FAST_DTYPES
    )


def _acc_dtype(x):
    return x.dtype if x.dtype == torch.float32 else torch.float32


def _cast(out, x):
    return out if out.dtype == x.dtype else out.to(x.dtype)


def norm(x, p=2, dim=None, keepdim=False):
    op = _P_OP.get(p)
    if op is not None and _fast_ok(x):
        if dim is None:
            # torch.norm(x, 2) returns a 0-dim tensor
            if op == "ssq":
                out = torch.empty([], dtype=_acc_dtype(x), device=x.device)
                if norm_flat_launch(x, out, x.numel()):
                    return _cast(out, x)
        else:
            # aten::norm.ScalarOpt_dim takes dim as int[1]
            dims = list(dim) if isinstance(dim, (list, tuple)) else [dim]
            nd = x.ndim
            if len(dims) == 1 and isinstance(dims[0], int) and nd >= 1:
                d = dims[0] % nd
                if op == "ssq" and d == nd - 1:
                    N = x.shape[nd - 1]
                    M = x.numel() // N if N else 0
                    shape = list(x.shape)
                    shape[nd - 1] = 1
                    out = torch.empty(shape, dtype=_acc_dtype(x), device=x.device)
                    if norm_rows_launch(x, out.view(-1), M, N):
                        out = _cast(out, x)
                        return out if keepdim else out.squeeze(nd - 1)
                else:
                    # wave147/148: middle / first axis - read the original
                    # layout instead of paying dim_compress (43 MB/s) before
                    # reducing.
                    t = reduce_nin_target(x, dim)
                    if t is not None:
                        M, N, K = t
                        shape = list(x.shape)
                        if keepdim:
                            shape[d] = 1
                        else:
                            del shape[d]
                        out = torch.empty(shape, dtype=_acc_dtype(x), device=x.device)
                        if reduce_nin_launch(x, out, op, M, N, K):
                            return _cast(out, x)
    return _generic_norm(x, p=p, dim=dim, keepdim=keepdim)


def norm_scalar(x, p=2):
    return norm(x, p=p, dim=None, keepdim=False)


def norm_scalaropt_dim(x, p, dim, keepdim=False):
    return norm(x, p=p, dim=dim, keepdim=keepdim)
