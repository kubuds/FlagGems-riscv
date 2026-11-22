# Copyright 2026, The FlagOS Contributors.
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
"""Singular values from a Gram matrix + LAPACK eigensolve.

The Triton SVD paths in ``flag_gems.ops.svd`` and ``linalg_matrix_norm`` are
built for CUDA: they tridiagonalize in fp64, use ``tl.debug_barrier`` and
``tl.atomic_add``.  The spine (SpacemiT) backend lowers none of the three --
``gpu.barrier`` is reported as "an op with unknown memory side effects",
fp64 reductions (``tl.sum`` on fp64) fail to compile, and atomics have no
lowering -- so every SVD-based norm failed to compile there.

``sigma(A)**2 = eig(A A^T)`` (wide) or ``eig(A^T A)`` (tall), with a k x k
Gram matrix where k = min(M, N).  The Gram is built in fp64 and the
symmetric eigenproblem is solved by LAPACK, both on the host: on this
backend tensors are host memory already (``flag_gems.device == "cpu"``),
the k x k problem is microseconds, and fp64 is what keeps the *smallest*
singular value accurate -- a single-precision Gram squares the condition
number, which costs ~4e-3 relative error on sigma_min at k = 256 while the
test tolerance is 2e-4.  Eigenvalues are clamped at 0 before the square
root.
"""

import numpy as np
import torch

from flag_gems.runtime import device as runtime_device

__all__ = ["use_gram_lapack_svdvals", "svdvals_gram_lapack"]


def use_gram_lapack_svdvals():
    """True on backends whose Triton SVD kernels cannot be lowered."""
    return getattr(runtime_device, "vendor_name", "") == "spacemit"


def svdvals_gram_lapack(A):
    """Singular values of ``A`` (..., M, N) in descending order, shape (..., k).

    ``A`` may be fp16/bf16/fp32/fp64; the result keeps ``A.dtype``.
    """
    in_dtype = A.dtype
    orig_shape = A.shape
    *batch_dims, m, n = orig_shape
    k = min(m, n)
    a = A.reshape(-1, m, n).detach().cpu().double().numpy()
    if m >= n:
        gram = a.transpose(0, 2, 1) @ a  # (b, n, n)
    else:
        gram = a @ a.transpose(0, 2, 1)  # (b, m, m)
    w = np.linalg.eigvalsh(gram)  # ascending, (b, k)
    s = np.sqrt(np.clip(w, 0.0, None))[:, ::-1].copy()  # descending
    out_dtype = np.float32 if in_dtype in (torch.float16, torch.bfloat16, torch.float32) else np.float64
    out = torch.from_numpy(np.ascontiguousarray(s.astype(out_dtype))).to(A.device)
    return out.reshape(*batch_dims, k).to(in_dtype)
