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

import triton
import triton.language as tl

from flag_gems.utils import pointwise_dynamic

logger = logging.getLogger(__name__)

# wave166 (spacemit): the backend's plain tl.maximum/tl.minimum lower to
# fmax/fmin, so a NaN input was replaced by the bound instead of being kept.
# Every aten clamp kernel keeps the NaN, so the family passes
# propagate_nan=ALL.  The two scalar one-sided entries are the exception: aten
# routes them through std::max/std::min, which also leave a NaN *bound* alone
# (the comparison is false and the input survives), so they are an explicit
# compare-select instead.


@pointwise_dynamic(promotion_methods=[(0, 1, 2, "DEFAULT")])
@triton.jit
def clamp_func_tensor(x, mini, maxi):
    return tl.minimum(
        maxi,
        tl.maximum(mini, x.to(tl.float32), propagate_nan=tl.PropagateNan.ALL),
        propagate_nan=tl.PropagateNan.ALL,
    )


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def clamp_func_min_tensor(x, mini):
    return tl.maximum(mini, x.to(tl.float32), propagate_nan=tl.PropagateNan.ALL)


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def clamp_func_max_tensor(x, maxi):
    return tl.minimum(maxi, x.to(tl.float32), propagate_nan=tl.PropagateNan.ALL)


def clamp_tensor(A, mini=None, maxi=None):
    logger.debug("GEMS CLAMP TENSOR")
    if mini is None and maxi is None:
        raise ValueError("At least one of mini or maxi must not be None")
    elif mini is None:
        return clamp_func_max_tensor(A, maxi)
    elif maxi is None:
        return clamp_func_min_tensor(A, mini)
    else:
        return clamp_func_tensor(A, mini, maxi)


def clamp_tensor_(A, mini=None, maxi=None):
    logger.debug("GEMS CLAMP_ TENSOR")
    if mini is None and maxi is None:
        raise ValueError("At least one of mini or maxi must not be None")
    elif mini is None:
        return clamp_func_max_tensor(A, maxi, out0=A)
    elif maxi is None:
        return clamp_func_min_tensor(A, mini, out0=A)
    else:
        return clamp_func_tensor(A, mini, maxi, out0=A)


# wave169: aten::clamp_min.Tensor / clamp_max.Tensor (and the in-place
# overloads) were never intercepted -- they ran pure aten on this backend.
# Semantically they are clamp(x, min=tensor) / clamp(x, max=tensor), so they
# share the tensor-bound implementation.

def clamp_min_tensor(A, min_value):
    logger.debug("GEMS CLAMP_MIN TENSOR")
    return clamp_tensor(A, mini=min_value)


def clamp_max_tensor(A, max_value):
    logger.debug("GEMS CLAMP_MAX TENSOR")
    return clamp_tensor(A, maxi=max_value)


def clamp_min_tensor_(A, min_value):
    logger.debug("GEMS CLAMP_MIN_ TENSOR")
    return clamp_tensor_(A, mini=min_value)


def clamp_max_tensor_(A, max_value):
    logger.debug("GEMS CLAMP_MAX_ TENSOR")
    return clamp_tensor_(A, maxi=max_value)


# wave170: the out= overloads (clamp.out / clamp.Tensor_out / clamp_min.out /
# clamp_min.Tensor_out / clamp_max.out / clamp_max.Tensor_out) were never
# registered -- on this backend every torch.clamp*(..., out=...) call ran pure
# aten.  The generic implementations below write straight through the pointwise
# kernel; the spacemit backend overrides them with the direct-launch fast path.

def clamp_tensor_out(A, mini=None, maxi=None, *, out=None):
    logger.debug("GEMS CLAMP TENSOR OUT")
    if out is None:
        return clamp_tensor(A, mini, maxi)
    if mini is None and maxi is None:
        raise ValueError("At least one of mini or maxi must not be None")
    elif mini is None:
        clamp_func_max_tensor(A, maxi, out0=out)
    elif maxi is None:
        clamp_func_min_tensor(A, mini, out0=out)
    else:
        clamp_func_tensor(A, mini, maxi, out0=out)
    return out


def clamp_min_tensor_out(A, min_value, *, out=None):
    logger.debug("GEMS CLAMP_MIN TENSOR OUT")
    if out is None:
        return clamp_min_tensor(A, min_value)
    clamp_func_min_tensor(A, min_value, out0=out)
    return out


def clamp_max_tensor_out(A, max_value, *, out=None):
    logger.debug("GEMS CLAMP_MAX TENSOR OUT")
    if out is None:
        return clamp_max_tensor(A, max_value)
    clamp_func_max_tensor(A, max_value, out0=out)
    return out


@pointwise_dynamic(
    is_tensor=[True, False, False], promotion_methods=[(0, 1, 2, "DEFAULT")]
)
@triton.jit
def clamp_func(x, mini, maxi):
    return tl.minimum(
        maxi,
        tl.maximum(mini, x.to(tl.float32), propagate_nan=tl.PropagateNan.ALL),
        propagate_nan=tl.PropagateNan.ALL,
    )


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def clamp_func_min(x, mini):
    # aten routes the scalar one-sided clamp through std::max: a NaN input
    # survives, a NaN bound is ignored.  fmax already ignores the NaN bound;
    # the select puts the input's NaN back (probe w166/7: 9-17% over the
    # propagate_nan=ALL lowering, which is exact but slower here).
    xf = x.to(tl.float32)
    return tl.where(xf != xf, xf, tl.maximum(mini, xf))


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def clamp_func_max(x, maxi):
    xf = x.to(tl.float32)
    return tl.where(xf != xf, xf, tl.minimum(maxi, xf))


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def clamp_min_func(x, mini):
    return tl.maximum(mini, x.to(tl.float32), propagate_nan=tl.PropagateNan.ALL)


def clamp_min(A, mini):
    logger.debug("GEMS CLAMP MIN")
    if mini is None:
        raise ValueError("Mini must not be None")
    return clamp_min_func(A, mini)


def clamp_min_(A, mini):
    logger.debug("GEMS CLAMP_ MIN")
    if mini is None:
        raise ValueError("Mini must not be None")
    return clamp_min_func(A, mini, out0=A)


def clamp(A, mini=None, maxi=None):
    logger.debug("GEMS CLAMP")
    if mini is None and maxi is None:
        raise ValueError("At least one of mini or maxi must not be None")
    elif mini is None:
        return clamp_func_max(A, maxi)
    elif maxi is None:
        return clamp_func_min(A, mini)
    else:
        return clamp_func(A, mini, maxi)


def clamp_(A, mini=None, maxi=None):
    logger.debug("GEMS CLAMP_")
    if mini is None and maxi is None:
        raise ValueError("At least one of mini or maxi must not be None")
    elif mini is None:
        return clamp_func_max(A, maxi, out0=A)
    elif maxi is None:
        return clamp_func_min(A, mini, out0=A)
    else:
        return clamp_func(A, mini, maxi, out0=A)


def clamp_out(A, mini=None, maxi=None, *, out=None):
    logger.debug("GEMS CLAMP OUT")
    if out is None:
        return clamp(A, mini, maxi)
    if mini is None and maxi is None:
        raise ValueError("At least one of mini or maxi must not be None")
    elif mini is None:
        clamp_func_max(A, maxi, out0=out)
    elif maxi is None:
        clamp_func_min(A, mini, out0=out)
    else:
        clamp_func(A, mini, maxi, out0=out)
    return out


def clamp_min_out(A, min_value, *, out=None):
    logger.debug("GEMS CLAMP_MIN OUT")
    if out is None:
        return clamp_min(A, min_value)
    clamp_min_func(A, min_value, out0=out)
    return out
