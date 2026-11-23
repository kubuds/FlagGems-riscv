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
import os

import torch
import triton
import triton.language as tl
from torch import Tensor

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, tl_extra_shim

logger = logging.getLogger(__name__)
rsqrt = tl_extra_shim.rsqrt


def make_3d_for_bn(input: Tensor) -> Tensor:
    """
    Converts the input to a 3D view for batch normalization.

    Args:
        input: Input to render 3D.

    Returns:
        Input's 3D view.
    """
    if input.ndim == 2:
        input = input.unsqueeze(-1)

    elif input.ndim >= 4:
        input = input.flatten(2, -1)

    return input


# NOTE: This part of the kernel code is copied and modified
# from the https://github.com/BobMcDear/attorch codebase.


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("batch_norm"),
    key=["batch_dim", "spatial_dim"],
    restore_value=["running_mean_pointer", "running_var_pointer"],
)
@triton.heuristics(runtime.get_heuristic_config("batch_norm"))
@triton.jit
def batch_norm_forward_kernel(
    input_pointer,
    weight_pointer,
    bias_pointer,
    mean_pointer,
    inv_std_pointer,
    output_pointer,
    running_mean_pointer,
    running_var_pointer,
    batch_dim,
    spatial_dim,
    input_batch_stride,
    input_feat_stride,
    input_spatial_stride,
    output_batch_stride,
    output_feat_stride,
    output_spatial_stride,
    momentum,
    eps,
    is_train: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    feat_pid = tl.program_id(axis=0)

    # traning mode default track_running_stat
    if is_train:
        mean = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        var = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        cnt = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)

        m_num_steps = tl.cdiv(batch_dim, BLOCK_M)
        n_num_steps = tl.cdiv(spatial_dim, BLOCK_N)

        for m_step in range(0, m_num_steps):
            for n_step in range(0, n_num_steps):
                spatial_offset = n_step * BLOCK_N + tl.arange(0, BLOCK_N)
                spatial_mask = spatial_offset < spatial_dim

                batch_offset = m_step * BLOCK_M + tl.arange(0, BLOCK_M)
                batch_mask = batch_offset < batch_dim

                curr_input_pointer = (
                    input_pointer
                    + input_feat_stride * feat_pid
                    + input_batch_stride * batch_offset[:, None]
                    + input_spatial_stride * spatial_offset[None, :]
                )

                mask = batch_mask[:, None] & spatial_mask[None, :]
                curr_input = tl.load(curr_input_pointer, mask=mask).to(tl.float32)

                step = m_step * n_num_steps + n_step + 1
                new_mean = tl.where(mask, mean + (curr_input - mean) / step, mean)
                new_var = tl.where(
                    mask, var + (curr_input - new_mean) * (curr_input - mean), var
                )
                cnt += mask.to(tl.int32)
                mean = new_mean
                var = new_var

        final_mean = tl.sum(mean * cnt) / (batch_dim * spatial_dim)
        var = tl.sum(var + cnt * (mean - final_mean) * (mean - final_mean)) / (
            batch_dim * spatial_dim
        )
        inv_std = rsqrt(var + eps)
        mean = final_mean

        tl.store(feat_pid + mean_pointer, mean)
        tl.store(feat_pid + inv_std_pointer, inv_std)

        running_mean_pointer += feat_pid
        running_var_pointer += feat_pid

        running_mean = tl.load(running_mean_pointer)
        running_var = tl.load(running_var_pointer)

        n = batch_dim * spatial_dim
        tl.store(running_mean_pointer, (1 - momentum) * running_mean + momentum * mean)
        tl.store(
            running_var_pointer,
            (1 - momentum) * running_var + momentum * var * n / (n - 1),
        )

    else:
        mean = tl.load(feat_pid + running_mean_pointer)
        inv_std = rsqrt(tl.load(feat_pid + running_var_pointer) + eps)

    if weight_pointer:
        weight = tl.load(feat_pid + weight_pointer).to(tl.float32)
    else:
        weight = 1.0
    if bias_pointer:
        bias = tl.load(feat_pid + bias_pointer).to(tl.float32)
    else:
        bias = 0.0

    for m_step in range(0, tl.cdiv(batch_dim, BLOCK_M)):
        for n_step in range(0, tl.cdiv(spatial_dim, BLOCK_N)):
            batch_offset = m_step * BLOCK_M + tl.arange(0, BLOCK_M)
            batch_mask = batch_offset < batch_dim

            spatial_offset = n_step * BLOCK_N + tl.arange(0, BLOCK_N)
            spatial_mask = spatial_offset < spatial_dim

            curr_input_pointer = (
                input_pointer
                + input_feat_stride * feat_pid
                + input_batch_stride * batch_offset[:, None]
                + input_spatial_stride * spatial_offset[None, :]
            )
            curr_output_pointer = (
                output_pointer
                + output_feat_stride * feat_pid
                + output_batch_stride * batch_offset[:, None]
                + output_spatial_stride * spatial_offset[None, :]
            )

            curr_input = tl.load(
                curr_input_pointer, mask=batch_mask[:, None] & spatial_mask[None, :]
            ).to(tl.float32)
            output = weight * (curr_input - mean) * inv_std + bias

            tl.store(
                curr_output_pointer,
                output,
                mask=batch_mask[:, None] & spatial_mask[None, :],
            )


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("batch_norm"),
    key=["batch_dim", "spatial_dim"],
)
@triton.heuristics(runtime.get_heuristic_config("batch_norm"))
@triton.jit
def batch_norm_backward_kernel(
    output_grad_pointer,
    input_pointer,
    mean_pointer,
    inv_std_pointer,
    weight_pointer,
    input_grad_pointer,
    weight_grad_pointer,
    bias_grad_pointer,
    batch_dim,
    spatial_dim,
    output_grad_batch_stride,
    output_grad_feat_stride,
    output_grad_spatial_stride,
    input_batch_stride,
    input_feat_stride,
    input_spatial_stride,
    input_grad_batch_stride,
    input_grad_feat_stride,
    input_grad_spatial_stride,
    input_grad_mask: tl.constexpr,
    weight_grad_mask: tl.constexpr,
    bias_grad_mask: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    feat_pid = tl.program_id(axis=0)

    mean = tl.load(feat_pid + mean_pointer).to(tl.float32)
    inv_std = tl.load(feat_pid + inv_std_pointer).to(tl.float32)

    term1 = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    term2 = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    for m_step in range(0, tl.cdiv(batch_dim, BLOCK_M)):
        for n_step in range(0, tl.cdiv(spatial_dim, BLOCK_N)):
            batch_offset = m_step * BLOCK_M + tl.arange(0, BLOCK_M)
            batch_mask = batch_offset < batch_dim

            spatial_offset = n_step * BLOCK_N + tl.arange(0, BLOCK_N)
            spatial_mask = spatial_offset < spatial_dim

            curr_output_grad_pointer = (
                output_grad_pointer
                + output_grad_feat_stride * feat_pid
                + output_grad_batch_stride * batch_offset[:, None]
                + output_grad_spatial_stride * spatial_offset[None, :]
            )
            curr_input_pointer = (
                input_pointer
                + input_feat_stride * feat_pid
                + input_batch_stride * batch_offset[:, None]
                + input_spatial_stride * spatial_offset[None, :]
            )

            mask = batch_mask[:, None] & spatial_mask[None, :]
            curr_input = tl.load(curr_input_pointer, mask=mask).to(tl.float32)

            curr_pre_lin = (curr_input - mean) * inv_std
            curr_output_grad = tl.load(curr_output_grad_pointer, mask=mask).to(
                tl.float32
            )

            term1 += curr_pre_lin * curr_output_grad
            term2 += curr_output_grad

    term1 = tl.sum(term1)
    term2 = tl.sum(term2)

    if weight_grad_mask:
        tl.store(feat_pid + weight_grad_pointer, term1)
    if bias_grad_mask:
        tl.store(feat_pid + bias_grad_pointer, term2)

    if not input_grad_mask:
        return

    if weight_pointer:
        weight = tl.load(feat_pid + weight_pointer).to(tl.float32)
    else:
        weight = 1.0

    count = batch_dim * spatial_dim

    for m_step in range(0, tl.cdiv(batch_dim, BLOCK_M)):
        for n_step in range(0, tl.cdiv(spatial_dim, BLOCK_N)):
            batch_offset = m_step * BLOCK_M + tl.arange(0, BLOCK_M)
            batch_mask = batch_offset < batch_dim

            spatial_offset = n_step * BLOCK_N + tl.arange(0, BLOCK_N)
            spatial_mask = spatial_offset < spatial_dim

            curr_output_grad_pointer = (
                output_grad_pointer
                + output_grad_feat_stride * feat_pid
                + output_grad_batch_stride * batch_offset[:, None]
                + output_grad_spatial_stride * spatial_offset[None, :]
            )
            curr_input_pointer = (
                input_pointer
                + input_feat_stride * feat_pid
                + input_batch_stride * batch_offset[:, None]
                + input_spatial_stride * spatial_offset[None, :]
            )
            curr_input_grad_pointer = (
                input_grad_pointer
                + input_grad_feat_stride * feat_pid
                + input_grad_batch_stride * batch_offset[:, None]
                + input_grad_spatial_stride * spatial_offset[None, :]
            )

            curr_input = tl.load(
                curr_input_pointer, mask=batch_mask[:, None] & spatial_mask[None, :]
            ).to(tl.float32)
            curr_pre_lin = (curr_input - mean) * inv_std
            curr_output_grad = tl.load(
                curr_output_grad_pointer,
                mask=batch_mask[:, None] & spatial_mask[None, :],
            ).to(tl.float32)
            curr_input_grad = (
                inv_std
                * weight
                * (curr_output_grad - (term1 * curr_pre_lin + term2) / count)
            )
            tl.store(
                curr_input_grad_pointer,
                curr_input_grad,
                mask=batch_mask[:, None] & spatial_mask[None, :],
            )


def batch_norm_composed(
    input_3d: Tensor,
    batch_dim: int,
    feat_dim: int,
    spatial_dim: int,
    weight=None,
    bias=None,
    running_mean=None,
    running_var=None,
    has_running: bool = False,
    momentum=0.1,
    eps=1e-05,
    training: bool = True,
):
    """Batch normalization from reductions and pointwise ops.

    The fused kernel's training branch keeps three ``BLOCK_M x BLOCK_N`` tiles
    (mean/var/cnt) loop-carried; spine-opt cannot bufferize that ``scf.for``
    ("cannot avoid RaW conflict"), so every training call failed to compile
    there.  Reductions and pointwise ops have no such limitation.

    The fused kernel also branches on ``if weight_pointer:`` while tracing; on
    this backend an inference call for a ``spatial_dim == 1`` shape that
    follows a training call for the same shape takes the weight-free branch
    (output becomes ``x + bias``: the affine weight is silently dropped).
    Normalizing here keeps both modes on one implementation.

    ``input_3d`` is the ``(batch, feature, spatial)`` view; ``has_running``
    says whether ``running_mean``/``running_var`` are real buffers that must
    be updated in place (``None`` inputs are replaced by a dummy upstream).
    Returns ``(output_3d, save_mean, save_invstd)``; the two saved tensors are
    empty in inference mode, matching aten.
    """
    acc = (
        torch.float32
        if input_3d.dtype in (torch.float16, torch.bfloat16)
        else input_3d.dtype
    )
    n = batch_dim * spatial_dim
    if training:
        flat = input_3d.transpose(0, 1).contiguous().reshape(feat_dim, n).to(acc)
        s1 = flat.sum(dim=1)
        s2 = (flat * flat).sum(dim=1)
        mean32 = s1 / n
        var32 = (s2 / n - mean32 * mean32).clamp_min(0.0)
        inv32 = torch.rsqrt(var32 + eps)
        if has_running:
            mom = 0.0 if momentum is None else momentum
            unbiased = var32 * (n / (n - 1)) if n > 1 else var32
            running_mean.copy_(
                ((1 - mom) * running_mean.to(acc) + mom * mean32).to(running_mean.dtype)
            )
            running_var.copy_(
                ((1 - mom) * running_var.to(acc) + mom * unbiased).to(running_var.dtype)
            )
        save_mean = mean32.to(input_3d.dtype)
        save_invstd = inv32.to(input_3d.dtype)
    else:
        if not has_running:
            raise RuntimeError(
                "batch_norm(training=False) requires running_mean and running_var"
            )
        mean32 = running_mean.to(acc)
        inv32 = torch.rsqrt(running_var.to(acc) + eps)
        save_mean = torch.empty(0, dtype=input_3d.dtype, device=input_3d.device)
        save_invstd = torch.empty(0, dtype=input_3d.dtype, device=input_3d.device)

    output = (input_3d.to(acc) - mean32[None, :, None]) * inv32[None, :, None]
    if weight is not None:
        output = output * weight.to(acc)[None, :, None]
    if bias is not None:
        output = output + bias.to(acc)[None, :, None]
    return output.to(input_3d.dtype), save_mean, save_invstd


def batch_norm(
    input: Tensor,
    weight=None,
    bias=None,
    running_mean=None,  # self.running_mean if not self.training or self.track_running_state else None
    running_var=None,
    training=False,  # (self.running_mean is None) and (self.running_var is None)
    momentum=0.1,
    eps=1e-05,
):
    logger.debug("GEMS BATCHNORM FORWARD")

    input_3d = make_3d_for_bn(input)

    batch_dim, feat_dim, spatial_dim = input_3d.shape

    has_running = running_mean is not None and running_var is not None
    running_mean = input if running_mean is None else running_mean
    running_var = input if running_var is None else running_var

    if os.environ.get("FLAGGEMS_SPACEMIT_BN_COMPOSED", "1") != "0":
        output, mean, inv_std = batch_norm_composed(
            input_3d,
            batch_dim,
            feat_dim,
            spatial_dim,
            weight,
            bias,
            running_mean,
            running_var,
            has_running,
            momentum,
            eps,
            training,
        )
        return output.reshape(input.shape), mean, inv_std

    output = torch.empty_like(input_3d)

    mean = torch.empty(feat_dim, device=input.device, dtype=input.dtype)
    inv_std = torch.empty(feat_dim, device=input.device, dtype=input.dtype)

    # Launches 1D grid where each program operates over one feature.
    with torch_device_fn.device(input.device):
        batch_norm_forward_kernel[(feat_dim,)](
            input_3d,
            weight,
            bias,
            mean,
            inv_std,
            output,
            running_mean,
            running_var,
            batch_dim,
            spatial_dim,
            *input_3d.stride(),
            *output.stride(),
            momentum,
            eps,
            is_train=training,
        )

    return output.view_as(input), mean, inv_std


def _bn_bwd_blocks(batch_dim, spatial_dim):
    """Chunking for the chunked backward kernels.

    ``grid = (feat, nb, ns)``; every program reduces its own slice and the
    finalize kernel adds the partials.  The numbers come from a sweep on the
    K3: 8x512 tiles with roughly 100-200 programs in total.
    """
    nb = min(8, max(1, -(-batch_dim // 256)))
    ns = min(8, max(1, -(-spatial_dim // 8192)))
    return nb, ns, 8, 512


@triton.jit
def _bn_bwd_stats_kernel(
    grad_out_pointer,
    input_pointer,
    mean_pointer,
    inv_std_pointer,
    part1_pointer,
    part2_pointer,
    batch_dim,
    spatial_dim,
    nb,
    ns,
    grad_out_batch_stride,
    grad_out_feat_stride,
    grad_out_spatial_stride,
    input_batch_stride,
    input_feat_stride,
    input_spatial_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """term1 = sum((x - mean) * inv_std * g), term2 = sum(g) over one slice.

    Scalars are accumulated inside the loop and reduced with explicit axes:
    a full ``tl.sum`` on a small tile returns NaN on this backend, and a
    loop-carried 2-D tile cannot be bufferized.
    """
    feat_pid = tl.program_id(0)
    b_pid = tl.program_id(1)
    s_pid = tl.program_id(2)

    mean = tl.load(mean_pointer + feat_pid).to(tl.float32)
    inv_std = tl.load(inv_std_pointer + feat_pid).to(tl.float32)

    b_lo = (batch_dim * b_pid) // nb
    b_hi = (batch_dim * (b_pid + 1)) // nb
    s_lo = (spatial_dim * s_pid) // ns
    s_hi = (spatial_dim * (s_pid + 1)) // ns

    term1 = 0.0
    term2 = 0.0
    for m_start in range(b_lo, b_hi, BLOCK_M):
        batch_offset = m_start + tl.arange(0, BLOCK_M)
        for n_start in range(s_lo, s_hi, BLOCK_N):
            spatial_offset = n_start + tl.arange(0, BLOCK_N)
            mask = (batch_offset < b_hi)[:, None] & (spatial_offset < s_hi)[None, :]
            grad_out = tl.load(
                grad_out_pointer
                + grad_out_feat_stride * feat_pid
                + grad_out_batch_stride * batch_offset[:, None]
                + grad_out_spatial_stride * spatial_offset[None, :],
                mask=mask,
            ).to(tl.float32)
            curr_input = tl.load(
                input_pointer
                + input_feat_stride * feat_pid
                + input_batch_stride * batch_offset[:, None]
                + input_spatial_stride * spatial_offset[None, :],
                mask=mask,
            ).to(tl.float32)
            pre_lin = (curr_input - mean) * inv_std
            term1 += tl.sum(tl.sum(pre_lin * grad_out, axis=0), axis=0)
            term2 += tl.sum(tl.sum(grad_out, axis=0), axis=0)

    part = feat_pid * (nb * ns) + b_pid * ns + s_pid
    tl.store(part1_pointer + part, term1)
    tl.store(part2_pointer + part, term2)


@triton.jit
def _bn_bwd_dx_kernel(
    grad_out_pointer,
    input_pointer,
    mean_pointer,
    inv_std_pointer,
    weight_pointer,
    term1_pointer,
    term2_pointer,
    input_grad_pointer,
    batch_dim,
    spatial_dim,
    nb,
    ns,
    grad_out_batch_stride,
    grad_out_feat_stride,
    grad_out_spatial_stride,
    input_batch_stride,
    input_feat_stride,
    input_spatial_stride,
    input_grad_batch_stride,
    input_grad_feat_stride,
    input_grad_spatial_stride,
    has_weight: tl.constexpr,
    is_train: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    feat_pid = tl.program_id(0)
    b_pid = tl.program_id(1)
    s_pid = tl.program_id(2)

    mean = tl.load(mean_pointer + feat_pid).to(tl.float32)
    inv_std = tl.load(inv_std_pointer + feat_pid).to(tl.float32)
    if has_weight:
        weight = tl.load(weight_pointer + feat_pid).to(tl.float32)
    else:
        weight = 1.0

    b_lo = (batch_dim * b_pid) // nb
    b_hi = (batch_dim * (b_pid + 1)) // nb
    s_lo = (spatial_dim * s_pid) // ns
    s_hi = (spatial_dim * (s_pid + 1)) // ns

    if is_train:
        term1 = tl.load(term1_pointer + feat_pid)
        term2 = tl.load(term2_pointer + feat_pid)
        count = batch_dim * spatial_dim

    for m_start in range(b_lo, b_hi, BLOCK_M):
        batch_offset = m_start + tl.arange(0, BLOCK_M)
        for n_start in range(s_lo, s_hi, BLOCK_N):
            spatial_offset = n_start + tl.arange(0, BLOCK_N)
            mask = (batch_offset < b_hi)[:, None] & (spatial_offset < s_hi)[None, :]
            grad_out = tl.load(
                grad_out_pointer
                + grad_out_feat_stride * feat_pid
                + grad_out_batch_stride * batch_offset[:, None]
                + grad_out_spatial_stride * spatial_offset[None, :],
                mask=mask,
            ).to(tl.float32)
            if is_train:
                curr_input = tl.load(
                    input_pointer
                    + input_feat_stride * feat_pid
                    + input_batch_stride * batch_offset[:, None]
                    + input_spatial_stride * spatial_offset[None, :],
                    mask=mask,
                ).to(tl.float32)
                pre_lin = (curr_input - mean) * inv_std
                grad = inv_std * weight * (
                    grad_out - (term1 * pre_lin + term2) / count
                )
            else:
                grad = grad_out * inv_std * weight
            tl.store(
                input_grad_pointer
                + input_grad_feat_stride * feat_pid
                + input_grad_batch_stride * batch_offset[:, None]
                + input_grad_spatial_stride * spatial_offset[None, :],
                grad,
                mask=mask,
            )


def batch_norm_backward_triton(
    grad_out_3d: Tensor,
    input_3d: Tensor,
    weight,
    save_mean,
    save_invstd,
    output_mask,
    training: bool = True,
):
    """Chunked backward kernels: ``(feat, batch chunk, spatial chunk)`` grid.

    Same maths as :func:`batch_norm_backward_composed`, but two Triton passes
    instead of a handful of framework ops.  Measured on the K3 against eager:
    137 ms vs 53 ms at ``(2050, 16, 32, 32)``, 54 ms vs 18 ms at
    ``(8, 32, 224, 224)`` — about 20x faster than the composed path there.  Small
    tensors stay launch-bound (1-7 ms, 8-25x off eager).
    """
    batch_dim, feat_dim, spatial_dim = input_3d.shape
    grad_out_3d = grad_out_3d.contiguous()
    input_3d = input_3d.contiguous()
    dtype = input_3d.dtype
    device = input_3d.device

    nb, ns, block_m, block_n = _bn_bwd_blocks(batch_dim, spatial_dim)
    num_parts = nb * ns

    need_dx = bool(output_mask[0])
    need_dw = bool(output_mask[1])
    need_db = bool(output_mask[2])
    # Eval mode still needs the reduction terms for the weight/bias gradients;
    # only the input gradient degenerates to grad_out * inv_std * weight.
    stats_needed = (training and need_dx) or need_dw or need_db

    term1 = torch.empty(feat_dim, dtype=torch.float32, device=device)
    term2 = torch.empty(feat_dim, dtype=torch.float32, device=device)
    input_grad = torch.empty_like(input_3d) if need_dx else torch.zeros(
        1, dtype=dtype, device=device
    )
    weight_grad = torch.empty(feat_dim, dtype=dtype, device=device) if need_dw else None
    bias_grad = torch.empty(feat_dim, dtype=dtype, device=device) if need_db else None

    if stats_needed:
        part1 = torch.empty(feat_dim * num_parts, dtype=torch.float32, device=device)
        part2 = torch.empty_like(part1)
        _bn_bwd_stats_kernel[(feat_dim, nb, ns)](
            grad_out_3d,
            input_3d,
            save_mean,
            save_invstd,
            part1,
            part2,
            batch_dim,
            spatial_dim,
            nb,
            ns,
            *grad_out_3d.stride(),
            *input_3d.stride(),
            block_m,
            block_n,
            num_warps=4,
        )
        # Add the partials on the host side: a second Triton kernel here would
        # need a full ``tl.sum`` over a tiny 1-D tile, which returns NaN on this
        # backend.  ``num_parts`` is at most 64, so the framework reduction is
        # free.
        if num_parts == 1:
            term1 = part1
            term2 = part2
        else:
            term1 = part1.view(feat_dim, num_parts).sum(dim=1)
            term2 = part2.view(feat_dim, num_parts).sum(dim=1)
        if need_dw:
            weight_grad.copy_(term1.to(dtype))
        if need_db:
            bias_grad.copy_(term2.to(dtype))
    elif not training:
        # Eval backward needs no reduction terms.
        term1.zero_()
        term2.zero_()

    if need_dx:
        _bn_bwd_dx_kernel[(feat_dim, nb, ns)](
            grad_out_3d,
            input_3d,
            save_mean,
            save_invstd,
            weight if weight is not None else input_grad,
            term1,
            term2,
            input_grad,
            batch_dim,
            spatial_dim,
            nb,
            ns,
            *grad_out_3d.stride(),
            *input_3d.stride(),
            *input_grad.stride(),
            weight is not None,
            bool(training),
            block_m,
            block_n,
            num_warps=4,
        )

    return (input_grad if need_dx else None, weight_grad, bias_grad)


def batch_norm_backward_composed(
    grad_out_3d: Tensor,
    input_3d: Tensor,
    weight,
    save_mean,
    save_invstd,
    output_mask,
    training: bool = True,
):
    """Batch-norm backward from reductions and pointwise ops.

    The fused backward kernel runs into two spine-opt bugs.  A full
    ``tl.sum`` over a ``BLOCK_M x BLOCK_N`` tile returns NaN when the tile
    holds 16 elements or fewer, and the ``batch_norm`` heuristic picks
    ``BLOCK_N = next_power_of_2(spatial_dim)``, i.e. exactly 1 for every 2-D
    input, so all three gradients came back NaN for those shapes.  The
    loop-carried ``BLOCK_M x BLOCK_N`` accumulators are the other bug
    (``'scf.for' op not bufferizable: cannot avoid RaW conflict``), which killed
    every shape whose reduction needs more than one tile step.  Reductions and
    pointwise ops have neither problem.

    ``grad_out_3d`` / ``input_3d`` are the ``(batch, feature, spatial)`` views.
    Returns ``(grad_input, grad_weight, grad_bias)``, with ``None`` in the slots
    masked out by ``output_mask``.
    """
    batch_dim, feat_dim, spatial_dim = input_3d.shape
    acc = (
        torch.float32
        if input_3d.dtype in (torch.float16, torch.bfloat16)
        else input_3d.dtype
    )
    n = batch_dim * spatial_dim

    if n == 0:
        grad_input = torch.empty_like(input_3d) if output_mask[0] else None
        zero = torch.zeros((feat_dim,), dtype=input_3d.dtype, device=input_3d.device)
        return (
            grad_input,
            zero.clone() if output_mask[1] else None,
            zero.clone() if output_mask[2] else None,
        )

    mean = save_mean.to(acc).view(1, feat_dim, 1)
    inv = save_invstd.to(acc).view(1, feat_dim, 1)
    xf = input_3d.to(acc).contiguous()
    gf = grad_out_3d.to(acc).contiguous()
    pre = (xf - mean) * inv

    # ``(feature, batch*spatial)`` keeps the reduction axis contiguous; the same
    # layout trick as the forward composed path.
    gf2 = gf.transpose(0, 1).contiguous().reshape(feat_dim, n)
    pre2 = pre.transpose(0, 1).contiguous().reshape(feat_dim, n)
    term1 = (pre2 * gf2).sum(dim=1)
    term2 = gf2.sum(dim=1)

    grad_weight = term1.to(input_3d.dtype) if output_mask[1] else None
    grad_bias = term2.to(input_3d.dtype) if output_mask[2] else None

    if not output_mask[0]:
        return (None, grad_weight, grad_bias)

    if training:
        correction = (term1.view(feat_dim, 1) * pre2 + term2.view(feat_dim, 1)) / n
        grad2 = (gf2 - correction) * inv.view(feat_dim, 1)
    else:
        # Fixed population statistics: the correction term drops out.
        grad2 = gf2 * inv.view(feat_dim, 1)
    if weight is not None:
        grad2 = grad2 * weight.to(acc).view(feat_dim, 1)

    grad_input = (
        grad2.reshape(feat_dim, batch_dim, spatial_dim)
        .transpose(0, 1)
        .contiguous()
        .reshape(input_3d.shape)
        .to(input_3d.dtype)
    )
    return (grad_input, grad_weight, grad_bias)


def batch_norm_backward(
    grad_out,
    input,
    weight=None,
    running_mean=None,
    running_var=None,
    save_mean=None,
    save_invstd=None,
    train=False,
    eps=1e-05,
    output_mask=None,
):
    logger.debug("GEMS BATCHNORM BACKWARD")
    input_3d = make_3d_for_bn(input)
    output_grad_3d = make_3d_for_bn(grad_out)

    batch_dim, feat_dim, spatial_dim = input_3d.shape

    if output_mask is None:
        output_mask = (True, True, True)

    mode = os.environ.get("FLAGGEMS_SPACEMIT_BN_BACKWARD", "triton")
    if os.environ.get("FLAGGEMS_SPACEMIT_BN_COMPOSED", "1") == "0":
        mode = "fused"
    if mode != "fused":
        impl = batch_norm_backward_composed if mode == "composed" else batch_norm_backward_triton
        input_grad, weight_grad, bias_grad = impl(
            output_grad_3d,
            input_3d,
            weight,
            save_mean,
            save_invstd,
            output_mask,
            training=True,
        )
        return (
            input_grad.reshape(input.shape) if input_grad is not None else None,
            weight_grad,
            bias_grad,
        )

    if output_mask[0]:
        input_grad = torch.empty_like(input_3d)
    else:
        input_grad = None
    if output_mask[1]:
        weight_grad = torch.empty((feat_dim,), dtype=input.dtype, device=input.device)
    else:
        weight_grad = None
    if output_mask[2]:
        bias_grad = torch.empty((feat_dim,), dtype=input.dtype, device=input.device)
    else:
        bias_grad = None

    # Launches 1D grid where each program operates over one feature.
    with torch_device_fn.device(input.device):
        batch_norm_backward_kernel[(feat_dim,)](
            output_grad_3d,
            input_3d,
            save_mean,
            save_invstd,
            weight,
            input_grad,
            weight_grad,
            bias_grad,
            batch_dim,
            spatial_dim,
            *output_grad_3d.stride(),
            *input_3d.stride(),
            *input_grad.stride(),
            *output_mask,
        )

    # Pads output with None because a gradient is necessary for
    # all input arguments.
    return (
        input_grad.view_as(input),
        weight_grad,
        bias_grad,
    )
