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
import math
import os

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


def _acc_cast_fn():
    """Cast for the conv2d accumulate path.

    wave177: ``aten::to`` on this backend lowers to the generic copy kernel and
    runs at 0.20-0.22 GB/s, so casting the f16 patch matrix to f32 costs 128.6 ms
    for 18.9 MB.  The backend's own 1-D cast kernel does the same cast at
    4.1 ms and is bit-identical.  Other backends keep ``.to()``.
    """
    if os.environ.get("FLAGGEMS_SPACEMIT_CONV_FAST_CAST", "1") == "0":
        return lambda t, dtype: t.to(dtype)
    try:
        from flag_gems.runtime.backend._spacemit.ops.lowp_gemm import cast_dtype
    except ImportError:
        return lambda t, dtype: t.to(dtype)

    def _cast(t, dtype):
        if t.dtype == dtype:
            return t
        return cast_dtype(t, dtype)

    return _cast


def conv2d_output_size(
    in_size: int,
    kernel_size: int,
    stride: int,
    padding: int,
    dilation: int,
) -> int:
    """
    Determines the output size of a 2D convolution operation.

    Args:
        in_size: Input size.
        kernel_size: Kernel size.
        stride: Stride.
        padding: Padding.
        dilation: Dilation.

    Returns:
        Output size of 2D convolution.
    """
    return (in_size + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("conv2d_forward"),
    key=[
        "in_n",
        "weight_c",
        "input_height",
        "input_width",
        "out_c",
        "out_height",
        "out_width",
        "weight_height",
        "weight_width",
        "stride_height",
        "stride_width",
        "padding_height",
        "padding_width",
        "groups",
    ],
)
@triton.jit
def conv2d_forward_kernel(
    input_pointer,
    weight_pointer,
    output_pointer,
    bias_pointer,
    in_n,
    input_height,
    input_width,
    out_c,
    out_height,
    out_width,
    input_n_stride,
    input_c_stride,
    input_height_stride,
    input_width_stride,
    weight_n_stride,
    weight_c_stride,
    weight_height_stride,
    weight_width_stride,
    output_n_stride,
    output_c_stride,
    output_height_stride,
    output_width_stride,
    weight_c: tl.constexpr,
    weight_height: tl.constexpr,
    weight_width: tl.constexpr,
    stride_height: tl.constexpr,
    stride_width: tl.constexpr,
    padding_height: tl.constexpr,
    padding_width: tl.constexpr,
    dilation_height: tl.constexpr,
    dilation_width: tl.constexpr,
    groups: tl.constexpr,
    BLOCK_NI_HO_WO: tl.constexpr,
    BLOCK_CI: tl.constexpr,
    BLOCK_CO: tl.constexpr,
):
    pid_ni_ho_wo = tl.program_id(0)
    pid_co = tl.program_id(1)
    pid_group = tl.program_id(2)

    # caculate in_n out_height out_weight value in kernel
    ni_ho_wo_offset = pid_ni_ho_wo * BLOCK_NI_HO_WO + tl.arange(0, BLOCK_NI_HO_WO)
    ni_ho_offset = ni_ho_wo_offset // out_width
    in_n_point_value = ni_ho_offset // out_height
    output_height_point_value = ni_ho_offset % out_height
    output_width_point_value = ni_ho_wo_offset % out_width

    # Load the input and weight pointers. input and weight are of shape
    # [in_n, groups, in_c, input_height, input_width] and [groups, out_c, in_c, weight_height, weight_width]
    out_per_group_c = out_c // groups
    output_c_offset = pid_co * BLOCK_CO + tl.arange(0, BLOCK_CO)
    input_pointer += (
        input_n_stride * in_n_point_value + input_c_stride * pid_group * weight_c
    )[:, None]
    weight_pointer += (
        weight_n_stride * output_c_offset
        + weight_n_stride * pid_group * out_per_group_c
    )[None, :]

    accum = tl.zeros((BLOCK_NI_HO_WO, BLOCK_CO), dtype=tl.float32)
    BLOCK_CI_COUNT = (weight_c + BLOCK_CI - 1) // BLOCK_CI
    for hwc in range(weight_height * weight_width * BLOCK_CI_COUNT):
        c = (hwc % BLOCK_CI_COUNT) * BLOCK_CI
        hw = hwc // BLOCK_CI_COUNT
        h = hw // weight_width
        w = hw % weight_width

        input_c_offset = c + tl.arange(0, BLOCK_CI)
        input_height_offset = (
            h * dilation_height
            - padding_height
            + stride_height * output_height_point_value
        )
        input_width_offset = (
            w * dilation_width - padding_width + stride_width * output_width_point_value
        )

        curr_input_pointer = (
            input_pointer
            + (input_c_stride * input_c_offset)[None, :]
            + (input_height_stride * input_height_offset)[:, None]
            + (input_width_stride * input_width_offset)[:, None]
        )
        curr_weight_pointer = (
            weight_pointer
            + (weight_c_stride * input_c_offset)[:, None]
            + (weight_height_stride * h)
            + (weight_width_stride * w)
        )

        input_mask = (
            (in_n_point_value < in_n)[:, None]
            & (input_c_offset < weight_c)[None, :]
            & (0 <= input_height_offset)[:, None]
            & (input_height_offset < input_height)[:, None]
            & (0 <= input_width_offset)[:, None]
            & (input_width_offset < input_width)[:, None]
        )
        weight_mask = (input_c_offset < weight_c)[:, None] & (
            output_c_offset < out_per_group_c
        )[None, :]

        input_block = tl.load(curr_input_pointer, mask=input_mask)
        weight_block = tl.load(curr_weight_pointer, mask=weight_mask)

        accum += tl.dot(input_block, weight_block, allow_tf32=False)
    bias_pointer += (pid_group[None] * out_per_group_c)[None, :] + output_c_offset[
        None, :
    ]
    mask_bias = (output_c_offset < out_per_group_c)[None, :]
    bias = tl.load(bias_pointer, mask_bias).to(tl.float32)
    accum += bias
    output_pointer += (
        (output_n_stride * in_n_point_value)[:, None]
        + (output_c_stride * (pid_group * out_per_group_c + output_c_offset))[None, :]
        + (output_height_stride * output_height_point_value)[:, None]
        + (output_width_stride * output_width_point_value)[:, None]
    )
    output_mask = (
        (in_n_point_value < in_n)[:, None]
        & (output_c_offset < out_per_group_c)[None, :]
        & (output_height_point_value < out_height)[:, None]
        & (output_width_point_value < out_width)[:, None]
    )

    tl.store(output_pointer, accum, mask=output_mask)


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("conv2d_backward_weight"),
    key=[
        "in_n",
        "input_height",
        "input_width",
        "weight_height",
        "weight_width",
        "input_c",
        "stride_height",
        "stride_width",
        "out_height",
        "out_width",
        "out_c",
        "padding_height",
        "padding_width",
    ],
)
@triton.jit
def conv2d_backward_kernel_weight(
    input_pointer,
    out_grad_pointer,
    weight_pointer,
    input_n_stride,
    input_c_stride,
    input_height_stride,
    input_width_stride,
    weight_n_stride,
    weight_c_stride,
    weight_height_stride,
    weight_width_stride,
    output_n_stride,
    output_c_stride,
    output_height_stride,
    output_width_stride,
    input_height,
    input_width,
    weight_height,
    weight_width,
    input_c,
    in_n,
    stride_height,
    stride_width,
    out_height,
    out_width,
    out_c,
    padding_height,
    padding_width,
    dilation_height,
    dilation_width,
    BLOCK_NO: tl.constexpr,
    BLOCK_CI_HK_WK: tl.constexpr,
    BLOCK_CO: tl.constexpr,
):
    # load out_grad n (groups out_c)  ho wo
    # load weight (groups out_c) ci h w
    # load input n (groups ci)  hi wi

    # init pid and offset 0 for ci*hk*wk, 1 for groups, 2 for co.
    pid_ci_hk_wk = tl.program_id(0)
    pid_groups = tl.program_id(1)
    pid_co = tl.program_id(2)

    # caculate ci weight_height weight_weight value in kernel
    ci_hk_wk_offset = pid_ci_hk_wk * BLOCK_CI_HK_WK + tl.arange(0, BLOCK_CI_HK_WK)
    ci_hk_offset = ci_hk_wk_offset // weight_width
    ci_point_value = ci_hk_offset // weight_height
    weight_height_point_value = ci_hk_offset % weight_height
    weight_width_point_value = ci_hk_wk_offset % weight_width

    # caculate init pointer info of tensors
    output_c_offset = pid_co * BLOCK_CO + tl.arange(0, BLOCK_CO)
    out_grad_pointer += (output_c_offset * output_c_stride)[None, :] + (
        pid_groups[None] * output_c_stride * out_c
    )[:, None]

    weight_pointer += (
        pid_groups * weight_n_stride * out_c + output_c_offset * weight_n_stride
    )[None, :] + (
        ci_point_value * weight_c_stride
        + weight_height_point_value * weight_height_stride
        + weight_width_point_value * weight_width_stride
    )[
        :, None
    ]

    input_pointer += (ci_point_value * input_c_stride[None])[:, None] + (
        pid_groups[None] * input_c_stride * input_c
    )[None, :]

    # calculate the values of the input based on the width and height of the output by looping
    accum = tl.zeros((BLOCK_CI_HK_WK, BLOCK_CO), dtype=tl.float32)
    for h in range(0, out_height):
        for w in range(0, out_width):
            for n in range(0, in_n, BLOCK_NO):
                output_n_offset = n + tl.arange(0, BLOCK_NO)

                # caculate input pointer to [cin*kh*kw, *] out_grad pointer to [*, out_c], N*hout*wout as reduce dim
                curr_out_grad_pointer = (
                    out_grad_pointer
                    + (
                        output_n_offset * output_n_stride
                        + h * output_height_stride
                        + w * output_width_stride
                    )[:, None]
                )
                out_grad_mask = (output_n_offset < in_n)[:, None] & (
                    output_c_offset < out_c
                )[None, :]

                curr_out_grad = tl.load(curr_out_grad_pointer, mask=out_grad_mask)

                input_height_offset = (
                    weight_height_point_value * dilation_height
                    - padding_height
                    + stride_height * h
                )

                input_width_offset = (
                    weight_width_point_value * dilation_width
                    - padding_width
                    + stride_width * w
                )

                curr_input_pointer = (
                    input_pointer
                    + (input_n_stride * output_n_offset)[None, :]
                    + (input_height_stride * input_height_offset)[:, None]
                    + (input_width_stride * input_width_offset)[:, None]
                )
                input_mask = (
                    (output_n_offset < in_n)[None, :]
                    & (ci_point_value < input_c)[:, None]
                    & (0 <= input_height_offset)[:, None]
                    & (input_height_offset < input_height)[:, None]
                    & (0 <= input_width_offset)[:, None]
                    & (input_width_offset < input_width)[:, None]
                )

                curr_input = tl.load(curr_input_pointer, mask=input_mask)
                accum += tl.dot(curr_input, curr_out_grad, allow_tf32=False)

    weight_mask = (
        (ci_point_value < input_c)[:, None]
        & (output_c_offset < out_c)[None, :]
        & (weight_height_point_value < weight_height)[:, None]
        & (weight_width_point_value < weight_width)[:, None]
    )
    tl.store(weight_pointer, accum, weight_mask)


def _conv2d_weight_grad_unfold(
    input, out_grad, out_c, weight_c, kh, kw, stride, padding, dilation, groups, dtype
):
    """Weight gradient as im2col + mm (one matmul per group, batched over N).

    wgrad[oc, ci, kh, kw] = sum_{oh, ow} out_grad[oc, oh, ow] * patches[ci*kh*kw, oh*ow]
    with patches = unfold(input).  Same algebra as conv2d_backward_kernel_weight,
    but without the tl.dot loop that spine-opt cannot bufferize.

    wave122: one unfold for the whole batch and one bmm per group instead of
    one mm per (sample, group); bmm falls back to the per-sample loop if the
    backend rejects the shape.
    """
    n = input.shape[0]
    length = out_grad.shape[2] * out_grad.shape[3]
    # wave123: f16/bf16 wgrad accumulates in f32.  With a f16 accumulator the
    # per-sample bmm outputs (~10 in magnitude) are added at f16 ulp and the
    # result misses the f64 truth by up to 3.7e-4 relative (73/1024 elements
    # outside the test tolerance at N32 C8 8x8 OC32 k2); f32 accumulation
    # brings that to 0 and the matmul inputs stay f16.
    acc_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    to_acc = _acc_cast_fn()
    # wave184: one output channel per group (depthwise when weight_c == 1).
    # The per-group loop below costs one unfold and one tiny bmm per group (64
    # of each at (8,64,32,32) k3p1), 202 ms for a 4.7M-element reduction.  With
    # out_c == 1 every group is a single wc*kh*kw slab, so one unfold over the
    # whole channel axis feeds a (sample*channel, tap) 1-D reduce instead.
    # FLAGGEMS_SPACEMIT_DW_BWD=0 restores the per-group loop.
    if (
        out_c == 1
        and groups > 1
        and n * input.shape[1] * kh * kw * length <= (64 << 20)
        and os.environ.get("FLAGGEMS_SPACEMIT_DW_BWD", "1") != "0"
    ):
        try:
            from flag_gems.runtime.backend._spacemit.ops.conv2d import (
                dw_weight_grad,
            )
        except ImportError:
            dw_weight_grad = None
        if dw_weight_grad is not None:
            xd = input
            if acc_dtype != input.dtype and os.environ.get(
                "FLAGGEMS_SPACEMIT_CONV_EARLY_CAST", "1"
            ) != "0":
                xd = to_acc(input.contiguous(), acc_dtype)
            dw = dw_weight_grad(
                xd, out_grad, kh, kw, stride, padding, dilation, groups
            )
            return dw.to(dtype).reshape(groups * out_c, weight_c, kh, kw)
    wrow = weight_c * kh * kw
    # wave192: grouped dW straight from padded planes (no patch matrix): 3x3
    # stride-1 pad-1 first.  wave193 adds 5x5 pad-2, folds four output channels
    # into one program (so the nine x taps are read once per group instead of
    # once per output channel) and drops the plane copy's per-lane division.
    # wave205: the plane layout already carries the pad (ROFF/TB), so the same
    # kernels take any pad from 0 to the centre - only the column offsets were
    # hard-coded to the centred pad and now travel as PW.
    # Same-process A/B against unfold + bmm: 22.6 -> 10.9 ms at
    # (8,64,32,32) g16 oc64, 51.1 -> 17.4 at (4,64,64,64), 53.5 -> 13.9 at
    # (8,128,28,28); 5x5 pad-2 51.3 -> 27.7 there.  The memory bound is the two
    # padded planes this path allocates ((n*c + n*oc) * padded pixels), not the
    # patch matrix the unfold path would build, so k5 at 64x64 and 28x28 fits.
    # The kernels are dw_flat_taps in the spacemit backend;
    # FLAGGEMS_SPACEMIT_CONV_WGRAD_FLAT=0 restores the unfold + bmm path.
    # wave208: 3x5 and 5x3 take the same kernels on a padded geometry (a 3x5
    # is a 5x5 with one zero row each side and the pad one larger), which
    # measures 2.0-2.2x the unfold path on the 34x34 cells and 1.05x on the
    # 18x20 ones where the plane copies dominate.
    # wave194: f16/bf16 take the same route.  The planes follow the input
    # dtype (half the copy and half the tap re-read), the multiply and the
    # accumulators stay f32, and the result is cast back once at the end.
    if (
        out_c > 1
        and groups > 1
        and os.environ.get("FLAGGEMS_SPACEMIT_CONV_WGRAD_FLAT", "1") != "0"
    ):
        try:
            from flag_gems.runtime.backend._spacemit.ops.conv2d import (
                dw_flat_applies,
                dw_flat_taps,
            )
        except ImportError:
            dw_flat_applies = None
            dw_flat_taps = None
        if (
            dw_flat_applies is not None
            and dw_flat_applies(
                kh, kw, stride, padding, dilation, dtype,
                n * (input.shape[1] + out_c * groups)
                * (input.shape[2] + 2 * padding[0])
                * (input.shape[3] + 2 * padding[1])
                * (2 if dtype in (torch.float16, torch.bfloat16) else 4),
            )
        ):
            xd = input if input.is_contiguous() else input.contiguous()
            return dw_flat_taps(
                xd, out_grad, n, weight_c, input.shape[2], input.shape[3],
                kh, kw, padding[0], padding[1], groups,
            ).reshape(groups * out_c, weight_c, kh, kw)
    if (
        out_c > 1
        and groups > 1
        and n * input.shape[1] * wrow * length * 4 <= (256 << 20)
        and os.environ.get("FLAGGEMS_SPACEMIT_CONV_WGRAD_SHUNFOLD", "1") != "0"
    ):
        # wave186: the loop below unfolds the group slice and casts it twice per
        # group - 16 unfolds + 32 casts at (8,64,32,32) g16 oc64, 73 ms of a
        # 4.7M-element reduction.  Channel order is group-major, so one unfold
        # over the whole channel axis feeds every group: group g owns rows
        # g*wrow .. (g+1)*wrow of that one patch matrix.  bmm over the sample
        # axis then gives (n, out_c, wrow) per group, summed over n.  Bitwise
        # identical to the loop (err 0.0 measured).
        # FLAGGEMS_SPACEMIT_CONV_WGRAD_SHUNFOLD=0 restores the loop.  The whole
        # patch matrix is bounded at 256 MB here; past that the per-group slices
        # of the loop are the smaller working set.
        try:
            xd = input
            if acc_dtype != input.dtype:
                xd = to_acc(
                    input if input.is_contiguous() else input.contiguous(),
                    acc_dtype,
                )
            cols_all = torch.nn.functional.unfold(
                xd,
                kernel_size=(kh, kw),
                dilation=dilation,
                padding=padding,
                stride=stride,
            )
            dy_all = to_acc(
                out_grad.reshape(n, groups, out_c, length), acc_dtype
            )
            # wave187: one bmm over the whole (sample, group) batch instead
            # of `groups` bmm calls plus `groups` tiny sums and slice stores.
            # The patch matrix is (n, groups*wrow, L) contiguous, so flattening
            # its first two dims gives batch index n*groups+g without a copy,
            # and dy_all reshapes to the same batch order.  The reduce over n
            # then runs once on a (n, groups, out_c, wrow) view.  Measured
            # 42.4 -> 12.5 ms at (8,64,32,32) g16 oc64 f32, bitwise identical
            # (the products and the n summation order are unchanged).
            # FLAGGEMS_SPACEMIT_CONV_WGRAD_BATCH=0 restores the group loop.
            if os.environ.get("FLAGGEMS_SPACEMIT_CONV_WGRAD_BATCH", "1") != "0":
                d3 = dy_all.reshape(n * groups, out_c, length)
                c3 = cols_all.reshape(n * groups, wrow, length)
                pg = torch.bmm(d3, c3.transpose(1, 2))
                out = (
                    pg.view(n, groups, out_c, wrow)
                    .sum(dim=0)
                    .reshape(groups * out_c, wrow)
                )
            else:
                out = torch.empty(
                    groups * out_c, wrow, dtype=acc_dtype, device=input.device
                )
                for g in range(groups):
                    cg = cols_all[:, g * wrow:(g + 1) * wrow]
                    pg = torch.bmm(dy_all[:, g], cg.transpose(1, 2))
                    out[g * out_c:(g + 1) * out_c] = pg.sum(dim=0)
        except Exception:
            pass
        else:
            return to_acc(
                out.reshape(groups * out_c, weight_c, kh, kw), dtype
            )
    out = torch.zeros(
        groups * out_c, weight_c * kh * kw, dtype=acc_dtype, device=input.device
    )
    for g in range(groups):
        acc = out[g * out_c:(g + 1) * out_c]
        xg = input[:, g * weight_c:(g + 1) * weight_c]
        # wave178: build the patch matrix straight in the accumulator dtype.
        # im2col of f16/bf16 runs at 0.4 GB/s here (the innermost run of a
        # 16-bit 2-D tile never vectorises past 2 elements), and the patch
        # matrix is kh*kw times the input, so casting the small input first is
        # bit-identical (the conversion is elementwise, im2col is a copy) and
        # skips the slow 16-bit copy entirely.
        if acc_dtype != input.dtype and os.environ.get(
            "FLAGGEMS_SPACEMIT_CONV_EARLY_CAST", "1"
        ) != "0":
            xg = to_acc(xg.contiguous(), acc_dtype)
        else:
            xg = xg.contiguous()
        cols = torch.nn.functional.unfold(
            xg,
            kernel_size=(kh, kw),
            dilation=dilation,
            padding=padding,
            stride=stride,
        )
        go = out_grad[:, g * out_c:(g + 1) * out_c].reshape(n, out_c, length)
        # wave177: the f16 -> f32 casts are 31x cheaper through the backend's
        # cast kernel than through aten::to (128.6 vs 4.1 ms on 18.9 MB).
        go_a = to_acc(go, acc_dtype)
        cols_a = to_acc(cols, acc_dtype)
        try:
            batched = torch.bmm(go_a, cols_a.transpose(1, 2)).sum(dim=0)
        except Exception:
            for i in range(n):
                acc += torch.mm(go_a[i], cols_a[i].t())
        else:
            acc += batched
    # wave178: the tail cast is elementwise on an already contiguous buffer, so
    # the backend cast kernel does it at 41x aten::to (0.53 vs 21.9 ms on 4 MB).
    return to_acc(out.reshape(groups * out_c, weight_c, kh, kw), dtype)


def _conv2d_input_grad_fold(
    out_grad,
    weight,
    in_n,
    in_c,
    in_h,
    in_w,
    oh,
    ow,
    kh,
    kw,
    stride,
    padding,
    dilation,
    groups,
    out_dtype,
):
    """Input gradient as mm + col2im (one matmul per sample and group).

    dX_cols[n, g] = W_g^T @ dY[n, g], then dX = col2im(dX_cols).

    Same algebra as the transposed convolution the legacy path calls, but the
    matmul does the channel reduction directly: no flipped/transposed weight,
    no stride-dilated gradient buffer, and no Python loop over OH*OW when
    stride > 1.  FLAGGEMS_SPACEMIT_CONV_DX_FOLD=0 restores the legacy path.
    """
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    og = out_grad.shape[1] // groups
    length = oh * ow
    kk = in_c * kh * kw
    acc_dtype = (
        torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype
    )
    to_acc = _acc_cast_fn()
    w2 = to_acc(weight.reshape(groups, og, kk), acc_dtype)
    # wave188: for a same-size grouped conv (stride 1, OH == IH, OW == IW) the
    # patch matrix + col2im pair is two 18.9 MB passes over a buffer nothing
    # else reads.  The direct gather kernel writes dX (2 MB) once and is
    # 1.1-1.65x faster at every geometry measured (14.9 vs 24.5 ms at
    # (8,64,32,32) g16 oc64); see dx_direct in the spacemit backend.
    # wave205: pad below the centre (OH < IH or OW < IW) now takes the same
    # route - the backend embeds dY in the input plane, so the flat tap kernel
    # covers pad 0 too; the gate asks dx_direct_applies with the real OH/OW.
    # FLAGGEMS_SPACEMIT_CONV_DX_DIRECT=0 restores the fold path.
    if (
        os.environ.get("FLAGGEMS_SPACEMIT_CONV_DX_DIRECT", "1") != "0"
        and sh == 1
        and sw == 1
        and oh <= in_h
        and ow <= in_w
        and 0 <= ph <= (kh - 1) // 2
        and 0 <= pw <= (kw - 1) // 2
        and groups > 1
        and out_dtype in (torch.float32, torch.float16, torch.bfloat16)
    ):
        try:
            from flag_gems.runtime.backend._spacemit.ops.conv2d import (
                dx_direct,
                dx_direct_applies,
            )
        except ImportError:
            dx_direct = None
            dx_direct_applies = None
        # wave196: the route's envelope lives in dx_direct_applies (the flat
        # tap kernel now covers non-pow2 planes, IC up to 8 and OG up to 8,
        # which is what the 28x28 and 56x56 cells need), so the gate asks the
        # backend instead of repeating a narrower condition here.  in_c is
        # already the per-group channel count in this function.
        if dx_direct is not None and dx_direct_applies(
            in_c, og, in_h, in_w, kh, kw, ph, pw, out_dtype,
            oh, ow, dh, dw
        ):
            return dx_direct(
                out_grad,
                weight,
                in_n,
                in_c,
                in_h,
                in_w,
                kh,
                kw,
                ph,
                pw,
                dh,
                dw,
                groups,
                out_dtype,
            )
    cols = torch.empty(
        in_n, groups * kk, length, dtype=acc_dtype, device=out_grad.device
    )
    # wave177: one batched matmul over the sample axis instead of in_n launches.
    # Every sample multiplies the same weight, so the batch stride of the A
    # operand is 0 and no weight copy is needed; the A transpose view itself is
    # made dense (0.35 ms) because the descriptor wants its fast axis contiguous.
    # 58.3 -> 32.8 ms at (16,64,32,32) f32, bitwise identical to the mm loop.
    if (
        groups == 1
        and in_n > 1
        and os.environ.get("FLAGGEMS_SPACEMIT_CONV_DX_BMM", "1") != "0"
    ):
        dy_all = to_acc(out_grad.reshape(in_n, og, length), acc_dtype)
        w2t = w2[0].transpose(0, 1)
        if w2t.stride(1) != 1:
            w2t = to_acc(w2t, acc_dtype)
        torch.bmm(w2t.expand(in_n, kk, og), dy_all, out=cols)
    elif (
        og == 1
        and groups > 1
        and os.environ.get("FLAGGEMS_SPACEMIT_DW_BWD", "1") != "0"
    ):
        # wave184: one output channel per group (depthwise when weight_c == 1).
        # The matmul below then reduces to a rank-1 outer product [kk,1] @
        # [1,L] and the loop runs in_n*groups of them - 512 launches at
        # (8,64,32,32) k3p1, 0.39 ms of dispatch each (450 ms for the call).
        # W_g^T is a column that only scales dy, so the patch matrix is a
        # scaled copy and the fold is unchanged.
        # FLAGGEMS_SPACEMIT_DW_BWD=0 restores the mm loop.
        try:
            from flag_gems.runtime.backend._spacemit.ops.conv2d import dw_dx_cols
        except ImportError:
            dw_dx_cols = None
        if dw_dx_cols is not None:
            cols = dw_dx_cols(out_grad, w2, in_n, groups, kk, length, acc_dtype)
        else:
            for n in range(in_n):
                for g in range(groups):
                    dy = to_acc(
                        out_grad[n, g * og:(g + 1) * og].reshape(og, length),
                        acc_dtype,
                    )
                    cols[n, g * kk:(g + 1) * kk] = torch.mm(w2[g].transpose(0, 1), dy)
    elif (
        og > 1
        and groups > 1
        and os.environ.get("FLAGGEMS_SPACEMIT_CONV_DX_BMM_G", "1") != "0"
    ):
        # wave186: more than one output channel per group ran in_n*groups mm
        # calls of [kk,og] @ [og,L] - 128 launches, 144.2 ms at
        # (8,64,32,32) g16 oc64.  The same products are one bmm over the
        # (sample, group) batch: the A operand is the per-group weight
        # transpose stacked over the sample axis (18K elements, a 0.05 ms
        # rebuild per call), the output lands in the same cols buffer, so the
        # fold below is untouched.  Each output element is still one dot over
        # og terms in the same order, so the result is bitwise identical to the
        # mm loop (measured err 0.0 at two geometries).
        # FLAGGEMS_SPACEMIT_CONV_DX_BMM_G=0 restores the mm loop.
        try:
            dy_all = to_acc(
                out_grad.reshape(in_n * groups, og, length), acc_dtype
            )
            wt = (
                w2.transpose(1, 2)
                .expand(in_n, groups, kk, og)
                .contiguous()
                .view(in_n * groups, kk, og)
            )
            torch.bmm(
                wt, dy_all, out=cols.view(in_n * groups, kk, length)
            )
        except Exception:
            for n in range(in_n):
                for g in range(groups):
                    dy = to_acc(
                        out_grad[n, g * og:(g + 1) * og].reshape(og, length),
                        acc_dtype,
                    )
                    cols[n, g * kk:(g + 1) * kk] = torch.mm(
                        w2[g].transpose(0, 1), dy
                    )
    else:
        for n in range(in_n):
            for g in range(groups):
                dy = to_acc(
                    out_grad[n, g * og:(g + 1) * og].reshape(og, length),
                    acc_dtype,
                )
                cols[n, g * kk:(g + 1) * kk] = torch.mm(w2[g].transpose(0, 1), dy)
    dx = torch.nn.functional.fold(
        cols,
        (in_h, in_w),
        (kh, kw),
        dilation=(dh, dw),
        padding=(ph, pw),
        stride=(sh, sw),
    )
    return to_acc(dx, out_dtype)


def _conv2d_train_direct(
    input, weight, bias, out_h, out_w,
    stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, groups,
):
    """wave179: the direct-conv kernels on the training forward.

    The inference gate (conv_fast_route_applies) already decides which shape
    classes the direct kernels win on.  The forward arithmetic does not depend
    on grad mode, so a training step can call the same kernels and hang this
    autograd.Function's own backward off their output; the backward only needs
    the original input/weight/geometry, all of which stay saved.

    f16/bf16 ride the f32 carrier exactly as on the inference route and round
    once at the end: measured up to 6.4e-4 relative against the im2col forward
    at (16,64,32,32) (contract 5e-3).  f32 differs by up to 2.0e-7 relative
    (a different accumulation tree, not bitwise).

    Returns None when the call is outside the direct route; anything else
    keeps the im2col forward.  FLAGGEMS_SPACEMIT_CONV_TRAIN_DIRECT=0 restores
    the im2col forward for A/B.
    """
    if os.environ.get("FLAGGEMS_SPACEMIT_CONV_TRAIN_DIRECT", "1") == "0":
        return None
    try:
        from flag_gems.runtime.backend._spacemit.ops.conv2d_fast import (
            conv2d_direct,
            conv_fast_route_applies,
        )
    except ImportError:
        return None
    if input.ndim != 4 or weight.ndim != 4 or input.dtype != weight.dtype:
        return None
    if bias is not None and (bias.dtype != input.dtype or bias.ndim != 1
                             or bias.shape[0] != weight.shape[0]):
        return None
    # the direct kernels index flat NCHW; the im2col kernel takes any stride
    if not input.is_contiguous() or not weight.is_contiguous():
        return None
    # The fallback here is our own im2col kernel, not the vendor path the
    # inference gate was tuned against, and it is much cheaper at small
    # outputs and at stride > 1.  Measured training forwards, direct/im2col:
    # (8,16,10,10) 0.49x, (8,16,14,14) 0.90x, (4,32,7,7) 0.62x,
    # (8,32,32,32) k3 s2 0.82x, (4,32,32,32) k3 s2 0.37x.  Stride 1 at 256+
    # output pixels wins everywhere measured (1.0-9.4x).  Also: 1x1 stride 2
    # fails in spine-opt on this build (pre-existing, inference too), and f16
    # 1x1 measures 0.76x ((8,64,32,32) 18.4 -> 24.1 ms) while f32 1x1 is a
    # GEMM and wins 9.4x.
    n, c = input.shape[0], input.shape[1]
    oc = weight.shape[0]
    kh, kw = weight.shape[2], weight.shape[3]
    dwise = groups == c == oc
    # The im2col forward pads a channel count below 16 up to 16 per group, and
    # depthwise pads 1 -> 16, so the fallback cost scales with max(c, 16).
    cpad = c if dwise else max(c, 16)
    macs = n * oc * out_h * out_w * cpad * kh * kw
    px = out_h * out_w

    if (stride_h, stride_w) != (1, 1):
        # wave180: stride > 1 on the training forward.  This is not the
        # inference table: there the fallback is the vendor kernel, here it is
        # our im2col kernel, which is much better at small outputs.  Measured
        # f32 training forwards, direct/im2col: depthwise (8,64,56,56) s2
        # 18.4x; 1x1 (8,64,32,32) s2 2.7x; k5 1024 px 7.1x, 256 px 3.3x;
        # 3x3 c96-c512 1.5-11.1x at 49-1024 px; 3x3 c<=64 only from 1024 px
        # (1.2-1.8x) and a wash at 784 px (1.04x) or below (0.71-0.84x);
        # grouped stride 2 is a 0.21-0.46x loss (the per-group dispatch
        # dominates) and stays on im2col, as does every dilation class.
        # f16 measures like f32 at c>=96 (c128 1.64x) and at k5 (5.25x), but
        # (8,64,64,64) c64 is 0.92x where f32 is 1.23x, so the f16 3x3 class
        # below c96 is capped at c<=32; f16 1x1 stays off (0.32x).
        if stride_h != stride_w or dil_h != 1 or dil_w != 1:
            return None
        if groups != 1 and not dwise:
            return None
        if dwise:
            route = macs >= (1 << 12)
        elif kh == 1 and kw == 1:
            route = (input.dtype == torch.float32 and macs >= (1 << 20))
        elif kh >= 5 or kw >= 5:
            route = px >= 256 and macs >= (1 << 25)
        elif oc >= 96 and c >= 32:
            route = macs >= (1 << 23)
        elif px >= 1024:
            route = macs >= (1 << 24) and (
                input.dtype == torch.float32 or c <= 32)
        else:
            route = False
        if not route:
            return None
    else:
        if px < 256:
            return None
        if kh == 1 and kw == 1 and input.dtype != torch.float32:
            return None
        # f16/bf16 keep a lower floor: their im2col cells are 1.6-5.7x worse
        # than the direct route even at 0.6M MACs ((8,1,32,32) f16 83.8 ->
        # 14.7 ms).
        if dwise:
            floor = 1 << 12
        elif input.dtype != torch.float32:
            floor = 1 << 21
        else:
            floor = 1 << 23
        if macs < floor:
            return None
    applies = conv_fast_route_applies(
        input.shape[0], input.shape[1], input.shape[2], input.shape[3],
        weight.shape[0], weight.shape[2], weight.shape[3],
        stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, groups,
        input.dtype, weight.dtype, out_h, out_w)
    if not applies:
        return None
    return conv2d_direct(
        input, weight, bias, pad_h, pad_w, out_h, out_w,
        SH=stride_h, SW=stride_w, groups=groups, dil_h=dil_h, dil_w=dil_w)


class Conv2d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, weight, bias, stride, padding, dilation, groups):
        logger.debug("GEMS CONV2D")
        assert weight.ndim == 4, "Weights must be 4D, received shape {weight.shape}"
        assert (
            bias is None or bias.ndim == 1
        ), "Bias must be 1D, received shape {bias.shape}"

        assert (
            input.shape[1] == groups * weight.shape[1]
        ), "Incompatible input ({input.shape}) and weights ({weight.shape}) shape with {groups} groups"
        assert (
            bias is None or weight.shape[0] == bias.shape[0]
        ), "Incompatible weights ({weight.shape}) and bias ({bias.shape}) shape"

        if isinstance(stride, (list, tuple)):
            stride_height, stride_width = stride
        else:
            stride_height = stride_width = stride

        if isinstance(padding, (list, tuple)):
            padding_height, padding_width = padding
        else:
            padding_height = padding_width = padding

        if isinstance(dilation, (list, tuple)):
            dilation_height, dilation_width = dilation
        else:
            dilation_height = dilation_width = dilation

        # wave54/wave56: inference-only direct convolution.  It must run BEFORE
        # the K>=16 channel padding below: for a depthwise conv weight_c == 1,
        # so the padding copies the input to 16x its channels (64 -> 1024 at
        # (1,64,56,56)) and hides the depthwise path - that copy is most of why
        # the vendor depthwise call costs 291 ms.  Opt out with
        # FLAGGEMS_SPACEMIT_CONV_FAST=0; training keeps the autograd path.
        if (
            not torch.is_grad_enabled()
            and not input.requires_grad
            and not weight.requires_grad
            and not (bias is not None and bias.requires_grad)
        ):
            try:
                from flag_gems.runtime.backend._spacemit.ops.conv2d_fast import (
                    conv2d_direct,
                    conv_fast_route_applies,
                )

                fast_oh = conv2d_output_size(
                    input.shape[2],
                    weight.shape[2],
                    stride_height,
                    padding_height,
                    dilation_height,
                )
                fast_ow = conv2d_output_size(
                    input.shape[3],
                    weight.shape[3],
                    stride_width,
                    padding_width,
                    dilation_width,
                )
                # wave96: the whole fast-route gate is one memoized predicate.
                # It used to be nine inline predicate calls here (68-78 us on a
                # 1-2 ms conv); the answer depends only on the call signature,
                # and a whole-net sweep revisits the same signatures.  The
                # function reads the FLAGGEMS_SPACEMIT_CONV_* knobs live (any
                # of them set bypasses the cache), so A/B experiments are
                # unaffected.
                applies = conv_fast_route_applies(
                    input.shape[0], input.shape[1],
                    input.shape[2], input.shape[3],
                    weight.shape[0], weight.shape[2], weight.shape[3],
                    stride_height, stride_width,
                    padding_height, padding_width,
                    dilation_height, dilation_width, groups,
                    input.dtype, weight.dtype, fast_oh, fast_ow)
                if applies:
                    return conv2d_direct(
                        input,
                        weight,
                        bias,
                        padding_height,
                        padding_width,
                        fast_oh,
                        fast_ow,
                        SH=stride_height,
                        SW=stride_width,
                        groups=groups,
                        dil_h=dilation_height,
                        dil_w=dilation_width,
                    )
            except ImportError:
                pass

        in_n, _, input_height, input_width = input.shape
        out_c, weight_c, weight_height, weight_width = weight.shape
        orig_weight_c = weight_c  # Save original before potential padding

        # Save original tensors for backward BEFORE padding
        orig_input = input
        orig_weight = weight

        out_height = conv2d_output_size(
            input_height, weight_height, stride_height, padding_height, dilation_height
        )
        out_width = conv2d_output_size(
            input_width, weight_width, stride_width, padding_width, dilation_width
        )

        output_dtype = input.dtype

        # wave54: inference-only direct convolution (stride 1, dilation 1,
        # groups 1, f32).  On the K3 this is 4.3-8.9x faster than the im2col
        # kernel below and bit-identical (same f32 accumulate order).  Opt out
        # with FLAGGEMS_SPACEMIT_CONV_FAST=0; training keeps the autograd path.
        # wave56: the attempt moved to the top of forward() (before the K>=16
        # channel padding); a second copy here would be dead weight and the
        # wave55 stride bug showed what two divergent copies cost.

        # wave179: the direct-conv kernels on the training forward (see
        # _conv2d_train_direct).  Routed on the ORIGINAL tensors, and wave180
        # moved this call above the K>=16 channel padding: that padding never
        # feeds the direct route, and for depthwise (weight_c == 1) it copies
        # the input to 16x its channels -- (8,64,56,56) -> (8,1024,56,56),
        # 102 MB, ~650 ms per training forward in the flag_gems pad kernel
        # against 66 ms of actual depthwise kernel.
        output = _conv2d_train_direct(
            orig_input, orig_weight, bias, out_height, out_width,
            stride_height, stride_width, padding_height, padding_width,
            dilation_height, dilation_width, groups,
        )

        # Triton tl.dot requires K >= 16. The K dimension in conv2d im2col matmul
        # is BLOCK_CI which tiles over weight_c. When weight_c < 16, AABS
        # (Auto-Adjusted Block Size) shrinks BLOCK_CI to next_power_of_2(weight_c)
        # which violates the K >= 16 constraint. Pad input/weight channels to 16.
        # (wave180: only the im2col fallback needs this, so it lives inside the
        # None branch -- the direct route reads the original tensors.)
        if output is None:
            _MIN_DOT_K = 16
            if weight_c < _MIN_DOT_K:
                pad_c = _MIN_DOT_K - weight_c
                if groups == 1:
                    # Simple case: pad channel dim at the end
                    input = torch.nn.functional.pad(input, (0, 0, 0, 0, 0, pad_c))
                else:
                    # For grouped conv, must pad each group's channels independently.
                    # Reshape to (N, groups, weight_c, H, W), pad weight_c dim, reshape back.
                    N, C, H, W = input.shape
                    input = input.reshape(N, groups, weight_c, H, W)
                    input = torch.nn.functional.pad(input, (0, 0, 0, 0, 0, pad_c))
                    input = input.reshape(N, groups * (weight_c + pad_c), H, W)
                # Pad weight: (out_c, weight_c, kH, kW) -> (out_c, weight_c+pad_c, kH, kW)
                weight = torch.nn.functional.pad(weight, (0, 0, 0, 0, 0, pad_c))
                weight_c = weight_c + pad_c

            output = torch.empty(
                (in_n, out_c, out_height, out_width),
                device=input.device,
                dtype=output_dtype,
            )

            # BLOCK_NI_HO_WO along the in_n, out_height, and out_width dimensions,
            # BLOCK_CO along the out_c,
            # one group per cat
            grid = lambda META: (
                triton.cdiv(in_n * out_height * out_width, META["BLOCK_NI_HO_WO"]),
                triton.cdiv(int(out_c // groups), META["BLOCK_CO"]),
                groups,
            )

            if bias is None:
                bias_pointer = torch.zeros(out_c, device=input.device, dtype=output_dtype)
            else:
                bias_pointer = bias
            conv2d_forward_kernel[grid](
                input,
                weight,
                output,
                bias_pointer,
                in_n,
                input_height,
                input_width,
                out_c,
                out_height,
                out_width,
                *input.stride(),
                *weight.stride(),
                *output.stride(),
                weight_c,
                weight_height,
                weight_width,
                stride_height,
                stride_width,
                padding_height,
                padding_width,
                dilation_height,
                dilation_width,
                groups=groups,
            )

        # Save ORIGINAL (unpadded) tensors for backward
        ctx.save_for_backward(orig_weight, orig_input, bias)

        ctx.stride = (stride_height, stride_width)
        ctx.padding = (padding_height, padding_width)
        ctx.dilation = (dilation_height, dilation_width)

        ctx.weight_info = (
            int(out_c / groups),
            orig_weight_c,
            weight_height,
            weight_width,
        )
        ctx.input_info = (in_n, input_height, input_width)
        ctx.out_info = (out_height, out_width)

        ctx.device = input.device
        ctx.groups = groups

        return output

    @staticmethod
    def backward(ctx, out_grad):
        logger.debug("GEMS CONV2D VJP")
        # wave177: a scalar loss (the canonical `loss.backward()`) hands us an
        # all-zero-stride grad and the f32 dX matmul then dies in spine-opt
        # (spestruct.pack on a stride-0 descriptor operand).  Normalise once
        # here; the spacemit helper fills a pure broadcast at 15 GB/s where
        # `.contiguous()` would run the scalarised generic copy at 0.2 GB/s.
        if not out_grad.is_contiguous():
            try:
                from flag_gems.runtime.backend._spacemit.ops.conv2d import (
                    materialize_out_grad,
                )
            except ImportError:
                pass
            else:
                out_grad = materialize_out_grad(out_grad)
        weight, input, bias = ctx.saved_tensors
        # (out_c equals origin cout divide groups)
        out_c, weight_c, weight_height, weight_width = ctx.weight_info
        in_n, input_height, input_width = ctx.input_info
        out_height, out_width = ctx.out_info

        device = ctx.device
        groups = ctx.groups

        stride_height, stride_width = ctx.stride
        dilation_height, dilation_width = ctx.dilation
        padding_height, padding_width = ctx.padding

        # wave122: input gradient as mm + col2im.  The legacy path flips and
        # transposes the weight and runs a full conv2d over a stride-dilated
        # gradient buffer (with a Python loop over OH*OW when stride > 1);
        # it is 17-56x slower than one matmul per sample plus a fold.
        # FLAGGEMS_SPACEMIT_CONV_DX_FOLD=0 restores it.
        fold_elems = (
            in_n
            * groups
            * weight_c
            * weight_height
            * weight_width
            * out_height
            * out_width
        )
        use_fold = os.environ.get("FLAGGEMS_SPACEMIT_CONV_DX_FOLD", "1") != "0"
        if use_fold and fold_elems > (64 << 20):
            # keep the im2col buffer under ~256 MB; fall back to the kernel
            use_fold = False

        if use_fold:
            input_back = _conv2d_input_grad_fold(
                out_grad,
                weight,
                in_n,
                weight_c,
                input_height,
                input_width,
                out_height,
                out_width,
                weight_height,
                weight_width,
                (stride_height, stride_width),
                (padding_height, padding_width),
                (dilation_height, dilation_width),
                groups,
                input.dtype,
            )
        else:
            revert_padding_height = (
                dilation_height * (weight_height - 1) - padding_height
            )
            revert_padding_width = dilation_width * (weight_width - 1) - padding_width
            revert_weight = weight.clone()
            revert_weight = torch.flip(revert_weight, dims=[2, 3]).contiguous()

            if groups != 1:
                revert_weight = revert_weight.reshape(
                    groups, out_c, weight_c, weight_height, weight_width
                )
                revert_weight = revert_weight.transpose(1, 2)
                revert_weight = revert_weight.reshape(
                    groups * weight_c, out_c, weight_height, weight_width
                ).contiguous()
            else:
                revert_weight = revert_weight.transpose(0, 1).contiguous()

            new_out_height = out_grad.shape[2] + (stride_height - 1) * (
                out_grad.shape[2] - 1
            )
            new_out_width = out_grad.shape[3] + (stride_width - 1) * (
                out_grad.shape[3] - 1
            )

            new_out = torch.zeros(
                out_grad.shape[0],
                out_grad.shape[1],
                new_out_height,
                new_out_width,
                device=device,
                dtype=out_grad.dtype,
            )

            # copy out_grad to new_out
            if stride_height > 1 or stride_width > 1:
                for i in range(out_grad.shape[2]):
                    for j in range(out_grad.shape[3]):
                        new_out[:, :, i * (stride_height), j * (stride_width)] = (
                            out_grad[:, :, i, j]
                        )
            else:
                new_out = out_grad

            input_back = torch.zeros(
                in_n,
                weight_c * groups,
                input_height,
                input_width,
                dtype=torch.float32,
                device=device,
            )

            grid = lambda META: (
                triton.cdiv(
                    out_grad.shape[0] * input_height * input_width,
                    META["BLOCK_NI_HO_WO"],
                ),
                triton.cdiv(int(weight_c), META["BLOCK_CO"]),
                groups,
            )
            bias_zero = torch.zeros(
                groups * weight_c, device=device, dtype=out_grad.dtype
            )

            # Backward path: out_c is passed as kernel's weight_c (constexpr K dim).
            # When out_c < 16, AABS shrinks BLOCK_CI below 16, violating tl.dot K>=16.
            # Pad revert_weight (dim=1) and new_out (channel dim) so the K dim >= 16.
            _MIN_DOT_K = 16
            bwd_weight_c = out_c  # This becomes the kernel's weight_c constexpr
            if bwd_weight_c < _MIN_DOT_K:
                pad_c = _MIN_DOT_K - bwd_weight_c
                # Pad revert_weight on dim=1 (the out_c/group dimension)
                # revert_weight shape: [groups*weight_c, out_c, kH, kW]
                revert_weight = torch.nn.functional.pad(
                    revert_weight, (0, 0, 0, 0, 0, pad_c)
                )
                # Pad new_out on channel dim (dim=1).
                # new_out shape: [N, groups*out_c, H, W]
                # Each group has out_c channels, need to pad each group to _MIN_DOT_K.
                if groups == 1:
                    new_out = torch.nn.functional.pad(
                        new_out, (0, 0, 0, 0, 0, pad_c)
                    )
                else:
                    N_bwd, C_bwd, H_bwd, W_bwd = new_out.shape
                    new_out = new_out.reshape(N_bwd, groups, out_c, H_bwd, W_bwd)
                    new_out = torch.nn.functional.pad(
                        new_out, (0, 0, 0, 0, 0, pad_c)
                    )
                    new_out = new_out.reshape(
                        N_bwd, groups * (out_c + pad_c), H_bwd, W_bwd
                    )
                bwd_weight_c = bwd_weight_c + pad_c

            conv2d_forward_kernel[grid](
                new_out,
                revert_weight,
                input_back,
                bias_zero,
                out_grad.shape[0],
                new_out_height,
                new_out_width,
                groups * weight_c,
                input_height,
                input_width,
                *new_out.stride(),
                *revert_weight.stride(),
                *input_back.stride(),
                bwd_weight_c,
                weight_height,
                weight_width,
                1,
                1,
                revert_padding_height,
                revert_padding_width,
                dilation_height,
                dilation_width,
                groups=groups,
            )

        weight_back = torch.zeros(
            out_c * groups,
            weight_c,
            weight_height,
            weight_width,
            dtype=weight.dtype,
            device=device,
        )
        # wave121: spine-opt cannot bufferize the reduce loop inside
        # conv2d_backward_kernel_weight (3-deep h/w/n loop around a tl.dot
        # accumulator: tiles under 32 fail outright, and the 32-wide variant
        # never returns from spine-opt).  Route the weight gradient through
        # im2col + mm instead; FLAGGEMS_SPACEMIT_CONV_WGRAD_UNFOLD=0 restores
        # the kernel.
        if os.environ.get("FLAGGEMS_SPACEMIT_CONV_WGRAD_UNFOLD", "1") != "0":
            weight_back = _conv2d_weight_grad_unfold(
                input,
                out_grad,
                out_c,
                weight_c,
                weight_height,
                weight_width,
                (stride_height, stride_width),
                (padding_height, padding_width),
                (dilation_height, dilation_width),
                groups,
                weight.dtype,
            )
        else:
            grid_weight = lambda meta: (
                triton.cdiv(
                    weight_c * weight_height * weight_width, meta["BLOCK_CI_HK_WK"]
                ),
                groups,
                triton.cdiv(out_c, meta["BLOCK_CO"]),
            )
            conv2d_backward_kernel_weight[grid_weight](
                input,
                out_grad,
                weight_back,
                *input.stride(),
                *weight.stride(),
                *out_grad.stride(),
                input_height,
                input_width,
                weight_height,
                weight_width,
                weight_c,
                in_n,
                stride_height,
                stride_width,
                out_height,
                out_width,
                out_c,
                padding_height,
                padding_width,
                dilation_height,
                dilation_width,
            )
        if bias is not None:
            # wave122: one reduction over (N, L) instead of (N, H, W); bitwise
            # identical and 1.4x faster (11.8 -> 8.1 ms at N8 C64 32x32).
            # wave123: f16/bf16 bias gradients accumulate in f32 too; the f16
            # reduction is 3e-4 off relative to f64 (f32: 1e-7).
            bg_in = out_grad.reshape(out_grad.shape[0], out_grad.shape[1], -1)
            if bg_in.dtype in (torch.float16, torch.bfloat16):
                bg_in = bg_in.float()
            bias_grad = bg_in.sum(dim=(0, 2)).to(out_grad.dtype)
        else:
            bias_grad = None
        return (
            input_back,
            weight_back,
            bias_grad,
            None,
            None,
            None,
            None,
        )


# todo test SymInt[2] of stride or padding
def _px1_train_route(input, weight, bias, stride, padding, dilation, groups):
    """wave104: 1-pixel 1x1 conv on the training path, or None.

    The call has to be made here, not inside Conv2d.forward: a nested
    autograd.Function is invisible to the engine (probe w104 - the graph node
    came out as Conv2dBackward with no saved tensors), so the fast Function
    only works when it is the thing conv2d() returns.
    """
    if not torch.is_grad_enabled():
        return None
    try:
        from flag_gems.runtime.backend._spacemit.ops.conv2d_fast import (
            conv1x1_px_train,
        )
    except ImportError:
        return None
    return conv1x1_px_train(input, weight, bias, stride, padding, dilation, groups)


def conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    fast_train_y = _px1_train_route(
        input, weight, bias, stride, padding, dilation, groups
    )
    if fast_train_y is not None:
        return fast_train_y
    if isinstance(padding, str):
        if padding == "same":
            assert stride == 1, "Doesn't support any stride values other than 1 \
                in padding = 'same' mode, received stride value {stride}"
            ih = input.shape[-2]
            iw = input.shape[-1]
            kernel_size_h = weight.shape[-2]
            kernel_size_w = weight.shape[-1]
            padding_h = int(
                math.ceil(
                    (stride * (ih - 1) + 1 + dilation * (kernel_size_h - 1) - ih) / 2
                )
            )
            padding_w = int(
                math.ceil(
                    (stride * (iw - 1) + 1 + dilation * (kernel_size_w - 1) - iw) / 2
                )
            )
            oh = int(
                (ih + 2 * padding_h - dilation * (kernel_size_h - 1) - 1) / stride + 1
            )
            ow = int(
                (iw + 2 * padding_w - dilation * (kernel_size_w - 1) - 1) / stride + 1
            )
            # Use per-dimension padding so asymmetric kernels (kh != kw) pad each
            # spatial axis independently; the trailing slice trims the extra pad
            # that ceil() introduces on the bottom/right, matching torch's "same".
            padding = (padding_h, padding_w)
            # wave99: route "same" through the inference fast entry as well.
            # It takes the resolved (padding_h, padding_w) and computes the
            # same OH/OW; ceil() can leave one extra row/column on the
            # bottom/right, which the same trailing slice trims.  Training,
            # requires_grad and odd shapes return None and keep the autograd
            # path unchanged.
            try:
                from flag_gems.runtime.backend._spacemit.ops.conv2d_fast import (
                    conv2d_infer,
                )

                fast_y = conv2d_infer(
                    input, weight, bias, stride, padding, dilation, groups
                )
            except ImportError:
                fast_y = None
            if fast_y is not None:
                if oh == ih and ow == iw:
                    return fast_y
                return fast_y[..., (oh - ih) :, (ow - iw) :]
            fast_train_y = _px1_train_route(
                input, weight, bias, stride, padding, dilation, groups
            )
            if fast_train_y is not None:
                return fast_train_y
            return Conv2d.apply(input, weight, bias, stride, padding, dilation, groups)[
                ..., (oh - ih) :, (ow - iw) :
            ]
        elif padding == "valid":
            # wave100: "valid" is plain zero padding, so the memoized inference
            # entry applies here as well (it saves Conv2d.apply + the second
            # predicate cascade, 55-65 us/call on the ~1 ms cells).  Anything
            # the entry declines (training, requires_grad, non-contiguous,
            # unusual shapes) falls back to the autograd path unchanged.
            try:
                from flag_gems.runtime.backend._spacemit.ops.conv2d_fast import (
                    conv2d_infer,
                )

                fast_y = conv2d_infer(
                    input, weight, bias, stride, 0, dilation, groups
                )
            except ImportError:
                fast_y = None
            if fast_y is not None:
                return fast_y
            fast_train_y = _px1_train_route(
                input, weight, bias, stride, 0, dilation, groups
            )
            if fast_train_y is not None:
                return fast_train_y
            return Conv2d.apply(input, weight, bias, stride, 0, dilation, groups)
        else:
            raise ValueError(
                f"Unsupported padding string: {padding}, only'valild'/'same' are allowed."
            )
    else:
        # wave97: inference fast entry.  Conv2d.apply (27 us) + its pre-checks
        # (11 us) + the second predicate cascade in conv2d_direct (18-32 us)
        # are all a function of the call signature; conv2d_infer memoizes the
        # plan and calls conv2d_direct directly.  None means "not on the direct
        # route" (training, non-contiguous, odd shapes) and the call falls
        # through unchanged, so this cannot alter behaviour outside inference.
        try:
            from flag_gems.runtime.backend._spacemit.ops.conv2d_fast import (
                conv2d_infer,
            )

            fast_y = conv2d_infer(
                input, weight, bias, stride, padding, dilation, groups
            )
            if fast_y is not None:
                return fast_y
        except ImportError:
            pass
        return Conv2d.apply(input, weight, bias, stride, padding, dilation, groups)
