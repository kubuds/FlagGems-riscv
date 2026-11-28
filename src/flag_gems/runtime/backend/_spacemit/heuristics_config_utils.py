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

import triton


def argmax_heur_block_m(args):
    return 4 if args["M"] < 4096 else 8


def argmax_heur_block_n(args):
    return min(4096, triton.next_power_of_2(args["N"]))


def argmin_heur_block_m(args):
    return 4 if args["M"] < 4096 else 8


def argmin_heur_block_n(args):
    return min(4096, triton.next_power_of_2(args["N"]))


def bmm_heur_divisible_m(args):
    return args["M"] % args["TILE_M"] == 0


def bmm_heur_divisible_n(args):
    return args["N"] % args["TILE_N"] == 0


def bmm_heur_divisible_k(args):
    return args["K"] % args["TILE_K"] == 0


def dropout_heur_block(args):
    if args["N"] <= 512:
        return 512
    else:
        return 1024


def dropout_heur_num_warps(args):
    if args["N"] <= 512:
        return 4
    elif args["N"] <= 1024:
        return 8
    else:
        return 16


def exponential_heur_block(args):
    if args["N"] <= 512:
        return 512
    else:
        return 1024


def exponential_heur_num_warps(args):
    if args["N"] <= 512:
        return 4
    elif args["N"] <= 1024:
        return 8
    else:
        return 16


def gather_heur_block_m(args):
    return min(4, triton.next_power_of_2(triton.cdiv(args["N"], 2048)))


def gather_heur_block_n(args):
    return min(2048, triton.next_power_of_2(args["N"]))


def index_select_heur_block_m(args):
    return min(4, triton.next_power_of_2(triton.cdiv(256, args["N"])))


def index_select_heur_block_n(args):
    m = min(triton.next_power_of_2(triton.cdiv(args["N"], 16)), 512)
    return max(m, 16)


def mm_heur_even_k(args):
    return args["K"] % args["BLOCK_SIZE_K"] == 0


def rand_heur_block(args):
    if args["N"] <= 512:
        return 512
    else:
        return 1024


def rand_heur_num_warps(args):
    if args["N"] <= 512:
        return 4
    elif args["N"] <= 1024:
        return 8
    else:
        return 16


def randn_heur_block(args):
    if args["N"] <= 512:
        return 512
    else:
        return 1024


def randn_heur_num_warps(args):
    if args["N"] <= 512:
        return 4
    elif args["N"] <= 1024:
        return 8
    else:
        return 16


def softmax_heur_tile_k(args):
    MAX_TILE_K = 8192
    # wave129: spine-triton aborts the whole process ("spineTcmAcquire failed
    # for tcm_id=N") when this tile is narrower than 8 columns, so every op
    # sharing this heuristic (log_softmax / softmax / sum / prod / std /
    # logsumexp, non-inner reductions) crashed on K in 1..7, e.g.
    # torch.sum(torch.randn(64, 12, 7), dim=1).  Tiles wider than K are masked
    # by the kernels and measured correct.
    MIN_TILE_K = 8
    NUM_SMS = 8
    tile_k = 1
    upper_bound = min(args["K"], MAX_TILE_K)
    while tile_k <= upper_bound:
        num_blocks = args["M"] * triton.cdiv(args["K"], tile_k)
        num_waves = num_blocks / NUM_SMS
        if (num_waves > 1) and (tile_k * 2 <= upper_bound):
            tile_k *= 2
        else:
            break
    return max(tile_k, MIN_TILE_K)


def softmax_heur_tile_n_non_inner(args):
    return triton.cdiv(8192, args["TILE_K"])


def softmax_heur_one_tile_per_cta(args):
    return args["TILE_N"] >= args["N"]


def softmax_heur_num_warps_non_inner(args):
    tile_size = args["TILE_N"] * args["TILE_K"]
    if tile_size < 2048:
        return 4
    elif tile_size < 4096:
        return 8
    else:
        return 16


def softmax_heur_tile_n_inner(args):
    # wave130: spine-triton miscompiles a full tl.sum over a 1-D tile of <= 16
    # lanes (NaN out of softmax, 0.0 out of std whenever TILE_N ==
    # next_pow2(N) <= 16).  Every inner-reduction kernel below does exactly
    # that reduction, so keep the tile at 32 lanes minimum; the masked tail
    # costs nothing measurable at these sizes.
    if args["N"] <= (32 * 1024):
        return max(32, triton.next_power_of_2(args["N"]))
    else:
        return 4096


def softmax_heur_num_warps_inner(args):
    tile_size = args["TILE_N"]
    if tile_size < 2048:
        return 4
    elif tile_size < 4096:
        return 8
    else:
        return 16


def softmax_heur_tile_n_bwd_non_inner(args):
    # wave131: a 1-wide tile makes spine-triton abort on TCM acquire (see
    # softmax_heur_tile_k), so keep at least 8 columns here too.
    return max(8, 1024 // args["TILE_K"])


def softmax_heur_row1d(args):
    # wave132: non-inner backward only.  A 2-D [TILE_N, TILE_K] tile loads at
    # ~1.5 GB/s here, a 1-D run at 8-11 GB/s, so stream one row at a time when
    # the lane tile is a real vector (K >= 32) and the tensor is big enough to
    # pay for the extra loop (>= 256 Ki elements).  Smaller tensors stay on the
    # 2-D path, which gets more programs out of the same grid.
    return int(
        args.get("K", 0) >= 32
        and args.get("M", 1) * args.get("N", 0) * args.get("K", 0) >= 262144
    )


def softmax_heur_tile_k_bwd(args):
    # wave132: the 1-D row route wants one wide contiguous run per program:
    # 64 lanes is the fastest point below K=512 (256 B bursts), whole-row up to
    # 2048 above it, and 2048-wide blocks past that.  Measured on K=256/512/
    # 1024/2048/7680: 1.5/1.5/2.3/2.3/2.5 ms against 12.3/4.8/4.3/4.1/2.5 for
    # the tile sizes the wave131 ladder picked.
    #
    # wave153: this is why the 128-column entry was the worst of that table.
    # The backend lowers any f32 tile wider than 64 elements into a serial run
    # of 64-lane RVV ops (vle.nxv4f32 with a runtime VL, seen in the .llir),
    # and a pure streaming kernel measures 15.5 GB/s at 256 B tiles, ~5 GB/s
    # for every tile from 512 B to 4 KB, and 22-27 GB/s from 8 KB up --
    # independent of num_warps (1/2/4/8 within noise) and of writing the
    # chunks as a runtime loop or as static unrolls.  128 columns is the first
    # width past the 256 B grain, so it pays the loop without reaching the
    # wide-tile path.  Swapping in whole-row for 512 < K <= 1024 does NOT help
    # unconditionally: at M=1 the 64-column tile won K=768 (7.4 against 11.6 ms
    # on the 5-stream apply shape) and K=960 (8.3 against 10.6) but lost K=640
    # (16.1 against 12.7) and K=896 (17.8 against 10.6), so the shape decides
    # and no M-only rule is safe; keep this one.
    if args.get("ROW1D"):
        k = args["K"]
        if k <= 512:
            return 64
        return min(2048, triton.next_power_of_2(k))
    # wave131: the forward sizing targets a single wave, which leaves the
    # backward kernels with as few as 1-8 programs.  Split K further until the
    # (M, cdiv(K, TILE_K)) grid has at least four waves.
    tile_k = softmax_heur_tile_k(args)
    while tile_k > 8 and args["M"] * triton.cdiv(args["K"], tile_k) < 32:
        tile_k //= 2
    return max(8, tile_k)


def softmax_heru_tile_m(args):
    return max(1, 1024 // args["TILE_N"])


def uniform_heur_block(args):
    if args["N"] <= 512:
        return 512
    else:
        return 1024


def uniform_heur_num_warps(args):
    if args["N"] <= 512:
        return 4
    elif args["N"] <= 1024:
        return 8
    else:
        return 16


def var_mean_heur_block_n(args):
    return triton.next_power_of_2(args["BLOCK_NUM"])


def upsample_nearest2d_SAME_H(args):
    return args["OH"] == args["IH"]


def upsample_nearest2d_SAME_W(args):
    return args["OW"] == args["IW"]


def batch_norm_heur_block_m(args):
    return min(2048, triton.next_power_of_2(args["batch_dim"]))


def batch_norm_heur_block_n(args):
    # A maximum of 16384 elements are loaded at once.
    BLOCK_M = batch_norm_heur_block_m(args)
    BLOCK_N = triton.next_power_of_2(args["spatial_dim"])
    return min(BLOCK_N, max(1, 2**14 // BLOCK_M))


def vdot_heur_block_size(args):
    n = args["n_elements"]
    if n < 1024:
        return 32
    elif n < 8192:
        return 256
    else:
        return 1024


HEURISTICS_CONFIGS = {
    "argmax": {
        "BLOCK_M": argmax_heur_block_m,
        "BLOCK_N": argmax_heur_block_n,
    },
    "argmin": {
        "BLOCK_M": argmin_heur_block_m,
        "BLOCK_N": argmin_heur_block_n,
    },
    "bmm": {
        "DIVISIBLE_M": bmm_heur_divisible_m,
        "DIVISIBLE_N": bmm_heur_divisible_n,
        "DIVISIBLE_K": bmm_heur_divisible_k,
    },
    "dropout": {
        "BLOCK": dropout_heur_block,
    },
    "exponential_": {
        "BLOCK": exponential_heur_block,
    },
    "gather": {
        "BLOCK_M": gather_heur_block_m,
        "BLOCK_N": gather_heur_block_n,
    },
    "index_select": {
        "BLOCK_M": index_select_heur_block_m,
        "BLOCK_N": index_select_heur_block_n,
    },
    "mm": {
        "EVEN_K": mm_heur_even_k,
    },
    "rand": {
        "BLOCK": rand_heur_block,
    },
    "randn": {
        "BLOCK": randn_heur_block,
    },
    "softmax_non_inner": {
        "TILE_K": softmax_heur_tile_k,
        "TILE_N": softmax_heur_tile_n_non_inner,
        "ONE_TILE_PER_CTA": softmax_heur_one_tile_per_cta,
    },
    "softmax_inner": {
        "TILE_N": softmax_heur_tile_n_inner,
        "ONE_TILE_PER_CTA": softmax_heur_one_tile_per_cta,
    },
    "softmax_backward_non_inner": {
        # wave132: ROW1D must stay first -- heuristics run in insertion order
        # and later entries read the values already resolved.
        "ROW1D": softmax_heur_row1d,
        "TILE_K": softmax_heur_tile_k_bwd,
        "TILE_N": softmax_heur_tile_n_bwd_non_inner,
        "ONE_TILE_PER_CTA": softmax_heur_one_tile_per_cta,
    },
    "softmax_backward_inner": {
        # wave131: this heuristic had no TILE_N, so TILE_N came from the tuned
        # config and could be next_pow2(N) = 4 for N=3 -> NaN out of the
        # <=16-lane full reduction.  Pin it to the same 32-lane floor that the
        # forward softmax uses.
        "TILE_N": softmax_heur_tile_n_inner,
        "TILE_M": softmax_heru_tile_m,
        "ONE_TILE_PER_CTA": softmax_heur_one_tile_per_cta,
    },
    "uniform": {
        "BLOCK": uniform_heur_block,
    },
    "upsample_nearest2d": {
        "SAME_H": upsample_nearest2d_SAME_H,
        "SAME_W": upsample_nearest2d_SAME_W,
    },
    "var_mean": {
        "BLOCK_N": var_mean_heur_block_n,
    },
    "batch_norm": {
        "BLOCK_M": batch_norm_heur_block_m,
        "BLOCK_N": batch_norm_heur_block_n,
    },
    "vdot": {
        "BLOCK_SIZE": vdot_heur_block_size,
    },
}
