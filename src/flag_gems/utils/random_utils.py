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

import torch
import triton
import triton.language as tl

import flag_gems
from flag_gems.runtime import torch_device_fn

# The spacemit branch used to read the last two int64 words of the CPU
# mt19937 state and write the advanced offset back into them.  In this torch
# build that state is 5056 bytes (632 int64) and its tail is always zero:
# every call returned seed=0, offset=0 and every draw repeated the same
# numbers -- torch.rand returned the same tensor, dropout the same mask,
# manual_seed changed nothing (measured: two consecutive torch.rand(8) equal).
# Keep the offset in a process counter and take the seed from the default
# generator, which is what torch.manual_seed() actually advances.
_SPACEMIT_PHILOX_OFFSET = 0
_SPACEMIT_PHILOX_SEED = None


def _spacemit_seed_offset(increment):
    """(seed, offset) for the next philox draw on the spacemit CPU path."""
    global _SPACEMIT_PHILOX_OFFSET, _SPACEMIT_PHILOX_SEED

    increment = (int(increment) + 3) // 4 * 4
    if _SPACEMIT_PHILOX_SEED is None:
        seed = int(torch.initial_seed()) & 0x7FFFFFFF
    else:
        seed = _SPACEMIT_PHILOX_SEED
    offset = _SPACEMIT_PHILOX_OFFSET
    _SPACEMIT_PHILOX_OFFSET += increment
    return seed, offset

try:
    uint_to_uniform_float = tl.uint_to_uniform_float
except AttributeError:
    # Copied from triton.language package for compatibility
    @triton.jit
    def uint_to_uniform_float(x):
        """
        Numerically stable function to convert a random uint into a random float uniformly sampled in [0, 1).
        """
        # TODO: fix frontend issues and cleanup
        # conditions can be simplified
        # scale is ((2**23 - 1) / 2**23) * 2**(N_BITS - 1)
        if tl.constexpr(x.dtype == tl.uint32) or tl.constexpr(x.dtype == tl.int32):
            # maximum value such that `MAX_INT * scale < 1.0` (with float rounding)
            x = x.to(tl.int32, bitcast=True)
            scale = 4.6566127342e-10
        else:
            tl.static_assert(
                tl.constexpr(x.dtype == tl.uint64) or tl.constexpr(x.dtype == tl.int64)
            )
            x = x.to(tl.int64, bitcast=True)
            scale = 1.0842020432385337e-19
        x = tl.where(x < 0, -x - 1, x)
        return x * scale


# This function is roughly a python wrapper of CUDAGeneratorImpl::philox_cuda_state in Pytorch.
# https://github.com/pytorch/pytorch/blob/8a4597980c2692b73f35fb3c7145eaeaf2273e77/aten/src/ATen/cuda/CUDAGeneratorImpl.cpp#L452
# It returns the current state of the default Philox RNG in seed and offset and
# updates the next offset by adding `increment`.
def philox_backend_seed_offset(increment, generator=None):
    if flag_gems.vendor_name == "spacemit":
        return _spacemit_seed_offset(increment)
    if generator is None:
        device = torch_device_fn.current_device()
        generator = torch_device_fn.default_generators[device]
    state_copy = generator.get_state()
    # TODO[kunlunxin]: we will upgrade torch version in 2025.04
    if flag_gems.vendor_name in ("kunlunxin", "aipu"):
        c0, c1 = state_copy.view(torch.int64)[-2], state_copy.view(torch.int64)[-1]
    else:
        c0, c1 = state_copy.view(torch.int64)

    seed, offset = int(c0), int(c1)
    increment = (increment + 3) // 4 * 4
    c1 += increment
    # get_state returns a new tensor, so it needs set_state to update the actual generator state.
    generator.set_state(state_copy)
    return seed, offset


def get_philox_state(device=None):
    """(seed, offset) the next draw will use, on backends that can replay it.

    The spacemit CPU path keeps both in module state rather than in a torch
    generator, so a caller that needs to rebuild the same random tensor later
    (the chunked/blocked attention backward does) can snapshot this pair and
    hand it back to set_philox_state().
    """
    if flag_gems.vendor_name == "spacemit":
        seed = _SPACEMIT_PHILOX_SEED
        if seed is None:
            seed = int(torch.initial_seed()) & 0x7FFFFFFF
        return seed, _SPACEMIT_PHILOX_OFFSET
    return None


def set_philox_state(seed, offset, device=None):
    global _SPACEMIT_PHILOX_OFFSET, _SPACEMIT_PHILOX_SEED
    assert offset % 4 == 0
    if flag_gems.vendor_name == "spacemit":
        _SPACEMIT_PHILOX_SEED = int(seed) & 0x7FFFFFFF
        _SPACEMIT_PHILOX_OFFSET = int(offset)
    else:
        device = device or torch_device_fn.current_device()
        gen = torch_device_fn.default_generators[device]
        state_copy = gen.get_state()
        state_copy.view(torch.int64)[0] = seed
        state_copy.view(torch.int64)[1] = offset
        gen.set_state(state_copy)
    return


def per_thread_offset(N, num_blocks, num_warps, warp_threads=32):
    block_threads = num_warps * warp_threads
    max_threads = num_blocks * block_threads
    offset = (N + max_threads - 1) // max_threads
    return offset


@triton.jit
def uniform(seed, philox_offset, offset):
    seed = seed.to(tl.int64)
    philox_offset = philox_offset.to(tl.int64)
    c0 = (philox_offset & 0xFFFFFFFF).to(tl.uint32)
    c1 = ((philox_offset >> 32) & 0xFFFFFFFF).to(tl.uint32)
    i4 = offset
    c0 += i4
    _O = c0 * 0
    r0, r1, r2, r3 = tl.philox(seed, c0, c1, _O, _O)
    r0 = uint_to_uniform_float(r0)
    r1 = uint_to_uniform_float(r1)
    r2 = uint_to_uniform_float(r2)
    r3 = uint_to_uniform_float(r3)
    return r0, r1, r2, r3
