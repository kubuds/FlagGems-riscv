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
"""copy_ with a dtype cast into a contiguous destination (wave227).

Until wave227 the direct kernel only accepted dst.dtype == src.dtype; every cast
copy fell to the pointwise kernel, 43-50 ms for 4.19M elements against 1.5-4 ms
here.  These tests pin the value contract against torch's own copy_ bit for bit,
pin the pairs the gate must refuse (f64 -> 8-bit integers and floats -> uint8,
where the two paths disagree on the result itself), and pin the bool
destination, which the pointwise path converts by truncating bits instead of
comparing against zero.

wave229: f64 -> f16/bf16 moved from the refused list to the admitted one.  aten
converts a double to half in two steps (double -> float -> half); the kernels
now cast a float64 source to float32 before the store, so the values match torch
word for word, including the near-midpoint band where one rounding differs.
"""

import importlib

import pytest
import torch

import flag_gems

sm_copy = importlib.import_module(
    "flag_gems.runtime.backend._spacemit.ops.copy"
)

pytestmark = pytest.mark.skipif(
    getattr(flag_gems, "vendor_name", "spacemit") != "spacemit",
    reason="the direct copy kernel lives in the spacemit backend copy_",
)

F16, BF16, F32, F64 = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)
I8, U8, I32, I64 = torch.int8, torch.uint8, torch.int32, torch.int64
BOOL = torch.bool

_WORD = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def _bits(t):
    return t.contiguous().view(_WORD[t.element_size()])


def _src(shape, dtype, specials=True):
    """A distinct value per lane, plus the conversion edges in the first lanes.

    The values are exact in every dtype (a multiple of 1/8, magnitude below 128),
    so a widening or narrowing conversion has one right answer per lane and a
    shifted store shows up as a value mismatch instead of a duplicate.  The
    specials cover NaN, both infinities, -0.0, the smallest f32 subnormal and a
    couple of ordinary negatives.
    """
    n = 1
    for s in shape:
        n *= s
    idx = torch.arange(n, dtype=torch.int64)
    if dtype is BOOL:
        return ((idx * 37) % 3 == 0).reshape(shape)
    if dtype in (I8, U8):
        return ((idx * 37) % 251 - 125).reshape(shape).to(dtype)
    if dtype in (I32, I64):
        return ((idx * 37) % 2000001 - 1000000).reshape(shape).to(dtype)
    t = ((idx * 37) % 2001 - 1000).to(torch.float32).reshape(shape) / 8.0
    flat = t.reshape(-1)
    if n >= 8 and specials:
        flat[1] = float("nan")
        flat[2] = float("inf")
        flat[3] = float("-inf")
        flat[5] = -0.0
        flat[7] = 1e-45 if dtype is F32 else 0.0
    return t if dtype is F32 else t.to(dtype)


def _ref(shape, dtype, src):
    ref = torch.empty(shape, dtype=dtype)
    ref.copy_(src)          # called outside use_gems(): this is torch's answer
    return ref


ADMITTED = [
    # float <-> float
    ("f32_f16", F32, F16, (512, 384)),
    ("f16_f32", F16, F32, (512, 384)),
    ("f32_bf16", F32, BF16, (512, 384)),
    ("bf16_f32", BF16, F32, (512, 384)),
    ("f16_bf16", F16, BF16, (1024, 96)),
    ("bf16_f16", BF16, F16, (1024, 96)),
    ("f64_f32", F64, F32, (256, 192)),
    ("f64_f16", F64, F16, (256, 192)),
    ("f64_bf16", F64, BF16, (256, 192)),
    ("f32_f64", F32, F64, (256, 192)),
    ("f16_f64", F16, F64, (256, 192)),
    # int <-> float, int <-> int
    ("i32_f32", I32, F32, (512, 384)),
    ("f32_i32", F32, I32, (512, 384)),
    ("i8_f32", I8, F32, (512, 384)),
    ("f32_i8", F32, I8, (512, 384)),
    ("i64_i32", I64, I32, (512, 384)),
    ("i32_i64", I32, I64, (512, 384)),
    ("u8_f16", U8, F16, (512, 384)),
    ("i64_f32", I64, F32, (512, 384)),
    ("i64_f64", I64, F64, (256, 192)),
    # bool on either side
    ("b_f32", BOOL, F32, (512, 384)),
    ("f32_b", F32, BOOL, (512, 384)),
    ("i64_b", I64, BOOL, (512, 384)),
    # tails: BLOCK is 8192, neither size is a multiple of it
    ("f32_f16_tail", F32, F16, (3001,)),
    ("f16_f32_tail", F16, F32, (8193,)),
    ("f32_b_tail", F32, BOOL, (9001,)),
    # 1-D and 4-D so the shape path is covered too
    ("f32_f16_1d", F32, F16, (65536,)),
    ("f32_f16_4d", F32, F16, (2, 3, 32, 64)),
]


@pytest.mark.parametrize("name,sdt,ddt,shape", ADMITTED)
def test_cast_bits(name, sdt, ddt, shape):
    src = _src(shape, sdt)
    ref = _ref(shape, ddt, src)
    with flag_gems.use_gems():
        dst = torch.empty(shape, dtype=ddt)
        out = dst.copy_(src)
        assert out is dst
    assert torch.equal(_bits(dst), _bits(ref)), name


@pytest.mark.parametrize("name,sdt,ddt,shape", ADMITTED)
def test_cast_gate_takes_fast_path(name, sdt, ddt, shape):
    src = _src(shape, sdt)
    dst = torch.empty(shape, dtype=ddt)
    assert sm_copy._fast_path_ok(dst, src), name
    assert sm_copy._cast_ok(ddt, sdt), name


REFUSED = [
    # the two paths disagree on the result, not just the speed: keep the old one
    (F64, I8), (F64, U8),
    (I64, I8), (I64, U8),
    (F16, U8), (BF16, U8), (F32, U8),
]


def test_cast_gate_rejections():
    src = torch.arange(4096, dtype=torch.float32)
    for sdt, ddt in REFUSED:
        s = src.to(sdt)
        assert not sm_copy._cast_ok(ddt, sdt), (sdt, ddt)
        assert not sm_copy._fast_path_ok(torch.empty(4096, dtype=ddt), s), (sdt, ddt)
    # dtypes outside the verified cast set keep the pointwise path for casts,
    # while a same-dtype int16 copy was already on the direct kernel
    assert not sm_copy._cast_ok(torch.int16, F32)
    assert not sm_copy._cast_ok(F32, torch.int16)
    assert not sm_copy._fast_path_ok(
        torch.empty(4096, dtype=torch.int16),
        torch.arange(4096, dtype=F32))
    assert sm_copy._fast_path_ok(torch.empty(4096, dtype=torch.int16),
                                 torch.arange(4096, dtype=torch.int16))
    # same dtype is unaffected by the cast gate
    assert sm_copy._cast_ok(F32, F32)
    assert sm_copy._fast_path_ok(torch.empty(4096, dtype=I64),
                                 torch.arange(4096, dtype=I64))


def test_refused_pairs_still_match_torch():
    """The refused pairs fall back; their result must equal torch's own copy_."""
    for sdt, ddt in REFUSED:
        src = _src((128, 96), sdt)
        ref = _ref((128, 96), ddt, src)
        with flag_gems.use_gems():
            dst = torch.empty((128, 96), dtype=ddt)
            dst.copy_(src)
        assert torch.equal(_bits(dst), _bits(ref)), (sdt, ddt)


def test_bool_destination_semantics():
    """!= 0, not a bit truncation: -0.0 is False, NaN is True, 0.5 is True."""
    vals = [0.0, -0.0, 0.5, -0.5, 2.0, 1e-8, -1e-8, 1e30,
            float("nan"), float("inf"), float("-inf")]
    for dt in (F16, F32, F64, I8, U8, I32, I64):
        src = torch.tensor(vals, dtype=torch.float32).to(dt)
        ref = torch.empty(src.shape, dtype=BOOL)
        ref.copy_(src)
        with flag_gems.use_gems():
            dst = torch.zeros(src.shape, dtype=BOOL)
            dst.copy_(src)
        assert torch.equal(_bits(dst), _bits(ref)), dt
        # the raw bytes must be 0/1, the shape of the old bug was 2 and 255
        raw = dst.view(torch.uint8)
        assert int(raw.max()) <= 1, dt


def test_int64_now_uses_the_direct_kernel():
    src = torch.arange(8192, dtype=torch.int64) - 4096
    ref = src.clone()
    with flag_gems.use_gems():
        dst = torch.empty(8192, dtype=torch.int64)
        dst.copy_(src)
    assert torch.equal(_bits(dst), _bits(ref))
    assert sm_copy._fast_path_ok(torch.empty(8192, dtype=I64), src)


def test_cast_alias_falls_through():
    base = torch.arange(4096, dtype=torch.float32)
    ref = base.clone()
    ref[::2].copy_(ref[1::2])
    with flag_gems.use_gems():
        base[::2].copy_(base[1::2])
    assert torch.equal(_bits(base), _bits(ref))


def test_cast_noncontiguous_src_falls_back():
    base_s = _src((256, 512), F16, specials=False)
    src = base_s[:, 1::2]
    assert not sm_copy._fast_path_ok(torch.empty(256, 256, dtype=torch.float32), src)
    ref = torch.empty(256, 256, dtype=torch.float32)
    ref.copy_(src)
    with flag_gems.use_gems():
        dst = torch.empty(256, 256, dtype=torch.float32)
        dst.copy_(src)
    assert torch.equal(_bits(dst), _bits(ref))


def test_cast_broadcast_src_still_generic():
    """sum()/mean() backward hands copy_ a stride-0 source; it must stay correct."""
    src = torch.tensor([3.5], dtype=torch.float32).expand(128, 96)
    ref = torch.empty(128, 96, dtype=torch.float16)
    ref.copy_(src)
    with flag_gems.use_gems():
        dst = torch.empty(128, 96, dtype=torch.float16)
        dst.copy_(src)
    assert torch.equal(_bits(dst), _bits(ref))


def test_cast_scalar_fill_unbroken():
    with flag_gems.use_gems():
        dst = torch.empty(4096, dtype=torch.float16)
        dst.copy_(0.25)
    assert float(dst.max()) == 0.25 and float(dst.min()) == 0.25


def test_cast_shares_the_same_kernel_constant():
    """BLOCK covers the tile sweep that measured best (8192 for every pair)."""
    assert sm_copy._BLOCK == 8192


# ---------------------------------------------------------------- wave229 ----
# f64 -> f16/bf16: aten rounds twice (double -> float -> half).  A direct store
# rounds once and disagrees on the values that sit within one float ulp of a
# half midpoint, so the kernels cast through float32 first.


def _f64_src(shape, seed=0):
    """f64 values dense enough to hit the near-midpoint band.

    Uniform over the whole f16 range: 4.19M of these gave 262 (f16) and 25
    (bf16) words where a single rounding differs from torch before the kernels
    cast through f32.
    """
    g = torch.Generator().manual_seed(seed)
    n = 1
    for s in shape:
        n *= s
    x = torch.empty(n, dtype=torch.float64).uniform_(-70000.0, 70000.0, generator=g)
    x[:13] = torch.tensor(
        [float("nan"), float("inf"), float("-inf"), -0.0, 0.0, 5e-324, 1e-320,
         65504.0, 65519.999999999996, 65520.0, 65536.0, -65520.0, 1e300],
        dtype=torch.float64)
    return x.reshape(shape)


def _single_round_to_half(x, dt):
    """Round a double straight to f16/bf16 in one step, the way a bare store does."""
    import struct

    if dt is F16:
        vals = [struct.unpack("e", struct.pack("e", float(v)))[0]
                for v in x.reshape(-1).tolist()]
        return torch.tensor(vals, dtype=F16).reshape(x.shape)
    import numpy as np

    a = x.numpy().astype(np.float64)
    u = a.view(np.uint64).copy()
    lsb = (u >> np.uint64(45)) & np.uint64(1)
    u = u + np.uint64((1 << 44) - 1) + lsb
    u &= ~np.uint64((1 << 45) - 1)
    return torch.from_numpy(u.view(np.float64)).to(BF16)


@pytest.mark.parametrize("ddt", [F16, BF16])
def test_f64_to_half_rounds_twice_like_torch(ddt):
    shape = (512, 1536)                    # 786k values
    src = _f64_src(shape)
    ref = _ref(shape, ddt, src)
    with flag_gems.use_gems():
        dst = torch.empty(shape, dtype=ddt)
        dst.copy_(src)
    assert torch.equal(_bits(dst), _bits(ref))
    # the sample must be able to tell the two conversions apart, otherwise this
    # test would pass on the one-rounding kernel too
    use = torch.isfinite(src) & (src.abs() < 65000.0)
    single = _single_round_to_half(src[use], ddt)
    differ = int((_bits(single) != _bits(ref[use])).sum().item())
    assert differ > 0, "sample has no near-midpoint values"


@pytest.mark.parametrize("ddt", [F16, BF16])
def test_f64_to_half_gate_admits_the_pair(ddt):
    src = _src((64, 96), F64)
    assert sm_copy._cast_ok(ddt, F64)
    assert sm_copy._fast_path_ok(torch.empty((64, 96), dtype=ddt), src)
    assert (F64, ddt) not in sm_copy._UNSAFE_CASTS


@pytest.mark.parametrize("ddt", [F16, BF16])
def test_f64_to_half_strided_routes_match_torch(ddt):
    shape = (256, 256)
    src = _f64_src(shape)
    ref = _ref(shape, ddt, src)
    with flag_gems.use_gems():
        dst_t = torch.empty(shape, dtype=ddt).t()          # t2d destination
        dst_t.copy_(src)
        dst_s = torch.empty(shape, dtype=ddt)              # t2d source
        dst_s.copy_(src.t())
        dst_r = torch.empty(shape[0], shape[1] // 2, dtype=ddt)   # rows kernel
        dst_r.copy_(src[:, ::2])
        v_t = src.t().to(ddt)                              # to_copy, preserve format
    assert torch.equal(_bits(dst_t), _bits(ref))
    assert torch.equal(_bits(dst_s), _bits(ref.t()))
    assert torch.equal(_bits(dst_r), _bits(ref[:, ::2]))
    assert torch.equal(_bits(v_t), _bits(ref.t()))
    assert v_t.stride() == src.t().stride()
