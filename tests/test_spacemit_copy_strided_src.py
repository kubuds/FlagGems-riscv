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
"""copy_ out of a non-contiguous source (wave228).

wave226 taught copy_ to write into a strided destination; the source side was
still all-or-nothing (``src.is_contiguous()`` required), so ``x.t().contiguous()``
spent 337 ms on 4.19M f32 (0.1 GB/s) and ``x[::2]`` 23 ms.  The same two kernels
now take either side: the tiled transpose runs with its input and output roles
swapped when ``src.transpose(-1, -2)`` is dense, and the row kernel covers a
source whose unit-stride axis is the last one.  These tests pin the value
contract against torch's own copy_ (bit for bit) and pin the gate so that the
cases outside the two plans - both sides strided, flipped or expanded sources,
the unsafe casts - keep falling through.

wave230: the transpose kernel now keeps the column block on grid axis 0 for
single-slab (2-D) tensors, where the old launch order ran on one core and cost
68 ms for 4.19M f32 instead of 19.4 ms.  Slabbed tensors keep the old order.

wave232: for 2-byte elements with at most 384 destination rows the tile is
held at 8192 elements with TM = m/2, which turns the per-row store from 64 B
(half a line) into a full line; 256x8192 7.1 -> 2.9 ms, 128x8192 3.5 -> 1.3,
64x16384 3.5 -> 1.0, 200x3000 2.5 -> 1.0, f16 and bf16 alike.

wave231: two more launch decisions.  A tall f32 source (few columns, long rows)
gets a row-streamed kernel - one destination row per loop step, a strided 1-D
load and a contiguous 1-D store - which beats the 2-D tile 2.0-2.4x at
2048x512 and 3.3x at 8192x256.  Slabbed tensors now fold the column block when
a slab is big enough (2x2048^2 72 -> 34 ms, 2x512^2 6.9 -> 4.0), and a
512x64 tile is used when both sides are at least 1024 wide and the element is
4 bytes or smaller (2048^2 19.2 -> 17.3, f16 1024^2 7.1 -> 4.3).

wave234: the row kernel's column block follows the L1 set stride of the source
rows.  When m*4 B is 64 lines or more (m a multiple of 1024) the 256-lane
launch lands every lane on four sets and collapses - 1024x8192 93.8 -> 31.7 ms,
1024x16384 185 -> 63.5, 2048x8192 200 -> 66.5, 2x1024x8192 185.6 -> 63.9 - by
narrowing BN to 8192/g and taking BM = 128.

wave235: a tall narrow f32 plane (n <= 512) leaves the 256x32 default for a tile
whose TM follows m (256..1024) and whose TN is 8 when m is a multiple of 1024
and 16 otherwise: 3001x117 1.36 -> 0.91 ms, 1024x117 0.97 -> 0.58, 1536x256
1.97 -> 1.06, 512x512 1.86 -> 0.90; the 512-column corner with m a multiple of
1024 keeps 512x64, and the 640..960 band keeps 256x32.

wave236: the g = 8 rows launches (m a multiple of 128) take BN = 64 and split
the destination rows into four equal blocks (BM = m/4, m >= 384), and the gate
admits g = 8 past m = 1024: 896x8192 27.1 -> 16.0 ms, 640x8192 19.6 -> 12.2,
1152x4608 17.9 (tile) -> 11.3, 1408x8192 33.7 -> 25.0, 1920x8192 44.6 -> 33.6;
m = 128 keeps the old 32x256.

wave237: the f32 tile's load side aliases when the dense source rows are a
multiple of 16 cache lines apart (g = gcd(m/16, 256) >= 16); copying the source
into rows padded by 16 elements (one 64 B line) and transposing from there wins
1024x1024 4.5 -> 3.2 ms, 2048x2048 17.4 -> 12.1, 4096x4096 68.5 -> 46.9,
4096x8192 164 -> 99, 8192x8192 405 -> 201; g <= 8 keeps the plain tile, and
the 256x32 tile also pads at g = 32 (m = 512) for n >= 768: 512x1536 5.5 -> 2.8.

wave238: the padded two-pass also runs on folded slabbed f32 planes (one pad
buffer, one launch per slab; 2x4096x4096 138.9 -> 99.1 ms, 4x1024x1024
17.2 -> 14.8) and on 16-bit 2-D planes (pad 32 halfs, a full 64 B line):
m >= 2048 with g = gcd(m/32, 256) >= 16 and n >= 192 (2048x8192 57.5 ->
32.5), m = 1024 with n >= 2048 (22.3 -> 15.3); 1536, g <= 8 and m = 512 keep
the plain tile.

wave240: both tile kernels load the block already in the destination
orientation (TM rows of TN strided source elements) and store it
row-contiguously instead of loading row-contiguously and calling tl.trans;
the swap removes the backend's scratch-buffer transpose (four scalar memory
ops per element -> two) and measures 1.09-1.41x at the public entry
(4096x8192 f32 102.3 -> 89.5, 1152x2048 f32 8.0 -> 5.7, 4096x8192 f16
61.0 -> 55.9, 2304x8192 f16 35.96 -> 30.44).  The f64 -> f16/bf16 cast keeps
the old orientation (contiguous f64 load is 1.5x faster there).

wave244: the rows kernel takes the 16-bit small-m class where the tile route
was slow: m a multiple of 32 in [96, 384] with g = gcd(m/32, 256) <= 2
(192x4096 1.36x, 320x4096 1.15x, 160x4096 1.28x, 224x4096 1.39x, 352 1.28x),
BM 64 x BN 256 (32x256 below m = 160); m a multiple of 128 (g >= 4) and
m >= 416 keep the tile, which wins or ties every measured cell there.

wave245: above m = 384 the 16-bit rows launch moves to BM = m/4, BN = 128 and
opens for g <= 4 and m <= 8192 (384x8192 3.61 -> 2.85 ms, 640 5.73 -> 4.29,
896 8.25 -> 6.00, 1152 15.28 -> 12.47, 2x832x8192 1.15x, 4x544x8192 1.41x);
f16/bf16 -> f32 casts join the same gate (192x4096 2.38 -> 0.62 ms, 544 3.58
-> 1.47, 1152x8192 15.87 -> 13.18), with m = 1024 cast keeping 64x256
(15.73 -> 9.86 ms).  g >= 8 (512, 768, 1024, 1280, 1536, 1792, 2048, 3072,
4096) and m < 384 cast g > 2 keep the tile except m = 1024 cast.

wave246: f32 rows takes BM = m/4, BN = 128 on the g <= 4 classes (m >= 128)
below m = 1024 too (320x8192 6.31 -> 2.65 ms, 704 22.03 -> 12.25, 960 28.88
-> 16.46) and the gate opens the g <= 4 classes past m = 1024 (1088x8192 1.14x,
4032x16384 1.22x) and g = 8 past 2048 (2176x8704 1.10x, 3968x16384 1.14x) up
to m = 4096.  f32 -> f16/bf16 narrowing casts get their own gate: g <= 4 in
m % 32, 96..2048 with m/4 x 128, the power-of-two m = 128/256/512 shapes at
32x256 (256x8192 21.2 -> 4.1), and m > 1024 g = 16/32; 384/640/768/1024,
g = 8 above 1024 and 2048 stay on the cast tile.
"""

import importlib

import pytest
import torch
import triton

import flag_gems

sm_copy = importlib.import_module(
    "flag_gems.runtime.backend._spacemit.ops.copy"
)

pytestmark = pytest.mark.skipif(
    getattr(flag_gems, "vendor_name", "spacemit") != "spacemit",
    reason="the strided copy kernels live in the spacemit backend copy_",
)

F16, BF16, F32, F64 = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)


def _bits(t):
    w = {2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()]
    return t.contiguous().view(w)


def _src(shape, dtype):
    t = torch.randn(shape, dtype=torch.float32).to(dtype)
    flat = t.view(-1)
    if flat.numel() >= 8:
        flat[1] = float("nan")
        flat[3] = float("inf")
        flat[5] = float("-inf")
        flat[7] = -0.0
        if flat.numel() >= 9:
            flat[8] = 0.0
    return t


def _ref(dst_shape, dst_stride, dtype, src):
    ref = torch.empty_strided(dst_shape, dst_stride, dtype=dtype)
    ref.copy_(src)
    return ref


# (name, base shape, view builder, dst dtype, src dtype)
CASES = [
    ("t2d_src_2d_f32", (256, 192), lambda b: b.t(), F32, F32),
    ("t2d_src_2d_f16", (256, 192), lambda b: b.t(), F16, F16),
    ("t2d_src_2d_bf16", (256, 192), lambda b: b.t(), BF16, BF16),
    ("t2d_src_2d_f64", (96, 64), lambda b: b.t(), F64, F64),
    ("t2d_src_f16_f32", (256, 192), lambda b: b.t(), F32, F16),
    ("t2d_src_f32_f16", (256, 192), lambda b: b.t(), F16, F32),
    ("t2d_src_bf16_f32", (128, 96), lambda b: b.t(), F32, BF16),
    ("t2d_src_f32_f64", (128, 96), lambda b: b.t(), F64, F32),
    ("t2d_src_odd_127x65", (127, 65), lambda b: b.t(), F32, F32),
    ("t2d_src_odd_1023x513", (1023, 513), lambda b: b.t(), F16, F16),
    ("t2d_src_slab_3d", (3, 64, 48), lambda b: b.permute(0, 2, 1), F32, F32),
    ("rows_src_slab_4d", (2, 8, 32, 64), lambda b: b.permute(0, 2, 1, 3), F16, F16),
    ("rows_src_slab_4d_f32", (2, 8, 32, 64), lambda b: b.permute(0, 2, 1, 3), F32, F16),
    ("rows_src_rowstep2", (512, 256), lambda b: b[::2], F32, F32),
    ("rows_src_rowstep3_f16", (768, 192), lambda b: b[::3], F16, F16),
    ("rows_src_rowstep2_f16_f32", (512, 256), lambda b: b[::2], F32, F16),
    ("rows_src_colstep2", (512, 512), lambda b: b[:, ::2], F32, F32),
    ("rows_src_colstep3_f16", (512, 513), lambda b: b[:, ::3], F16, F16),
    ("rows_src_colstep2_f32_f16", (512, 512), lambda b: b[:, ::2], F16, F32),
    ("rows_src_offset_slice", (384, 320), lambda b: b[3:379, 5:313], F32, F32),
    ("rows_src_3d_rowstep", (8, 96, 64), lambda b: b[:, ::2], F32, F32),
    ("rows_src_3d_deep", (256, 64, 32), lambda b: b[::2], F16, F16),
]


@pytest.mark.parametrize("name,base_shape,mk,ddt,sdt", CASES)
def test_src_strided_bits(name, base_shape, mk, ddt, sdt):
    base = _src(base_shape, sdt)
    src = mk(base)
    dst = torch.empty(src.shape, dtype=ddt)
    ref = _ref(dst.shape, dst.stride(), ddt, src)
    with flag_gems.use_gems():
        dst.zero_()
        out = dst.copy_(src)
        assert out is dst
    assert torch.equal(_bits(dst), _bits(ref)), name


@pytest.mark.parametrize("name,base_shape,mk,ddt,sdt", CASES)
def test_src_strided_gate_takes_fast_path(name, base_shape, mk, ddt, sdt):
    base = torch.empty(base_shape, dtype=ddt)
    src = mk(base)
    dst = torch.empty(src.shape, dtype=ddt)
    assert sm_copy._strided_copy_ok(dst, src), name
    assert (
        sm_copy._s2d_plan(dst, src) is not None
        or sm_copy._rows_plan(dst, src) is not None
    ), name


def test_src_transposed_plan_is_the_dense_matrix():
    base = torch.randn(1500, 2000)
    src = base.t()
    dst = torch.empty(2000, 1500)
    assert sm_copy._s2d_plan(dst, src) == (2000, 1500)
    with flag_gems.use_gems():
        dst.copy_(src)
    assert torch.equal(_bits(dst), _bits(base.t().contiguous()))


def test_src_gate_rejections():
    f32 = torch.randn(256, 256)
    # both sides strided stays generic
    assert not sm_copy._strided_copy_ok(torch.empty(256, 512)[:, ::2], f32[:, ::2].t())
    # expanded source (stride 0) is not covered by the plans
    assert not sm_copy._strided_copy_ok(
        torch.zeros(64, 128), torch.zeros(1, 128).expand(64, 128)
    )
    # flipped source (negative stride)
    assert not sm_copy._strided_copy_ok(torch.empty(64, 128), torch.empty(64, 128).flip(1))
    # the unsafe cast pairs keep the pointwise route
    assert not sm_copy._strided_copy_ok(torch.empty(256, 256, dtype=F16), f32.to(F64))
    assert not sm_copy._strided_copy_ok(torch.empty(256, 256, dtype=torch.uint8), f32)
    # integer dtypes are outside _STRIDE_DTYPES
    assert not sm_copy._strided_copy_ok(torch.empty(256, 256, dtype=torch.int32), f32.to(torch.int32))
    # below the size floor
    assert not sm_copy._strided_copy_ok(torch.empty(8, 8), torch.randn(8, 8).t())


def test_src_both_strided_falls_back():
    base_d = torch.empty(512, 512, dtype=torch.float32)
    dst = base_d[:, ::2]
    base_s = torch.empty(512, 512, dtype=torch.float32)
    src = base_s.t()[:, ::2]
    ref = _ref(dst.shape, dst.stride(), dst.dtype, src)
    with flag_gems.use_gems():
        dst.copy_(src)
    assert torch.equal(_bits(dst), _bits(ref))


def test_src_permute_inner_stride_is_rows():
    """permute(0, 2, 1, 3) keeps a dense inner dim, so the row kernel takes it -
    each row is 64 contiguous elements with a 2048-element stride between."""
    a = torch.randn(2, 32, 96, 64)
    p = a.permute(0, 2, 1, 3)
    dst = torch.empty(p.shape)
    assert sm_copy._s2d_plan(dst, p) is None
    assert sm_copy._rows_plan(dst, p) is not None
    ref = p.contiguous().clone()
    with flag_gems.use_gems():
        dst.copy_(p)
    assert torch.equal(_bits(dst), _bits(ref))


def test_src_permute_0_3_2_1_takes_p4():
    """The unit-stride dim sits in the middle: the p4 block kernel takes it."""
    a = torch.randn(2, 32, 96, 64)
    p = a.permute(0, 3, 2, 1)
    dst = torch.empty(p.shape)
    assert sm_copy._s2d_plan(dst, p) is None
    assert sm_copy._rows_plan(dst, p) is None
    assert sm_copy._p4_plan(dst, p) == (2, 32, 96, 64, True)
    ref = p.contiguous().clone()
    with flag_gems.use_gems():
        dst.copy_(p)
    assert torch.equal(_bits(dst), _bits(ref))


def test_p4_plan_cases():
    """4-D both directions, 3-D perm(0,2,1), 5-D folded, and rejections."""
    a = torch.randn(3, 16, 8, 32)
    p = a.permute(0, 3, 2, 1)
    dense = torch.empty(p.shape)
    assert sm_copy._p4_plan(dense, p) == (3, 16, 8, 32, True)
    dview = torch.empty(a.shape).permute(0, 3, 2, 1)
    src = torch.empty(dview.shape)
    assert sm_copy._p4_plan(dview, src) == (3, 16, 8, 32, False)
    # 3-D perm(0,2,1): C = 1
    b = torch.randn(4, 16, 32)
    p3 = b.permute(0, 2, 1)
    assert sm_copy._p4_plan(torch.empty(p3.shape), p3) == (4, 16, 1, 32, True)
    # 5-D: leading axes fold into A
    c = torch.randn(2, 3, 4, 16, 8)
    p5 = c.permute(0, 1, 4, 3, 2)
    assert sm_copy._p4_plan(torch.empty(p5.shape), p5) == (6, 4, 16, 8, True)
    # other permutations fall through
    q = torch.randn(2, 8, 16, 32)
    assert sm_copy._p4_plan(torch.empty(q.shape), q.permute(0, 1, 3, 2)) is None
    assert sm_copy._p4_plan(torch.empty(q.shape), q.permute(0, 2, 1, 3)) is None
    # both sides dense is not a plan
    assert sm_copy._p4_plan(torch.empty(9, 9), torch.empty(9, 9)) is None


def test_p4_tile_and_grid_rules():
    assert sm_copy._p4_axis(128, 128) == (128, False)
    assert sm_copy._p4_axis(96, 128) == (32, False)
    assert sm_copy._p4_axis(100, 128) == (128, True)
    assert sm_copy._p4_axis(48, 32) == (16, False)
    assert sm_copy._p4_axis(24, 32) == (8, False)
    assert sm_copy._p4_axis(12, 32) == (16, True)
    # the D axis refuses a narrow exact tile: 72 wants the masked 128 tile
    assert sm_copy._p4_axis(72, 128, 32) == (128, True)
    assert sm_copy._p4_axis(96, 128, 32) == (32, False)
    assert sm_copy._p4_axis(64, 128, 32) == (64, False)
    assert sm_copy._p4_axis(16, 128, 32) == (16, True)
    assert sm_copy._p4_grid(1024) == (4, 256)
    assert sm_copy._p4_grid(256) == (4, 64)
    assert sm_copy._p4_grid(96) == (4, 24)
    assert sm_copy._p4_grid(16) == (4, 4)
    assert sm_copy._p4_grid(8) == (4, 2)
    # wave243: B-axis cap follows direction, element size and data size
    big = 1 << 20
    assert sm_copy._p4_tb_cap(True, 32, 4, big) == 128
    assert sm_copy._p4_tb_cap(True, 128, 4, big) == 128
    assert sm_copy._p4_tb_cap(True, 256, 4, big) == 64
    assert sm_copy._p4_tb_cap(False, 256, 4, big) == 128
    assert sm_copy._p4_tb_cap(True, 128, 2, big) == 128
    assert sm_copy._p4_tb_cap(True, 256, 2, big) == 32
    assert sm_copy._p4_tb_cap(False, 256, 2, big) == 128
    assert sm_copy._p4_tb_cap(True, 128, 8, big) == 64
    assert sm_copy._p4_tb_cap(False, 256, 8, big) == 64
    # tiny shapes keep 32; the 819K masked shape still takes 128
    assert sm_copy._p4_tb_cap(False, 64, 4, 1 << 17) == 32
    assert sm_copy._p4_tb_cap(False, 256, 2, 1 << 19) == 32
    assert sm_copy._p4_tb_cap(True, 128, 4, 1 << 19) == 32
    assert sm_copy._p4_tb_cap(False, 100, 2, 819200) == 128


# (name, base shape, dtype pair, permutation dims)
P4_BITS = [
    ("p4_4d_f32", (2, 32, 96, 64), F32, F32, (0, 3, 2, 1)),
    ("p4_4d_f16", (4, 16, 32, 128), F16, F16, (0, 3, 2, 1)),
    ("p4_4d_bf16", (3, 32, 24, 64), BF16, BF16, (0, 3, 2, 1)),
    ("p4_4d_f64", (2, 16, 32, 64), F64, F64, (0, 3, 2, 1)),
    ("p4_4d_f16_f32", (2, 32, 48, 64), F32, F16, (0, 3, 2, 1)),
    ("p4_4d_f32_f16", (2, 32, 48, 64), F16, F32, (0, 3, 2, 1)),
    ("p4_4d_f64_f16", (2, 16, 32, 64), F16, F64, (0, 3, 2, 1)),
    ("p4_4d_f64_bf16", (2, 16, 32, 64), BF16, F64, (0, 3, 2, 1)),
    # masked path: the block dims are not tile multiples
    ("p4_4d_mask_odd", (2, 48, 33, 65), F32, F32, (0, 3, 2, 1)),
    ("p4_4d_mask_24", (3, 24, 40, 100), F32, F32, (0, 3, 2, 1)),
    ("p4_4d_mask_f16", (2, 20, 16, 50), F16, F16, (0, 3, 2, 1)),
    # 3-D perm(0,2,1) (C = 1), and a folded 5-D
    ("p4_3d_f32", (4, 16, 64), F32, F32, (0, 2, 1)),
    ("p4_3d_f16_f32", (3, 32, 64), F32, F16, (0, 2, 1)),
    ("p4_5d_f32", (2, 3, 4, 16, 8), F32, F32, (0, 1, 4, 3, 2)),
]


@pytest.mark.parametrize("name,base_shape,ddt,sdt,mk", P4_BITS)
def test_p4_bits(name, base_shape, ddt, sdt, mk):
    base = _src(base_shape, sdt)
    if mk == (0, 2, 1):
        src = base.permute(0, 2, 1)
    else:
        src = base.permute(*mk)
    dst = torch.empty(src.shape, dtype=ddt)
    ref = _ref(dst.shape, dst.stride(), ddt, src)
    with flag_gems.use_gems():
        dst.zero_()
        dst.copy_(src)
    assert torch.equal(_bits(dst), _bits(ref)), name


@pytest.mark.parametrize("name,base_shape,ddt,sdt,mk", [
    ("p4_dst_f32", (2, 32, 96, 64), F32, F32, (0, 3, 2, 1)),
    ("p4_dst_f16", (4, 16, 32, 128), F16, F16, (0, 3, 2, 1)),
    ("p4_dst_f32_bf16", (2, 32, 48, 64), F32, BF16, (0, 3, 2, 1)),
    ("p4_dst_mask_odd", (2, 48, 33, 65), F32, F32, (0, 3, 2, 1)),
    ("p4_dst_3d", (4, 16, 64), F32, F32, (0, 2, 1)),
    ("p4_dst_5d", (2, 3, 4, 16, 8), F32, F32, (0, 1, 4, 3, 2)),
])
def test_p4_dst_bits(name, base_shape, ddt, sdt, mk):
    """The permuted view is the destination, the dense source fills it."""
    if mk == (0, 2, 1):
        view = torch.empty(base_shape, dtype=ddt).permute(0, 2, 1)
    else:
        view = torch.empty(base_shape, dtype=ddt).permute(*mk)
    src = _src(view.shape, sdt)
    ref = torch.empty_strided(view.shape, view.stride(), dtype=ddt)
    ref.copy_(src)
    with flag_gems.use_gems():
        view.zero_()
        view.copy_(src)
    assert torch.equal(_bits(view), _bits(ref)), name


def test_p4_large_b_tile_bits():
    """wave243: B > 32 shapes take the larger B-axis tile, bit for bit.

    Covers both copy directions, f32/f16/bf16/f64, cast pairs, masked B
    (50/100) and B = 256 where the store-side cap stays at 32/64.
    """
    cases = [
        ((16, 128, 64, 32), F32, F32),
        ((8, 128, 64, 64), F32, F32),
        ((4, 128, 32, 128), F32, F32),
        ((8, 64, 64, 128), F16, F16),
        ((16, 64, 64, 64), BF16, BF16),
        ((4, 128, 32, 128), F64, F64),
        ((4, 50, 24, 64), F32, F32),
        ((4, 100, 16, 128), F16, F16),
        ((2, 256, 16, 64), F32, F32),
        ((2, 256, 16, 64), F16, F16),
        ((4, 256, 16, 64), F32, F32),
        ((4, 256, 16, 64), F16, F16),
        ((2, 64, 16, 64), F16, F64),
    ]
    for shape, ddt, sdt in cases:
        base = _src(shape, sdt)
        src = base.permute(0, 3, 2, 1)
        dst = torch.empty(src.shape, dtype=ddt)
        ref = _ref(dst.shape, dst.stride(), ddt, src)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(src)
        assert torch.equal(_bits(dst), _bits(ref)), (shape, ddt, sdt, "src")
        dview = torch.empty(shape, dtype=ddt).permute(0, 3, 2, 1)
        s2 = _src(dview.shape, sdt)
        ref2 = _ref(dview.shape, dview.stride(), ddt, s2)
        with flag_gems.use_gems():
            dview.zero_()
            dview.copy_(s2)
        assert torch.equal(_bits(dview), _bits(ref2)), (shape, ddt, sdt, "dst")


def test_src_alias_falls_through():
    """dst and src sharing storage: the gate refuses and torch refuses too."""
    base = torch.randn(512, 512, dtype=torch.float32)
    assert not sm_copy._strided_copy_ok(base, base.t())
    with flag_gems.use_gems():
        with pytest.raises(RuntimeError):
            base.copy_(base.t())
    # a non-overlapping half-slice pair still goes through the generic path
    a = torch.randn(512, 512, dtype=torch.float32)
    ref = a.clone()
    ref[::2].copy_(ref[1::2])
    with flag_gems.use_gems():
        a[::2].copy_(a[1::2])
    assert torch.equal(_bits(a), _bits(ref))


def test_t2d_folded_and_legacy_grids_agree():
    """wave230: a 2-D transpose runs under both launch orders and gives the
    same words.  FOLD keeps the column block on grid axis 0 (3.5x faster at
    4.19M) and is what the entry picks for slabs == 1; the legacy layout is
    still what slabbed tensors use, so both paths must stay identical."""
    m, n = 257, 389
    tm = min(256, triton.next_power_of_2(m))
    tn = min(32, triton.next_power_of_2(n))
    mt, nt = triton.cdiv(m, tm), triton.cdiv(n, tn)
    base = torch.randn(n, m, dtype=torch.float32)
    ref = torch.empty_strided((n, m), (1, n))
    ref.copy_(base)
    got = torch.empty_strided((n, m), (1, n))
    with flag_gems.use_gems():
        sm_copy.copy_t2d_kernel[(nt, mt, 1)](base, got, m, n, nt,
                                             TM=tm, TN=tn, FOLD=True)
    assert torch.equal(_bits(got), _bits(ref))
    got2 = torch.empty_strided((n, m), (1, n))
    with flag_gems.use_gems():
        sm_copy.copy_t2d_kernel[(1, mt, nt)](base, got2, m, n, nt,
                                             TM=tm, TN=tn, FOLD=False)
    assert torch.equal(_bits(got2), _bits(ref))


def test_t2d_slab_4d_destination():
    """A transposed destination with leading slabs: the slab rides grid axis 0
    and the tile arithmetic must stay inside each slab (FOLD=False path)."""
    m, n = 128, 96
    base = _src((2, 3, m, n), F32)
    dst = torch.empty_strided((2, 3, m, n), (3 * m * n, m * n, 1, m))
    ref = torch.empty_strided((2, 3, m, n), (3 * m * n, m * n, 1, m))
    ref.copy_(base)
    assert sm_copy._t2d_plan(dst, base) == (6, n, m)
    with flag_gems.use_gems():
        dst.zero_()
        dst.copy_(base)
    assert torch.equal(_bits(dst), _bits(ref))


def test_src_transposed_public_entries():
    """x.t().contiguous() and x.t().to(f32) against native, bit for bit."""
    xh = torch.randn(512, 768, dtype=torch.float16)
    for name, fn in (("contiguous", lambda t: t.t().contiguous()),
                     ("to_f32", lambda t: t.t().to(torch.float32))):
        ref = fn(xh)
        with flag_gems.use_gems():
            out = fn(xh)
        assert torch.equal(_bits(out), _bits(ref)), name


def test_src_specials_roundtrip():
    """NaN/inf/subnormals survive the transposed-source cast in both directions."""
    for sdt, ddt in ((F32, F16), (F16, F32), (F32, BF16), (F64, F32)):
        vals = [
            0.0, -0.0, 1.0, -1.0, 65504.0, 6.103515625e-05,
            5.960464477539063e-08, float("inf"), float("-inf"), float("nan"),
            3.4028234663852886e38, -1.1754943508222875e-38,
        ]
        t = torch.tensor(vals, dtype=sdt)
        src = t.repeat(192)[:2048].reshape(32, 64).t()
        dst = torch.empty(64, 32, dtype=ddt)
        ref = _ref(dst.shape, dst.stride(), ddt, src)
        with flag_gems.use_gems():
            dst.copy_(src)
        assert torch.equal(_bits(dst), _bits(ref)), (sdt, ddt)


def test_src_tail_shape_below_tile():
    """A source smaller than one tile still lands every element."""
    for shape in ((1, 4096), (4096, 1), (33, 33), (17, 1024)):
        src = torch.randn(*shape).t()
        dst = torch.empty(src.shape)
        ref = _ref(dst.shape, dst.stride(), dst.dtype, src)
        with flag_gems.use_gems():
            dst.copy_(src)
        assert torch.equal(_bits(dst), _bits(ref)), shape


def test_same_walk_flat_pair():
    """Identical stride patterns on both sides: one flat pass, no transpose."""
    base = torch.randn(512, 768, dtype=torch.float16)
    src = base.t()
    dst = torch.empty(512, 768, dtype=torch.float32).t()
    assert dst.stride() == src.stride()
    pair = sm_copy._fast_pair(dst, src)
    assert pair is not None and pair[0].stride() == (1,)
    with flag_gems.use_gems():
        dst.copy_(src)
    assert torch.equal(_bits(dst), _bits(base.t().to(torch.float32)))


def test_same_walk_flat_pair_4d():
    a = torch.randn(2, 32, 96, 64)
    p = a.permute(0, 2, 1, 3)
    dst = torch.empty(2, 32, 96, 64).permute(0, 2, 1, 3)
    assert dst.stride() == p.stride()
    with flag_gems.use_gems():
        dst.copy_(p)
    assert torch.equal(_bits(dst), _bits(p.contiguous()))


def test_same_walk_rejections():
    # different stride patterns are not a flat walk
    assert sm_copy._fast_pair(torch.empty(256, 256).t(), torch.randn(256, 256)) is None
    # gapped layouts are not dense
    assert sm_copy._fast_pair(torch.empty(256, 512)[:, ::2], torch.randn(256, 256)) is None


def test_to_copy_noncontig_sources():
    """to() out of a transposed or permuted source, against native bits."""
    x = torch.randn(256, 512)
    xh = x.to(torch.float16)
    cases = [
        (xh.t(), torch.float32),
        (xh.t(), torch.float64),
        (x.t(), torch.float16),
        (x.t(), torch.float64),
        (x[:, ::2], torch.float16),
        (torch.randn(2, 32, 96, 64).permute(0, 2, 1, 3), torch.float32),
        (torch.randn(2, 32, 96, 64)[:, 3:19], torch.float16),
    ]
    for src, dt in cases:
        ref = src.to(dt)
        with flag_gems.use_gems():
            out = src.to(dt)
        assert out.stride() == ref.stride(), (src.shape, dt)
        assert torch.equal(_bits(out), _bits(ref)), (src.shape, src.stride(), dt)


def test_to_copy_fallbacks():
    """Everything the fast path does not own keeps the generic behaviour."""
    x = torch.randn(64, 96)
    # same dtype through to() hands back the same tensor (no copy at all)
    assert x.to(torch.float32) is x
    # complex goes through the generic fallback
    c = torch.randn(32, 32, dtype=torch.complex64)
    ref = c.to(torch.complex128)
    with flag_gems.use_gems():
        out = c.to(torch.complex128)
    assert out.dtype is torch.complex128
    assert torch.equal(
        out.view(torch.float64), ref.view(torch.float64)
    )
    # dtype None keeps the tensor
    with flag_gems.use_gems():
        assert x.to(dtype=None).data_ptr() == x.data_ptr()


def test_src_to_copy_dtype_matrix():
    """to() out of a transposed source against native, bit for bit."""
    x = torch.randn(256, 512)
    for sdt, ddt in [(F32, F16), (F32, BF16), (F32, F64), (F16, F32), (F16, BF16),
                     (BF16, F32), (F16, F64)]:
        xt = x.to(sdt)
        ref = xt.t().to(ddt)
        with flag_gems.use_gems():
            out = xt.t().to(ddt)
        assert torch.equal(_bits(out), _bits(ref)), (sdt, ddt)


def test_t2d_launch_gates():
    """wave231 picks the row kernel only for a tall 4-byte source, folds a slab
    block only when the slab is big enough, and widens the tile only when both
    sides are large."""
    ok = sm_copy._t2d_rows_ok
    assert ok(512, 2048) and ok(512, 4096) and ok(128, 2048) and ok(117, 3001)
    assert not ok(2048, 2048)      # square: the tile kernel wins
    assert not ok(2048, 1024)      # wide source, short destination rows
    assert not ok(4096, 128)
    assert not ok(32, 8192)        # too few destination rows to fill the cores
    assert not ok(256, 512)        # n < 4m
    assert not ok(128, 512)        # below the 256 Ki element floor
    fold = sm_copy._t2d_fold
    assert fold(1, 2048, 2048)
    assert fold(2, 2048, 2048) and fold(2, 512, 512) and fold(3, 512, 2048)
    assert fold(6, 1024, 1024)
    assert not fold(4, 512, 256) and not fold(8, 512, 256)
    assert not fold(16, 256, 256) and not fold(4, 1024, 512)
    assert sm_copy._t2d_tile(2048, 2048, 4) == (512, 64)
    assert sm_copy._t2d_tile(2048, 2048, 8) == (256, 32)
    assert sm_copy._t2d_tile(128, 4096, 4) == (128, 32)
    # wave232: the 8192-element tile for 2-byte elements, m <= 384 only
    assert sm_copy._t2d_tile(256, 8192, 2) == (128, 64)
    assert sm_copy._t2d_tile(256, 4096, 2) == (128, 64)
    assert sm_copy._t2d_tile(128, 8192, 2) == (64, 128)
    assert sm_copy._t2d_tile(64, 16384, 2) == (32, 256)
    assert sm_copy._t2d_tile(384, 8192, 2) == (128, 64)
    assert sm_copy._t2d_tile(200, 3000, 2) == (128, 64)
    assert sm_copy._t2d_tile(255, 1025, 2) == (128, 64)
    assert sm_copy._t2d_tile(512, 8192, 2) == (256, 32)   # past the cliff
    assert sm_copy._t2d_tile(2048, 2048, 2) == (512, 64)  # wide 16-bit kept
    assert sm_copy._t2d_tile(256, 8192, 4) == (256, 32)   # f32 untouched
    assert sm_copy._t2d_tile(256, 8192, 8) == (256, 32)
    # unfolded slabbed launches keep the old 16-bit tile (4x256x2048 loses)
    assert sm_copy._t2d_tile(256, 2048, 2, False) == (256, 32)
    assert sm_copy._t2d_tile(256, 2048, 2, True) == (128, 64)
    # a cast changes the store width, so 16-bit sources feeding wider stores
    # keep the old tile (f32 -> f16 256x8192 would lose 4.1 -> 20.7 ms)
    assert sm_copy._t2d_tile(256, 8192, 2, True, 4) == (256, 32)
    assert sm_copy._t2d_tile(256, 8192, 4, True, 2) == (256, 32)
    assert sm_copy._t2d_tile(256, 8192, 2, True, 2) == (128, 64)
    # wave233: past 384 the tile's source rows share L1 sets, so TN is capped
    # at 512 // gcd(m/32, 256) (L1d is 4-way, 256 sets, 64 B lines)
    assert sm_copy._t2d_tile(400, 8192, 2) == (256, 64)
    assert sm_copy._t2d_tile(640, 8192, 2) == (256, 64)
    assert sm_copy._t2d_tile(896, 8192, 2) == (256, 64)
    assert sm_copy._t2d_tile(1024, 8192, 2) == (512, 16)   # 32 lines apart
    assert sm_copy._t2d_tile(1024, 512, 2) == (512, 16)    # small n follows
    assert sm_copy._t2d_tile(1536, 8192, 2) == (256, 32)   # 48 lines apart
    assert sm_copy._t2d_tile(1792, 8192, 2) == (256, 64)   # measured edge
    assert sm_copy._t2d_tile(2048, 8192, 2) == (512, 64)   # the wall
    # unfolded slabbed launches and casts keep the old tile there too
    assert sm_copy._t2d_tile(1024, 8192, 2, False) == (512, 64)
    assert sm_copy._t2d_tile(1024, 8192, 2, True, 4) == (512, 64)
    assert sm_copy._t2d_tile(1024, 8192, 4, True, 2) == (512, 64)
    # wave234: the rows route's BN follows the L1 set stride of the source
    # rows; at g = gcd(m*4/64, 256) >= 64 the (32, 256) launch collapses
    assert sm_copy._t2d_rows_cfg(128, 4) == (32, 256)
    assert sm_copy._t2d_rows_cfg(512, 4) == (32, 256)
    # wave239: g >= 16 and m >= 768 also take BM = m/4 (BN 64 at g = 16/128,
    # 128 at g = 32/64); m = 256/512 keep the old launch
    assert sm_copy._t2d_rows_cfg(256, 4) == (32, 256)
    assert sm_copy._t2d_rows_cfg(768, 4) == (192, 32)    # 48 lines apart, g = 16
    assert sm_copy._t2d_rows_cfg(1024, 4) == (256, 128)   # 64 lines apart
    assert sm_copy._t2d_rows_cfg(1280, 4) == (320, 32)
    assert sm_copy._t2d_rows_cfg(1536, 4) == (384, 128)
    assert sm_copy._t2d_rows_cfg(1792, 4) == (448, 32)
    assert sm_copy._t2d_rows_cfg(2048, 4) == (512, 64)    # 128 lines apart
    # wave236: g = 8 takes BN = 64 and four equal row blocks (BM = m/4);
    # m = 128 keeps the old launch, and the gate is open past m = 1024
    assert sm_copy._t2d_rows_cfg(128, 4) == (32, 256)
    assert sm_copy._t2d_rows_cfg(384, 4) == (96, 64)
    assert sm_copy._t2d_rows_cfg(640, 4) == (160, 64)
    assert sm_copy._t2d_rows_cfg(896, 4) == (224, 64)
    assert sm_copy._t2d_rows_cfg(1152, 4) == (288, 64)
    assert sm_copy._t2d_rows_cfg(1408, 4) == (352, 64)
    assert sm_copy._t2d_rows_cfg(1664, 4) == (416, 64)
    assert sm_copy._t2d_rows_cfg(1920, 4) == (480, 64)
    # wave261: g >= 32 with m <= 2048 (1024/1536/2048) goes back to the tile
    assert not ok(1024, 8192) and not ok(2048, 8192) and not ok(1536, 6144)
    assert ok(1152, 4608) and ok(1408, 5632) and ok(1664, 8192)
    assert ok(1920, 8192)
    assert not ok(4096, 16384)    # past the measured edge
    assert ok(1152, 4607)         # wave260: n >= 768 below 4m takes rows
    # wave246: f32 g <= 4 takes m/4 x 128 below and above m = 1024, and the
    # gate reaches 4096 for g <= 4 and g = 8
    assert sm_copy._t2d_rows_cfg(192, 4) == (48, 128)
    assert sm_copy._t2d_rows_cfg(320, 4) == (80, 128)
    assert sm_copy._t2d_rows_cfg(960, 4) == (240, 128)
    assert sm_copy._t2d_rows_cfg(1088, 4) == (272, 128)
    assert sm_copy._t2d_rows_cfg(2112, 4) == (528, 128)
    assert sm_copy._t2d_rows_cfg(4032, 4) == (1008, 128)
    assert sm_copy._t2d_rows_cfg(2176, 4) == (544, 64)
    assert sm_copy._t2d_rows_cfg(3968, 4) == (992, 64)
    assert ok(1088, 8192) and ok(1216, 5120) and ok(1600, 6656)
    assert ok(2112, 9216) and ok(2752, 11776) and ok(4032, 16384)
    assert ok(2176, 8704) and ok(2688, 10752) and ok(3968, 16384)
    assert not ok(2560, 10240)    # g = 32 above 2048 keeps the tile
    assert ok(4224, 16896)        # wave277: g = 8 past 4m below 20480
    assert ok(1088, 4351)        # wave260: n >= 768 below 4m takes rows
    # wave256: f32 g = 16 above m = 2048 takes rows on the n % 512 != 0
    # 512x64 slow stride class (through m = 7936; m <= 2816 capped at
    # n <= 14336) and on n % 512 == 0 for 4352 <= m <= 6400 only; cfg is
    # m/4 x 32 through m = 2816 and m/8 x 32 above
    assert ok(2304, 9248) and ok(2304, 14080) and ok(2816, 11296)
    assert ok(2816, 13056) and ok(3328, 13344) and ok(3840, 15392)
    assert ok(4352, 17408) and ok(4352, 17440) and ok(4864, 19456)
    assert ok(5376, 21504) and ok(5888, 23552) and ok(6400, 25600)
    assert ok(6912, 27680) and ok(7424, 29728) and ok(7936, 31776)
    assert ok(2304, 9217) and ok(4352, 17424)
    assert not ok(2304, 9216) and not ok(2816, 11264)
    assert not ok(3328, 13312) and not ok(3840, 15360)
    assert not ok(2304, 14368) and not ok(2816, 14592)
    assert not ok(6912, 27648) and not ok(7424, 29696)
    assert not ok(7936, 31744)
    assert ok(4352, 17407)      # wave262: n = 4m - 1 below 4m takes rows
    # wave257: the g = 16 rows gate runs to m = 16384 (measured to
    # 16128); above 8192 both aligned and non-aligned n take rows
    assert ok(8448, 33792) and ok(8448, 33824) and ok(8960, 35840)
    assert ok(8960, 35872) and ok(9472, 37888) and ok(10496, 42016)
    assert ok(12032, 48160) and ok(14080, 56352) and ok(16128, 64512)
    assert ok(16128, 64544)
    assert not ok(22528, 90112)     # past the 20480 cap
    assert ok(16128, 64511)      # wave263: 1.04G elements, cliff band
    # wave258: the m >= 8192 tile cliff opens every f32 g >= 32 class on
    # the shipped cfg; g = 256 keeps non-aligned n through 12288 only
    # (16384 aligned 1.18, non-aligned 0.88), cap shared at 16384
    assert ok(8192, 32768) and ok(8192, 32800)
    assert ok(8704, 34816) and ok(8704, 34848)
    assert ok(9216, 36864) and ok(9216, 36896)
    assert ok(9728, 38912) and ok(9728, 38944)
    assert ok(10240, 40960) and ok(10240, 40992)
    assert ok(11264, 45056) and ok(11264, 45088)
    assert ok(12288, 49152) and ok(12288, 49184)
    assert ok(13312, 53248) and ok(13312, 53280)
    assert ok(14336, 57344) and ok(14336, 57376)
    assert ok(15872, 63488) and ok(15872, 63520)
    assert ok(16384, 65536) and not ok(16384, 65568)
    # wave259: shared cap rises to 20480 (measured through 20480);
    # g = 16/32 keep 1.20-1.41x, g = 64 1.10x, g = 128 1.05-1.08x,
    # g = 256 1.06-1.07x; g = 256 non-aligned n still misses at 16384
    # (0.85) and joins at 20480
    assert ok(16640, 66560) and ok(16640, 66592)
    assert ok(16896, 67616) and ok(17408, 69664) and ok(17920, 71712)
    assert ok(18432, 73760) and ok(18944, 75808) and ok(19456, 77856)
    assert ok(19968, 79904) and ok(20224, 80928)
    assert ok(20480, 81920) and ok(20480, 81952) and ok(20480, 81984)
    assert not ok(16384, 65568)     # g = 256 non-aligned below 20480
    assert not ok(22528, 90112)     # past the 20480 cap
    assert ok(20480, 13107)         # wave266: pad over 2^28 - 16K
    # wave260: f32 g <= 4 and g = 8 take rows from n = 768 even below the old
    # n >= 4m rule; m % 4 != 0 cfg uses ceil(m/4) / ceil(m/8); n < 768 stays
    # tile.  wave261 adds g = 16 below 4m (n >= 768) and m = 512 from
    # n = 768, and returns g >= 32 with m <= 2048 to the tile
    assert ok(1040, 1040) and ok(1088, 768) and ok(1088, 4351)
    assert ok(528, 768) and ok(576, 1024) and ok(1600, 1536)
    assert ok(3008, 768) and ok(4032, 8064) and ok(1984, 7935)
    assert ok(1152, 4607) and ok(1408, 2816) and ok(2176, 768)
    assert ok(3968, 1536)
    assert not ok(1040, 767) and not ok(3008, 512) and not ok(4032, 512)
    assert ok(2304, 2304) and not ok(2560, 2560)
    assert ok(4224, 1024) and not ok(4097, 1024) and not ok(4224, 512)
    # wave261: f32 g = 16 below 4m (n >= 768), m = 512 (g = 32) from n = 768,
    # and the legacy m <= 2048 gate returns g >= 32 to the tile
    assert ok(768, 768) and ok(768, 2304) and ok(1280, 768)
    assert ok(1280, 1280) and ok(1792, 1792) and ok(2304, 768)
    assert ok(2304, 2304) and ok(2816, 2816) and ok(3328, 3328)
    assert ok(3840, 3840) and ok(3840, 11520) and ok(2304, 9215)
    assert ok(512, 768) and ok(512, 2047)
    assert not ok(2304, 512) and not ok(3840, 512) and not ok(512, 512)
    assert not ok(1024, 4096) and not ok(1024, 8192)
    assert not ok(1536, 6144) and not ok(1536, 8192)
    assert not ok(2048, 8192) and not ok(2048, 16384)
    assert not ok(2560, 2560)
    # wave262: f32 g = 16 with 4096 < m <= 8192 (4352..7936) takes rows from
    # n = 768 below 4m; n = 512 stays tile, aligned n >= 4m for 6912..7936
    # stays tile and the high band (8448+) below 4m is not opened
    assert ok(4352, 768) and ok(4352, 4352) and ok(4352, 17407)
    assert ok(4864, 1024) and ok(5376, 2048) and ok(5888, 5888)
    assert ok(6400, 3072) and ok(6912, 768) and ok(7424, 1024)
    assert ok(7936, 2048) and ok(7936, 29760) and ok(7424, 27840)
    assert ok(6912, 27647)
    assert not ok(4352, 512) and not ok(5888, 512) and not ok(7936, 512)
    assert not ok(7936, 31743) and not ok(7424, 29695) and not ok(7424, 28953)
    assert not ok(6912, 27648) and not ok(7424, 29696)
    assert not ok(7936, 31744)
    assert not ok(8448, 768) and not ok(8448, 8448) and not ok(11008, 2048)
    # wave263: the tile cliff is a total-size threshold (2^28 elements =
    # 1 GiB f32), not n >= 4m: above it rows wins in the high band below
    # 4m and for the m < 8192 shapes whose n crosses it; g = 256 is out
    assert ok(8704, 30976) and ok(8704, 34815) and ok(10240, 30720)
    assert ok(11264, 24064) and ok(14336, 19456) and ok(18432, 15075)
    assert ok(16640, 16643) and ok(18176, 15280) and ok(19200, 14493)
    assert ok(17920, 15491) and ok(19968, 13955) and ok(18432, 15075)
    assert ok(3584, 75008) and ok(3072, 87424) and ok(2560, 104960)
    assert ok(2048, 131136) and ok(1536, 174848)
    assert ok(6912, 65536) and ok(7936, 40960) and ok(8448, 32768)
    assert ok(16640, 66559)
    assert ok(8704, 30840) and not ok(11264, 23552)
    assert ok(14336, 18724) and not ok(8192, 32767)
    assert not ok(7680, 30752) and not ok(6656, 26656)
    assert not ok(16384, 32769) and ok(16384, 16384)
    assert not ok(22528, 90112)
    # wave264: g = 256 joins the 2^28 cliff band for m = 4096/12288/20480
    # only; m = 16384 rows reads 6.6-8.7 ns/elem and stays tile, and
    # m = 8192 below 4m stays tile
    assert ok(4096, 65536) and ok(4096, 65537) and ok(4096, 98304)
    assert ok(12288, 21846) and ok(12288, 49151) and ok(12288, 49152)
    assert ok(20480, 13108) and ok(20480, 81919) and ok(20480, 81920)
    assert ok(4096, 65535) and not ok(4096, 49152)
    assert ok(12288, 21845) and not ok(16384, 16385)
    assert ok(16384, 32768) and not ok(8192, 32767)
    # wave265: the cliff band runs past the 20480 cap to m = 32512 for
    # g = 16/32/64/128 and g = 256 at 24576/28672; m = 32768 (128 KiB
    # rows) and the below-2^28 neighbours stay tile, as does n >= 4m
    # (wave275 opens 32768 on rows with BN = 8, see below)
    assert ok(20736, 12946) and ok(28928, 9280) and ok(32512, 8257)
    assert ok(20992, 12788) and ok(32256, 8323) and ok(21504, 12484)
    assert ok(29696, 9040) and ok(22528, 11916) and ok(30720, 8739)
    assert ok(24576, 10923) and ok(28672, 9363)
    assert ok(21504, 12483) and ok(24576, 10922)
    assert ok(32768, 8192) and ok(32768, 8191)   # wave275: BN = 8 wins
    assert not ok(22528, 90112)
    # wave266: the cliff is the tile route's padded scratch buffer;
    # pad >= 2^28 - 16384 adds the pad-over band below 2^28, while
    # pad-under neighbours (1536x172928, 3584x74496) stay tile
    assert ok(4096, 65535) and ok(4096, 65280)
    assert ok(1536, 174760) and ok(3584, 74896) and ok(3072, 87380)
    assert ok(2560, 104856) and ok(2048, 131070) and ok(2048, 130048)
    assert ok(8704, 30840) and ok(11264, 23831) and ok(14336, 18724)
    assert ok(32512, 8256) and ok(32256, 8320)
    assert not ok(4096, 65000) and not ok(1536, 172928)
    assert not ok(3584, 74496) and not ok(4608, 57984)
    assert not ok(32256, 8192) and not ok(11264, 23552)
    assert not ok(32768, 6000) and not ok(16384, 16385)
    # wave267: the pad cliff sits at 1 GiB - 128 KiB of scratch bytes
    # (2^28 - 32768 f32 elements): 4608x58048 and 3584x74560 join
    # rows, pad-under 2560x104192 / 2304x104192 stay tile
    assert ok(4608, 58048) and ok(3584, 74560) and ok(4352, 58048)
    assert not ok(2560, 104192) and not ok(2304, 104192)
    assert not ok(4608, 57984) and not ok(3584, 74496)
    # wave268: the g = 16 class above the 20480 cap runs rows for all
    # n >= 768, not only past the pad cliff: 32512x8000 2.12x,
    # 20736x8000 1.19x, 30464x6000 1.19x, n >= 4m 20736x82944 1.34x;
    # g = 64 / 32 below the cliff, n < 768 and m = 32768 stay tile
    assert ok(32512, 768) and ok(32512, 8000) and ok(32512, 8192)
    assert ok(20736, 8000) and ok(21760, 8000) and ok(28928, 7000)
    assert ok(30464, 6000) and ok(31488, 8000)
    assert ok(20736, 82944) and ok(20736, 83000)
    assert not ok(32512, 512) and not ok(20736, 512)
    assert not ok(21504, 8000) and not ok(31744, 6000)
    assert not ok(32256, 5000) and not ok(32768, 6000)
    # wave269: the g = 16 band above 20480 runs to m = 40960 (measured
    # through 40704; 41216 stays tile), and the n >= 4m band opens
    # g = 8/32/64 (20992x83968 1.18x, 20992x85000 1.22x, 21504x86016
    # 1.09x, 20608x82432 1.10x); g = 128 (22528x90112) stays tile
    assert ok(33024, 768) and ok(33024, 8000) and ok(33024, 8192)
    assert ok(33536, 8000) and ok(34560, 6000) and ok(40704, 3000)
    assert ok(40704, 4096)
    # wave270: the g = 16 band keeps running on rows past 40960 through
    # m = 131072 (measured through 130816, 1.19-4.04x)
    assert ok(41216, 3000) and ok(41216, 768) and ok(41728, 3000)
    assert ok(48384, 4000) and ok(65280, 2000) and ok(65280, 8000)
    assert ok(98048, 2000) and ok(130816, 1024) and ok(130816, 2000)
    # wave271: the g = 16 band continues past 131072 through m = 524544
    assert ok(131328, 1024) and ok(131328, 768) and ok(131328, 2000)
    assert ok(131840, 2000) and ok(164096, 2000) and ok(196864, 1024)
    assert ok(261376, 2000) and ok(261888, 768) and ok(262912, 1024)
    assert ok(327424, 1024) and ok(393472, 1024) and ok(524032, 768)
    assert ok(524544, 1024)
    # wave272: exact 1 MiB source row strides (g = 256, m % 2^18 == 0) join
    # rows in the above-20480 band; n = 512/767 stay tile
    assert ok(262144, 768) and ok(262144, 1024) and ok(262144, 2000)
    assert ok(524288, 768) and ok(524288, 1024)
    assert not ok(262144, 512) and not ok(262144, 767)
    assert not ok(524288, 512)
    # wave273: both bands run through m = 1048576 (2^20); 525056 opens,
    # 786432 (exact 3 MiB) opens
    assert ok(525056, 1024) and ok(525056, 768)
    assert ok(786432, 1024) and ok(1048576, 768) and ok(1048576, 1024)
    assert not ok(1048576, 512)
    # wave274: both bands run through m = 2097152 (2^21); 1048832 opens,
    # 1572864 (exact 6 MiB) and 2097152 (exact 8 MiB) open; m past 2^21
    # and n < 768 stay tile
    assert ok(1048832, 768) and ok(1048832, 1024) and ok(1049344, 768)
    assert ok(1052416, 768) and ok(1310720, 768) and ok(1572864, 768)
    assert ok(1572864, 1024) and ok(2097152, 768)
    assert not ok(2097152, 512) and not ok(2097408, 768)
    assert not ok(2359296, 768)
    # wave275: the 2^28 cliff band above 32512 opens g = 32/64/128/256
    # (rows 2.4-4.8 ns/elem against the tile 3.8-9.2); below the cliff
    # (33792x7936, 254464x1024) and n < 768 stay tile
    assert ok(32768, 8192) and ok(32768, 8191) and ok(49152, 5462)
    assert ok(65536, 4096) and ok(131072, 2048) and ok(516608, 1024)
    assert ok(516608, 768) and ok(520192, 1024) and ok(517632, 1024)
    assert ok(517120, 1024) and ok(518144, 1024) and ok(516096, 1024)
    assert not ok(516608, 512) and not ok(254464, 1024)
    assert not ok(33792, 7936)
    # wave276: the g = 8 class above 4096 opens rows for n >= 768 below 4m
    # (BN 16 under n = 12288, BN 64 above; BN 8 on the 512 KiB-multiple
    # stride window above 2^17).  n = 512 stays tile; the n >= 4m part
    # opens below 20480 in wave277.
    assert ok(4224, 1024) and ok(4992, 1024) and ok(8320, 1024)
    assert ok(16512, 1024) and ok(24704, 1024) and ok(32896, 1024)
    assert ok(65664, 1024) and ok(8320, 4096) and ok(32896, 4096)
    assert ok(8320, 8192) and ok(32896, 8192) and ok(32640, 8320)
    assert ok(32896, 10240) and ok(32896, 11264) and ok(32896, 12288)
    assert ok(32896, 16384) and ok(4224, 16384) and ok(8320, 16384)
    assert ok(131200, 1024) and ok(130944, 1024) and ok(262016, 1024)
    assert ok(262272, 1024) and ok(393344, 1024) and ok(262528, 1024)
    assert not ok(4224, 512) and not ok(32896, 512)
    # wave277: below the 20480 cap the g = 8 class also opens past 4m
    # (rows m/4 x 64 2.33-2.39 against the tile 2.47-2.70); 20864+ is the
    # wave269 band, 32896 past 4m stays tile
    assert ok(4224, 4 * 4224) and ok(8320, 4 * 8320)
    assert ok(4224, 32768) and ok(8320, 33280) and ok(8320, 65536)
    assert ok(12416, 49664) and ok(16512, 66048) and ok(20096, 80384)
    assert ok(20864, 4 * 20864) and not ok(32896, 4 * 32896)
    assert ok(20992, 83968) and ok(20992, 85000) and ok(21504, 86016)
    assert ok(20608, 82432) and ok(20864, 83456)
    assert not ok(22528, 90112)
    assert ok(20608, 8000) and not ok(21504, 8000)
    assert sm_copy._T2D_ROWS32_PAD_CLIFF == (1 << 28) - (1 << 15)
    assert sm_copy._t2d_rows_cfg(20736, 4) == (5184, 16)
    assert sm_copy._t2d_rows_cfg(20992, 4) == (5248, 128)
    assert sm_copy._t2d_rows_cfg(22528, 4) == (5632, 64)
    assert sm_copy._t2d_rows_cfg(24576, 4) == (6144, 64)
    assert sm_copy._t2d_rows_cfg(28672, 4) == (7168, 64)
    assert sm_copy._t2d_rows_cfg(32512, 4) == (8128, 16)
    # wave272: above-20480 g = 16 takes m/4 x 16, BN = 8 within 1 KiB of a
    # 1 MiB stride; g = 256 exact 1 MiB strides take m/4 x 8
    assert sm_copy._t2d_rows_cfg(261376, 4) == (65344, 16)
    assert sm_copy._t2d_rows_cfg(131328, 4) == (32832, 16)
    assert sm_copy._t2d_rows_cfg(261888, 4) == (32736, 8)
    assert sm_copy._t2d_rows_cfg(262400, 4) == (32800, 8)
    assert sm_copy._t2d_rows_cfg(524032, 4) == (65504, 8)
    assert sm_copy._t2d_rows_cfg(524544, 4) == (65568, 8)
    assert sm_copy._t2d_rows_cfg(262144, 4) == (65536, 8)
    assert sm_copy._t2d_rows_cfg(524288, 4) == (131072, 8)
    # wave273: cap 2^20; g = 16 regular and +-1 KiB bad stride, g = 256 exact
    assert sm_copy._t2d_rows_cfg(525056, 4) == (131264, 16)
    assert sm_copy._t2d_rows_cfg(1047808, 4) == (261952, 16)
    assert sm_copy._t2d_rows_cfg(786176, 4) == (98272, 8)
    assert sm_copy._t2d_rows_cfg(786432, 4) == (196608, 8)
    assert sm_copy._t2d_rows_cfg(1048320, 4) == (131040, 8)
    assert sm_copy._t2d_rows_cfg(1048576, 4) == (262144, 8)
    # wave274: cap 2^21; g = 16 bad and regular stride, g = 256 exact
    assert sm_copy._t2d_rows_cfg(1048832, 4) == (131104, 8)
    assert sm_copy._t2d_rows_cfg(1049344, 4) == (262336, 16)
    assert sm_copy._t2d_rows_cfg(1052416, 4) == (263104, 16)
    assert sm_copy._t2d_rows_cfg(1310720, 4) == (327680, 8)
    assert sm_copy._t2d_rows_cfg(1572864, 4) == (393216, 8)
    assert sm_copy._t2d_rows_cfg(2097152, 4) == (524288, 8)
    # wave275: cliff band above 32512 takes m/4 x 16 at g = 32, m/4 x 8
    # at g = 64/128/256
    assert sm_copy._t2d_rows_cfg(516608, 4) == (129152, 16)
    assert sm_copy._t2d_rows_cfg(520192, 4) == (130048, 8)
    assert sm_copy._t2d_rows_cfg(517120, 4) == (129280, 8)
    assert sm_copy._t2d_rows_cfg(518144, 4) == (129536, 8)
    assert sm_copy._t2d_rows_cfg(516096, 4) == (129024, 8)
    # wave276: g = 8 above 4096: BN 16 under n = 12288, BN 64 above,
    # BN 8 on the 512 KiB-multiple stride window above 2^17
    assert sm_copy._t2d_rows_cfg(4224, 4, 4, 1024) == (1056, 16)
    assert sm_copy._t2d_rows_cfg(4992, 4, 4, 1024) == (1248, 16)
    assert sm_copy._t2d_rows_cfg(8320, 4, 4, 4096) == (2080, 16)
    assert sm_copy._t2d_rows_cfg(32896, 4, 4, 8192) == (8224, 16)
    assert sm_copy._t2d_rows_cfg(32896, 4, 4, 11264) == (8224, 16)
    assert sm_copy._t2d_rows_cfg(32896, 4, 4, 12288) == (8224, 64)
    assert sm_copy._t2d_rows_cfg(32896, 4, 4, 16384) == (8224, 64)
    assert sm_copy._t2d_rows_cfg(4224, 4, 4, 16384) == (1056, 64)
    assert sm_copy._t2d_rows_cfg(131200, 4, 4, 1024) == (32800, 8)
    assert sm_copy._t2d_rows_cfg(130944, 4, 4, 1024) == (32736, 16)
    assert sm_copy._t2d_rows_cfg(262016, 4, 4, 1024) == (65504, 8)
    assert sm_copy._t2d_rows_cfg(262272, 4, 4, 1024) == (65568, 8)
    assert sm_copy._t2d_rows_cfg(393344, 4, 4, 1024) == (98336, 8)
    assert sm_copy._t2d_rows_cfg(262528, 4, 4, 1024) == (65632, 16)
    # wave277: past-4m g = 8 below 20480 keeps m/4 x 64 (n >= 4m > 12288)
    assert sm_copy._t2d_rows_cfg(4224, 4, 4, 16896) == (1056, 64)
    assert sm_copy._t2d_rows_cfg(4224, 4, 4, 32768) == (1056, 64)
    assert sm_copy._t2d_rows_cfg(8320, 4, 4, 33280) == (2080, 64)
    assert sm_copy._t2d_rows_cfg(8320, 4, 4, 65536) == (2080, 64)
    assert sm_copy._t2d_rows_cfg(12416, 4, 4, 49664) == (3104, 64)
    assert sm_copy._t2d_rows_cfg(16512, 4, 4, 66048) == (4128, 64)
    assert sm_copy._t2d_rows_cfg(20096, 4, 4, 80384) == (5024, 64)
    assert sm_copy._t2d_rows_cfg(32896, 4) == (8224, 64)
    assert sm_copy._t2d_rows_cfg(32768, 4) == (8192, 8)
    assert sm_copy._t2d_rows_cfg(512, 4) == (32, 256)
    assert sm_copy._t2d_rows_cfg(4096, 4) == (1024, 64)
    assert sm_copy._t2d_rows_cfg(12288, 4) == (3072, 64)
    assert sm_copy._t2d_rows_cfg(16384, 4) == (4096, 32)
    assert sm_copy._t2d_rows_cfg(768, 4) == (192, 32)
    assert sm_copy._t2d_rows_cfg(2304, 4) == (576, 32)
    assert sm_copy._t2d_rows_cfg(3328, 4) == (416, 32)
    assert sm_copy._t2d_rows_cfg(1001, 4) == (251, 128)
    assert sm_copy._t2d_rows_cfg(1002, 4) == (251, 128)
    assert sm_copy._t2d_rows_cfg(1298, 4) == (325, 128)
    assert sm_copy._t2d_rows_cfg(1602, 4) == (401, 128)
    assert sm_copy._t2d_rows_cfg(397, 4) == (100, 64)
    assert sm_copy._t2d_rows_cfg(773, 4) == (194, 32)
    assert sm_copy._t2d_rows_cfg(16640, 4) == (2080, 32)
    assert sm_copy._t2d_rows_cfg(16896, 4) == (4224, 128)
    assert sm_copy._t2d_rows_cfg(17408, 4) == (4352, 128)
    assert sm_copy._t2d_rows_cfg(18432, 4) == (4608, 64)
    assert sm_copy._t2d_rows_cfg(20480, 4) == (5120, 64)
    # wave279: g = 256 at m = 16384 joins the cliff band on aligned n only;
    # m = 8192 switches to BN 32 while the other g = 256 m keep BN 64
    assert ok(16384, 16384) and ok(16384, 32768) and ok(16384, 65024)
    assert not ok(16384, 20000) and not ok(16384, 40000)
    assert not ok(16384, 16000) and not ok(16384, 15872)
    assert not ok(16384, 65025) and not ok(16384, 65568)
    assert sm_copy._t2d_rows_cfg(8192, 4) == (2048, 32)
    assert sm_copy._t2d_rows_cfg(16384, 4) == (4096, 32)
    assert sm_copy._t2d_rows_cfg(4096, 4) == (1024, 64)
    assert sm_copy._t2d_rows_cfg(12288, 4) == (3072, 64)
    assert sm_copy._t2d_rows_cfg(24576, 4) == (6144, 64)
    assert sm_copy._t2d_rows_cfg(28672, 4) == (7168, 64)
    assert sm_copy._t2d_rows_cfg(262144, 4) == (65536, 8)
    assert not ok(8192, 32767)      # n < 4m
    assert not ok(7680, 30720) and not ok(7680, 30752)
    assert not ok(6656, 26656)      # below the cliff
    assert sm_copy._t2d_rows_cfg(8704, 4) == (2176, 128)
    assert sm_copy._t2d_rows_cfg(9216, 4) == (2304, 128)
    assert sm_copy._t2d_rows_cfg(10240, 4) == (2560, 64)
    assert sm_copy._t2d_rows_cfg(12288, 4) == (3072, 64)
    assert sm_copy._t2d_rows_cfg(16384, 4) == (4096, 32)
    assert sm_copy._t2d_rows_cfg(8448, 4) == (1056, 32)
    assert sm_copy._t2d_rows_cfg(8960, 4) == (1120, 32)
    assert sm_copy._t2d_rows_cfg(16128, 4) == (2016, 32)
    assert sm_copy._t2d_rows_cfg(2304, 4) == (576, 32)
    assert sm_copy._t2d_rows_cfg(2816, 4) == (704, 32)
    assert sm_copy._t2d_rows_cfg(3328, 4) == (416, 32)
    assert sm_copy._t2d_rows_cfg(4352, 4) == (544, 32)
    assert sm_copy._t2d_rows_cfg(4864, 4) == (608, 32)
    assert sm_copy._t2d_rows_cfg(5376, 4) == (672, 32)
    assert sm_copy._t2d_rows_cfg(6400, 4) == (800, 32)
    assert sm_copy._t2d_rows_cfg(7936, 4) == (992, 32)
    # wave246 narrowing cast gate (f32 -> f16/bf16): g <= 4 in 96..1024 plus
    # the power-of-two m <= 512 classes; the rest keeps the cast tile
    cast_ok = sm_copy._t2d_rows32cast_ok
    assert cast_ok(96, 4096) and cast_ok(192, 4096) and cast_ok(320, 4096)
    assert cast_ok(448, 4096) and cast_ok(704, 4096) and cast_ok(960, 4096)
    assert cast_ok(128, 4096) and cast_ok(256, 4096) and cast_ok(512, 4096)
    assert cast_ok(1088, 8192) and cast_ok(1280, 8192) and cast_ok(1536, 8192)
    assert not cast_ok(384, 4096) and not cast_ok(640, 4096)
    assert not cast_ok(768, 4096) and not cast_ok(896, 4096)
    assert cast_ok(1024, 4096)
    assert not cast_ok(1152, 8192) and not cast_ok(2048, 8192)
    assert not cast_ok(320, 1024)    # n < 4m
    ccfg = sm_copy._t2d_rows_cfg
    assert ccfg(96, 4, 2) == (32, 256)
    assert ccfg(192, 4, 2) == (48, 128) and ccfg(960, 4, 2) == (240, 128)
    assert ccfg(1088, 4, 2) == (272, 128)
    assert ccfg(1280, 4, 2) == (320, 32) and ccfg(1536, 4, 2) == (384, 128)
    assert ccfg(128, 4, 2) == (32, 256) and ccfg(256, 4, 2) == (32, 256)
    assert ccfg(512, 4, 2) == (32, 256) and ccfg(1024, 4, 2) == (256, 128)
    assert ok(192, 4096, 4, 2) and ok(512, 4096, 4, 2) and ok(1024, 4096, 4, 2)
    assert ok(1088, 8192, 4, 2) and ok(1536, 8192, 4, 2)
    assert not ok(384, 4096, 4, 2) and not ok(2048, 8192, 4, 2)
    # wave248: narrowing casts above m = 2048 -- g <= 4 runs to 8192, g = 16
    # joins to 6400, g = 32/64 join to 8192; g = 8 and 2048 stay on the tile
    assert cast_ok(2080, 8320) and cast_ok(2336, 9344) and cast_ok(4032, 16128)
    assert cast_ok(4128, 16512) and cast_ok(8096, 32384)
    assert cast_ok(2304, 9216) and cast_ok(4864, 19456)
    assert cast_ok(6400, 25600) and cast_ok(6912, 27648)
    assert cast_ok(7424, 29696) and not cast_ok(7936, 31744)
    assert cast_ok(2560, 10240) and cast_ok(3584, 14336)
    assert cast_ok(3072, 12288) and cast_ok(5120, 20480)
    assert not cast_ok(2176, 8704) and not cast_ok(2944, 11776)
    assert not cast_ok(2048, 8192) and not cast_ok(4096, 16384)
    assert not cast_ok(8224, 32896)    # past the 8192 cap
    assert not cast_ok(2080, 8319)     # n < 4m
    assert sm_copy._t2d_rows_cfg(2080, 4, 2) == (520, 128)
    assert sm_copy._t2d_rows_cfg(2304, 4, 2) == (576, 32)
    assert sm_copy._t2d_rows_cfg(6400, 4, 2) == (1600, 32)
    assert sm_copy._t2d_rows_cfg(6912, 4, 2) == (864, 256)
    assert sm_copy._t2d_rows_cfg(7424, 4, 2) == (928, 256)
    assert sm_copy._t2d_rows_cfg(2560, 4, 2) == (640, 128)
    assert sm_copy._t2d_rows_cfg(3072, 4, 2) == (768, 128)
    # wave237: the padded-source route is 2-D, same-dtype f32 only, and opens
    # at g = gcd(m/16, 256) >= 16 on the 512x64 tile or g = 32 on 256x32
    pad_ok = sm_copy._t2d_pad_ok
    assert pad_ok(4096, 4096, 4, 4, True, 1, 512, 64)
    assert pad_ok(1024, 1024, 4, 4, True, 1, 512, 64)   # g = 64
    assert pad_ok(2304, 8192, 4, 4, True, 1, 512, 64)   # g = 16
    assert pad_ok(1280, 1024, 4, 4, True, 1, 512, 64)   # g = 16
    assert not pad_ok(1152, 2048, 4, 4, True, 1, 512, 64)  # g = 8
    assert not pad_ok(2176, 8704, 4, 4, True, 1, 512, 64)  # g = 8
    assert not pad_ok(1040, 2048, 4, 4, True, 1, 512, 64)  # g = 1
    assert not pad_ok(3001, 4096, 4, 4, True, 1, 512, 64)
    assert pad_ok(512, 1024, 4, 4, True, 1, 256, 32)    # g = 32
    assert not pad_ok(512, 640, 4, 4, True, 1, 256, 32)  # n < 768
    assert not pad_ok(768, 1024, 4, 4, True, 1, 256, 32)  # g = 16
    assert not pad_ok(512, 512, 4, 4, True, 1, 256, 16)   # narrow-n tile
    assert pad_ok(1024, 512, 4, 4, True, 1, 512, 64)      # 512-col corner
    assert not pad_ok(2048, 384, 4, 4, True, 1, 1024, 8)  # narrow-n tile
    assert pad_ok(1024, 1024, 4, 4, True, 2, 512, 64)   # wave238 slabbed
    assert not pad_ok(512, 1024, 4, 4, True, 2, 256, 32)  # slabbed 256x32 off
    assert not pad_ok(1024, 1024, 4, 4, False, 1, 512, 64)  # unfolded
    assert not pad_ok(1024, 1024, 4, 2, True, 1, 512, 64)  # cast
    assert not pad_ok(1024, 1024, 2, 2, True, 1, 512, 64)  # 16-bit n < 2048
    assert not pad_ok(1024, 1024, 8, 8, True, 1, 512, 64)  # f64
    # wave238: 16-bit gates -- m >= 2048 n >= 192, m = 1024 n >= 2048;
    # wave239: m = 1536 joins at n >= 2048, m = 512 at n >= 4096 (2-D, g_n >= 32)
    assert pad_ok(2048, 256, 2, 2, True, 1, 512, 64)
    assert pad_ok(2048, 8192, 2, 2, True, 1, 512, 64)
    assert not pad_ok(2048, 128, 2, 2, True, 1, 512, 64)   # n < 192
    assert pad_ok(1024, 2048, 2, 2, True, 1, 512, 16)
    assert not pad_ok(1024, 1792, 2, 2, True, 1, 512, 16)
    assert pad_ok(1536, 2048, 2, 2, True, 1, 256, 32)
    assert not pad_ok(1536, 1792, 2, 2, True, 1, 256, 32)
    assert pad_ok(512, 4096, 2, 2, True, 1, 256, 32)
    assert pad_ok(512, 8192, 2, 2, True, 1, 256, 32)
    assert not pad_ok(512, 1024, 2, 2, True, 1, 256, 32)
    assert not pad_ok(512, 2048, 2, 2, True, 1, 256, 32)   # n < 4096
    assert not pad_ok(512, 4608, 2, 2, True, 1, 256, 32)   # g_n = 16
    assert not pad_ok(768, 8192, 2, 2, True, 1, 256, 64)   # g = 8
    assert not pad_ok(2304, 8192, 2, 2, True, 1, 512, 64)  # g = 8
    assert pad_ok(1024, 2048, 2, 2, True, 2, 512, 16)      # slabbed
    assert pad_ok(2048, 512, 2, 2, True, 2, 512, 64)       # slabbed
    assert pad_ok(1536, 4096, 2, 2, True, 2, 256, 32)      # slabbed 1536
    assert not pad_ok(512, 2048, 2, 2, True, 2, 256, 32)   # slabbed m=512
    assert not pad_ok(512, 4096, 2, 2, True, 2, 256, 32)
    assert not pad_ok(2048, 512, 2, 2, False, 2, 512, 64)  # unfolded
    assert sm_copy._t2d_pad_tile(2048, 512, 2) == (512, 64)
    assert sm_copy._t2d_pad_tile(1024, 2048, 2) == (128, 256)
    assert sm_copy._t2d_pad_tile(2048, 2560, 2) == (512, 64)   # g_n = 16
    assert sm_copy._t2d_pad_tile(1536, 2048, 2) == (128, 256)
    assert sm_copy._t2d_pad_tile(512, 4096, 2) == (128, 256)
    # wave241: f32 padded route takes 256x128 when the destination row stride
    # is a multiple of 2 KB (n % 512 == 0, n >= 1024); otherwise the plain
    # path's tile
    assert sm_copy._t2d_pad_tile(2048, 512, 4) is None
    assert sm_copy._t2d_pad_tile(1024, 513, 4) is None
    assert sm_copy._t2d_pad_tile(1024, 1152, 4) is None      # 128 x 9
    assert sm_copy._t2d_pad_tile(1024, 1280, 4) is None      # 128 x 10
    assert sm_copy._t2d_pad_tile(512, 768, 4) is None        # n < 1024
    assert sm_copy._t2d_pad_tile(1024, 1024, 4) == (256, 128)
    assert sm_copy._t2d_pad_tile(512, 1024, 4) == (256, 128)
    assert sm_copy._t2d_pad_tile(1536, 1536, 4) == (256, 128)
    assert sm_copy._t2d_pad_tile(2048, 1024, 4) == (256, 128)
    assert sm_copy._t2d_pad_tile(4096, 8192, 4) == (256, 128)
    # wave244/245: 16-bit rows gate -- m multiple of 32 in [96, 8192], g <= 4
    # (g <= 2 below m = 384); casts to f32 join with the same g rule and m = 1024
    r16 = sm_copy._t2d_rows16_ok
    assert r16(96, 4096) and r16(160, 4096) and r16(192, 4096)
    assert r16(224, 4096) and r16(288, 4096) and r16(320, 4096)
    assert r16(352, 4096)
    assert r16(384, 4096) and r16(416, 4096) and r16(448, 4096)
    assert r16(480, 4096) and r16(544, 4096) and r16(608, 4096)
    assert r16(640, 4096) and r16(896, 4096) and r16(1056, 4096)
    assert r16(1152, 4096) and r16(1408, 4096) and r16(1920, 4096)
    assert r16(2176, 4096) and r16(2336, 4096) and r16(6176, 4096)
    assert not r16(64, 4096) and not r16(128, 4096) and not r16(256, 4096)
    assert not r16(512, 4096) and not r16(768, 4096) and not r16(1024, 4096)
    assert not r16(1536, 4096) and not r16(2048, 4096) and not r16(3072, 4096)
    assert not r16(4096, 4096) and not r16(8224, 4096)
    # wave278: same-width 16-bit g = 8 above the 8192 cap runs rows to 2^21
    assert r16(8448, 128) and r16(8448, 1024) and r16(33024, 1024)
    assert r16(131328, 1024) and r16(1049344, 1024) and r16(2096896, 768)
    assert not r16(8448, 64) and not r16(8448, 96)
    assert not r16(2097408, 768)
    assert sm_copy._t2d_rows_cfg(8448, 2, 2, 1024) == (2112, 64)
    assert sm_copy._t2d_rows_cfg(8448, 2, 2, 512) == (2112, 16)
    assert sm_copy._t2d_rows_cfg(33024, 2, 2, 1024) == (8256, 64)
    assert sm_copy._t2d_rows_cfg(262400, 2, 2, 1024) == (65600, 8)
    assert sm_copy._t2d_rows_cfg(261888, 2, 2, 1024) == (65472, 8)
    assert sm_copy._t2d_rows_cfg(524032, 2, 2, 1024) == (131008, 8)
    assert sm_copy._t2d_rows_cfg(524544, 2, 2, 1024) == (131136, 8)
    assert sm_copy._t2d_rows_cfg(525056, 2, 2, 1024) == (131264, 8)
    assert sm_copy._t2d_rows_cfg(1048832, 2, 2, 1024) == (262208, 8)
    assert sm_copy._t2d_rows_cfg(1049344, 2, 2, 1024) == (262336, 8)
    assert sm_copy._t2d_rows_cfg(262912, 2, 2, 1024) == (65728, 16)
    # wave280: BN 16 for n % 512 != 0 (to n = 8192) and n = 1024 at m >= 65536
    assert sm_copy._t2d_rows_cfg(65792, 2, 2, 1088) == (16448, 16)
    assert sm_copy._t2d_rows_cfg(65792, 2, 2, 1280) == (16448, 16)
    assert sm_copy._t2d_rows_cfg(65792, 2, 2, 8000) == (16448, 16)
    assert sm_copy._t2d_rows_cfg(131328, 2, 2, 1025) == (32832, 16)
    assert sm_copy._t2d_rows_cfg(131328, 2, 2, 1024) == (32832, 16)
    assert sm_copy._t2d_rows_cfg(65792, 2, 2, 1024) == (16448, 16)
    assert sm_copy._t2d_rows_cfg(8448, 2, 2, 2112) == (2112, 16)
    assert sm_copy._t2d_rows_cfg(33024, 2, 2, 1088) == (8256, 16)
    assert sm_copy._t2d_rows_cfg(65792, 2, 2, 1536) == (16448, 64)
    assert sm_copy._t2d_rows_cfg(65792, 2, 2, 2048) == (16448, 64)
    assert sm_copy._t2d_rows_cfg(65792, 2, 2, 8192) == (16448, 64)
    assert sm_copy._t2d_rows_cfg(65792, 2, 2, 8256) == (16448, 16)
    assert sm_copy._t2d_rows_cfg(65792, 2, 2, 16448) == (16448, 64)
    assert sm_copy._t2d_rows_cfg(131328, 2, 2, 4096) == (32832, 64)
    assert sm_copy._t2d_rows_cfg(41216, 2, 2, 1024) == (10304, 64)
    # wave283: high-band g = 8 n % 512 != 0 runs to 12352; in-gate g = 8
    # (m >= 5376) takes BN 16 on n < 1024 too; aligned n stays BN 64
    assert sm_copy._t2d_rows_cfg(65792, 2, 2, 10304) == (16448, 16)
    assert sm_copy._t2d_rows_cfg(65792, 2, 2, 12352) == (16448, 16)
    assert sm_copy._t2d_rows_cfg(65792, 2, 2, 12800) == (16448, 64)
    assert sm_copy._t2d_rows_cfg(65792, 2, 2, 13312) == (16448, 64)
    assert sm_copy._t2d_rows_cfg(65792, 2, 2, 14400) == (16448, 64)
    assert sm_copy._t2d_rows_cfg(33024, 2, 2, 8320) == (8256, 16)
    assert sm_copy._t2d_rows_cfg(33024, 2, 2, 12352) == (8256, 16)
    assert sm_copy._t2d_rows_cfg(33024, 2, 2, 13312) == (8256, 64)
    assert sm_copy._t2d_rows_cfg(5376, 2, 2, 256) == (1344, 16)
    assert sm_copy._t2d_rows_cfg(5376, 2, 2, 512) == (1344, 16)
    assert sm_copy._t2d_rows_cfg(6400, 2, 2, 768) == (1600, 16)
    assert sm_copy._t2d_rows_cfg(6912, 2, 2, 768) == (1728, 16)
    assert sm_copy._t2d_rows_cfg(7936, 2, 2, 640) == (1984, 16)
    assert sm_copy._t2d_rows_cfg(4864, 2, 2, 512) == (1216, 64)
    assert sm_copy._t2d_rows_cfg(4864, 2, 2, 1088) == (1216, 64)
    # wave281: gate interior g = 8 (m >= 5376) and g = 16 (m >= 3584) take
    # BN 16; g = 8 on n % 512 != 0 in 1024..8192, g = 16 also on n <= 1024
    # and on n % 512 != 0 through 12800
    assert sm_copy._t2d_rows_cfg(5376, 2, 2, 1088) == (1344, 16)
    assert sm_copy._t2d_rows_cfg(5376, 2, 2, 2112) == (1344, 16)
    assert sm_copy._t2d_rows_cfg(7936, 2, 2, 1088) == (1984, 16)
    assert sm_copy._t2d_rows_cfg(7936, 2, 2, 2112) == (1984, 16)
    assert sm_copy._t2d_rows_cfg(7936, 2, 2, 1024) == (1984, 64)
    assert sm_copy._t2d_rows_cfg(7936, 2, 2, 2048) == (1984, 64)
    assert sm_copy._t2d_rows_cfg(7936, 2, 2, 4096) == (1984, 64)
    assert sm_copy._t2d_rows_cfg(7936, 2, 2, 768) == (1984, 16)
    assert sm_copy._t2d_rows_cfg(7936, 2, 2, 8256) == (1984, 64)
    assert sm_copy._t2d_rows_cfg(4864, 2, 2, 1088) == (1216, 64)
    assert sm_copy._t2d_rows_cfg(4352, 2, 2, 1088) == (1088, 64)
    assert sm_copy._t2d_rows_cfg(3584, 2, 2, 1088) == (896, 16)
    assert sm_copy._t2d_rows_cfg(3584, 2, 2, 2112) == (896, 16)
    assert sm_copy._t2d_rows_cfg(3584, 2, 2, 1024) == (896, 16)
    assert sm_copy._t2d_rows_cfg(3584, 2, 2, 512) == (896, 16)
    assert sm_copy._t2d_rows_cfg(3584, 2, 2, 1536) == (896, 32)
    assert sm_copy._t2d_rows_cfg(6656, 2, 2, 12352) == (1664, 16)
    assert sm_copy._t2d_rows_cfg(6656, 2, 2, 12928) == (1664, 32)
    assert sm_copy._t2d_rows_cfg(6656, 2, 2, 2048) == (1664, 32)
    assert sm_copy._t2d_rows_cfg(2560, 2, 2, 1088) == (640, 32)
    assert sm_copy._t2d_rows_cfg(1536, 2, 2, 512) == (384, 32)
    assert not r16(100, 4096) and not r16(350, 4096)
    assert sm_copy._t2d_rows_cfg(96, 2) == (32, 256)
    assert sm_copy._t2d_rows_cfg(160, 2) == (64, 256)
    assert sm_copy._t2d_rows_cfg(192, 2) == (64, 256)
    assert sm_copy._t2d_rows_cfg(352, 2) == (64, 256)
    assert sm_copy._t2d_rows_cfg(384, 2) == (96, 128)
    assert sm_copy._t2d_rows_cfg(544, 2) == (136, 128)
    assert sm_copy._t2d_rows_cfg(640, 2) == (160, 128)
    assert sm_copy._t2d_rows_cfg(6176, 2) == (1544, 128)
    # wave249: same-width 16-bit g = 8 (m/4 x 64) and g = 16 (m/4 x 32) classes
    assert not r16(768, 1024) and not r16(768, 2048) and not r16(768, 2560)
    assert not r16(768, 1024, slabs=2)
    # wave252: g = 8, m = 768 small-n band -- single slab, 96 <= n <= 384
    assert r16(768, 96) and r16(768, 128) and r16(768, 192)
    assert r16(768, 256) and r16(768, 320) and r16(768, 384)
    assert r16(768, 100) and r16(768, 257) and r16(768, 383)
    assert not r16(768, 64) and not r16(768, 80) and not r16(768, 95)
    assert not r16(768, 385) and not r16(768, 416) and not r16(768, 1024)
    assert not r16(768, 128, slabs=2) and not r16(768, 384, slabs=2)
    assert r16(1280, 4096) and r16(1792, 4096) and r16(3328, 4096)
    assert r16(2304, 128) and r16(2304, 4096) and r16(4864, 8192)
    assert r16(6400, 256) and r16(7936, 4096)
    assert not r16(2304, 64) and not r16(256, 4096) and not r16(1024, 4096)
    assert r16(1280, 1024, slabs=2) and r16(2304, 1792, slabs=4)
    assert not r16(1536, 2048) and r16(1536, 1024) and r16(1536, 1792)
    assert not r16(1536, 1024, slabs=2)
    assert r16(2560, 128) and r16(2560, 1792) and not r16(2560, 64)
    assert not r16(2560, 2048) and not r16(2560, 4096)
    assert r16(4608, 192) and r16(6656, 1792) and r16(7680, 1792)
    assert not r16(6656, 8192) and not r16(7680, 4096)
    assert r16(4608, 2048) and r16(4608, 2176) and r16(5632, 3584)
    assert r16(6656, 2048) and r16(6656, 3072) and r16(7680, 2048)
    assert r16(4608, 4032) and not r16(4608, 4096) and not r16(2560, 2048)
    assert not r16(512, 4096) and not r16(3072, 4096)
    # wave251: g = 16 with a 64 B but not 512 B aligned destination row stride
    # (n % 32 == 0, n % 256 != 0) takes rows on 2048 <= n <= 3200 for
    # m = 2560/3584 and without an n cap for m >= 4608
    assert r16(2560, 2080) and r16(2560, 2112) and r16(2560, 2176)
    assert r16(2560, 2368) and r16(2560, 2880) and r16(2560, 3168)
    assert r16(2560, 3200) and r16(3584, 2112) and r16(3584, 2176)
    assert r16(3584, 2432) and r16(3584, 3200)
    assert r16(2560, 2112, slabs=2) and r16(3584, 2176, slabs=4)
    assert not r16(2560, 2050) and not r16(2560, 2304) and not r16(2560, 3232)
    assert not r16(2560, 3264) and not r16(3584, 3456) and not r16(3584, 4128)
    assert r16(4608, 4128) and r16(4608, 6272) and r16(4608, 8512)
    assert r16(6656, 4128) and r16(6656, 8320)
    assert not r16(4608, 5120) and not r16(4608, 8192)
    assert not r16(6656, 8192) and not r16(4608, 4129)
    assert not r16(1536, 2112) and not r16(512, 2112)
    assert sm_copy._t2d_rows_cfg(768, 2) == (192, 64)   # wave252 band cfg
    assert sm_copy._t2d_rows_cfg(1280, 2) == (320, 64)
    assert sm_copy._t2d_rows_cfg(1792, 2) == (448, 64)
    assert sm_copy._t2d_rows_cfg(2304, 2) == (576, 64)
    assert sm_copy._t2d_rows_cfg(7936, 2) == (1984, 64)
    assert sm_copy._t2d_rows_cfg(1536, 2) == (384, 32)
    assert sm_copy._t2d_rows_cfg(2560, 2) == (640, 32)
    assert sm_copy._t2d_rows_cfg(4608, 2) == (1152, 32)
    assert sm_copy._t2d_rows_cfg(7680, 2) == (1920, 32)
    assert sm_copy._t2d_rows_cfg(512, 2) == (128, 128)
    assert sm_copy._t2d_rows_cfg(1024, 2) == (256, 128)
    # wave267: same-width 16-bit pad cliff at 2^29 - 65536 elements
    # (same 1 GiB - 128 KiB byte line); g = 16, 1536 <= m <= 3584
    assert r16(1536, 342400) and r16(2560, 207168)
    assert r16(2560, 207056) and r16(3584, 148480)
    assert not r16(1536, 342336) and not r16(3584, 148368)
    assert not r16(4608, 115712)
    assert not r16(1024, 508416) and not r16(2560, 207056, slabs=2)
    # wave268: g = 32 at m = 3072 joins the same 2^29 pad cliff
    # (rows 2.8 ns/elem against the tile 3.0-3.5); below the cliff
    # and at other g = 32 m values it stays tile
    assert r16(3072, 172992) and r16(3072, 174080)
    assert r16(3072, 174784) and r16(3072, 200000)
    assert not r16(3072, 4096) and not r16(3072, 172992, slabs=2)
    assert not r16(5120, 105000)
    assert sm_copy._T2D_PAD16_CLIFF == (1 << 29) - (1 << 16)
    # casts to f32: gate by desz; m = 1024 is the one g > 4 exception
    r16c = lambda m, n: sm_copy._t2d_rows16_ok(m, n, 2, 4)
    assert r16c(96, 4096) and r16c(128, 4096) and r16c(160, 4096)
    assert r16c(192, 4096) and r16c(384, 4096) and r16c(544, 4096)
    assert r16c(640, 4096) and r16c(1024, 4096) and r16c(1152, 4096)
    assert r16c(1920, 4096) and r16c(2336, 4096) and r16c(5152, 4096)
    assert not r16c(256, 4096) and not r16c(512, 4096)
    assert not r16c(1280, 4096) and not r16c(1792, 4096)
    assert not r16c(4096, 4096)
    # wave247: f16/bf16 -> f32 cast classes m = 768 (g = 8) and the g = 16 /
    # 32 / 64 ladder above 1024, with n floors (1024 for 768 and g = 32/64,
    # 2048 for g = 16)
    assert r16c(768, 4096) and r16c(1536, 4096) and r16c(2048, 4096)
    assert r16c(2560, 4096) and r16c(3072, 4096) and r16c(4608, 4096)
    assert r16c(6144, 4096) and r16c(7680, 4096)
    assert not r16c(768, 512) and r16c(768, 1024)
    assert not r16c(1536, 1024) and r16c(1536, 2048)
    assert not r16c(1536, 768)
    assert not r16c(2048, 512) and r16c(2048, 1024)
    assert r16c(2560, 1024) and r16c(2560, 2048)
    assert r16c(3584, 1024) and r16c(3584, 2048)
    assert r16c(4608, 1024) and r16c(4608, 1536) and r16c(7680, 1024)
    assert r16c(2560, 768) and not r16c(7680, 512)
    # wave253: g = 16 cast band floor at n = 576 for m > 1536 (m = 1536 keeps
    # n >= 2048); 2560/3584 cover 576..2047, 4608..7680 cover 576..1023
    # wave254: floor lowered to n = 560 (512..559 stay on the tile)
    assert r16c(2560, 576) and r16c(2560, 600) and r16c(2560, 1408)
    assert r16c(2560, 2047) and r16c(3584, 576) and r16c(3584, 1792)
    assert r16c(4608, 576) and r16c(5632, 768) and r16c(7680, 576)
    assert r16c(2560, 560) and r16c(2560, 568) and r16c(2560, 575)
    assert r16c(3584, 561) and r16c(4608, 560) and r16c(5632, 575)
    assert r16c(6656, 560) and r16c(7680, 574)
    assert not r16c(2560, 512) and not r16c(2560, 559)
    assert not r16c(3584, 512) and not r16c(3584, 559)
    assert not r16c(4608, 512) and not r16c(4608, 559)
    assert not r16c(5632, 559) and not r16c(7680, 512)
    assert not r16c(1536, 1024) and not r16c(1536, 1792) and r16c(1536, 2048)
    assert sm_copy._t2d_rows16_ok(2560, 576, 2, 4, 2)
    assert sm_copy._t2d_rows16_ok(4608, 768, 2, 4, 4)
    assert not r16c(8192, 4096)     # g = 256 stays on the cast tile
    assert not r16c(100, 4096) and not r16c(8224, 4096)
    assert not sm_copy._t2d_rows16_ok(192, 4096, 2, 8)
    assert sm_copy._t2d_rows_cfg(96, 2, 4) == (32, 256)
    assert sm_copy._t2d_rows_cfg(128, 2, 4) == (32, 128)
    assert sm_copy._t2d_rows_cfg(192, 2, 4) == (48, 128)
    assert sm_copy._t2d_rows_cfg(544, 2, 4) == (136, 128)
    assert sm_copy._t2d_rows_cfg(1024, 2, 4) == (64, 256)
    assert sm_copy._t2d_rows_cfg(1152, 2, 4) == (288, 128)
    # wave247 cfg: 768 -> m/8 x 512; g = 16 -> m/8 x 256 (1536: x 512);
    # g = 32/64 -> m/4 x 128; the m = 1024 class takes 32x256 for n >= 512
    assert sm_copy._t2d_rows_cfg(768, 2, 4) == (96, 512)
    assert sm_copy._t2d_rows_cfg(1536, 2, 4) == (192, 512)
    assert sm_copy._t2d_rows_cfg(2560, 2, 4) == (320, 256)
    assert sm_copy._t2d_rows_cfg(4608, 2, 4) == (576, 256)
    assert sm_copy._t2d_rows_cfg(2048, 2, 4) == (512, 128)
    assert sm_copy._t2d_rows_cfg(3072, 2, 4) == (768, 128)
    assert sm_copy._t2d_rows_cfg(6144, 2, 4) == (1536, 128)
    assert sm_copy._t2d_rows_cfg(1024, 2, 4, 512) == (32, 256)
    assert sm_copy._t2d_rows_cfg(1024, 2, 4, 128) == (64, 256)
    # wave248: g = 16 cast at n < 2048 uses m/8 x 512 through m = 4608 and
    # m/8 x 256 above; the n >= 2048 cfg is unchanged
    assert sm_copy._t2d_rows_cfg(1536, 2, 4, 1024) == (192, 512)
    assert sm_copy._t2d_rows_cfg(2560, 2, 4, 1024) == (160, 512)
    assert sm_copy._t2d_rows_cfg(4608, 2, 4, 1024) == (576, 16)
    assert sm_copy._t2d_rows_cfg(2560, 2, 4, 2048) == (320, 256)
    assert sm_copy._t2d_rows_cfg(4608, 2, 4, 1536) == (576, 16)
    assert sm_copy._t2d_rows_cfg(4608, 2, 4, 2048) == (576, 16)
    assert sm_copy._t2d_rows_cfg(5632, 2, 4, 1024) == (704, 16)
    assert sm_copy._t2d_rows_cfg(7680, 2, 4, 1536) == (960, 16)
    # wave253: new sub-band takes BM = m/16 with the old BN; n >= band floor
    # and m = 1536 keep the wave248 cfg
    assert sm_copy._t2d_rows_cfg(2560, 2, 4, 576) == (160, 512)
    assert sm_copy._t2d_rows_cfg(2560, 2, 4, 1792) == (160, 512)
    assert sm_copy._t2d_rows_cfg(3584, 2, 4, 1408) == (448, 16)
    assert sm_copy._t2d_rows_cfg(4608, 2, 4, 768) == (576, 16)
    assert sm_copy._t2d_rows_cfg(5632, 2, 4, 768) == (704, 16)
    assert sm_copy._t2d_rows_cfg(7680, 2, 4, 768) == (960, 16)
    assert sm_copy._t2d_rows_cfg(4608, 2, 4, 1023) == (576, 16)
    # wave254: 560..575 narrow band takes BN = 256 for m >= 3584 (2560 keeps
    # 512); n = 576 keeps the wave253 cfg
    assert sm_copy._t2d_rows_cfg(2560, 2, 4, 560) == (160, 512)
    assert sm_copy._t2d_rows_cfg(2560, 2, 4, 575) == (160, 512)
    assert sm_copy._t2d_rows_cfg(3584, 2, 4, 560) == (448, 16)
    assert sm_copy._t2d_rows_cfg(4608, 2, 4, 560) == (576, 16)
    assert sm_copy._t2d_rows_cfg(5632, 2, 4, 560) == (704, 16)
    assert sm_copy._t2d_rows_cfg(7680, 2, 4, 575) == (960, 16)
    assert sm_copy._t2d_rows_cfg(4608, 2, 4, 576) == (576, 16)
    # wave282: cast g = 16 from m = 3584 up takes BN 16 on 560 <= n <= 61440
    # (n % 32768 != 0); g = 32 takes BN 16 on 1024 <= n <= 10304
    assert sm_copy._t2d_rows_cfg(3584, 2, 4, 1088) == (448, 16)
    assert sm_copy._t2d_rows_cfg(3584, 2, 4, 16384) == (448, 16)
    assert sm_copy._t2d_rows_cfg(4608, 2, 4, 560) == (576, 16)
    assert sm_copy._t2d_rows_cfg(4608, 2, 4, 4096) == (576, 16)
    assert sm_copy._t2d_rows_cfg(6656, 2, 4, 8000) == (832, 16)
    assert sm_copy._t2d_rows_cfg(7680, 2, 4, 61440) == (960, 16)
    assert sm_copy._t2d_rows_cfg(7680, 2, 4, 32768) == (960, 256)
    assert sm_copy._t2d_rows_cfg(7680, 2, 4, 65528) == (960, 256)
    assert sm_copy._t2d_rows_cfg(4608, 2, 4, 65536) == (576, 256)
    assert sm_copy._t2d_rows_cfg(3584, 2, 4, 65528) == (448, 256)
    assert sm_copy._t2d_rows_cfg(2560, 2, 4, 1088) == (160, 512)
    assert sm_copy._t2d_rows_cfg(1536, 2, 4, 2048) == (192, 512)
    assert sm_copy._t2d_rows_cfg(3072, 2, 4, 1024) == (768, 16)
    assert sm_copy._t2d_rows_cfg(3072, 2, 4, 10304) == (768, 16)
    assert sm_copy._t2d_rows_cfg(3072, 2, 4, 11264) == (768, 128)
    assert sm_copy._t2d_rows_cfg(5120, 2, 4, 1088) == (1280, 16)
    assert sm_copy._t2d_rows_cfg(7168, 2, 4, 8192) == (1792, 16)
    assert sm_copy._t2d_rows_cfg(7168, 2, 4, 10304) == (1792, 16)
    assert sm_copy._t2d_rows_cfg(7168, 2, 4, 10752) == (1792, 128)
    assert sm_copy._t2d_rows_cfg(2048, 2, 4, 2048) == (512, 128)
    assert sm_copy._t2d_rows_cfg(1152, 2, 4, 1088) == (288, 128)
    assert sm_copy._t2d_rows_cfg(1024, 2, 4, 1024) == (32, 256)
    assert sm_copy._t2d_rows_cfg(768, 2, 4, 4096) == (96, 512)
    # wave284: cast g = 16 runs to n = 65520; n = 32768 is the only hole
    # (32744..32776 take BN 16); g = 32 and g = 64 boundaries hold
    assert sm_copy._t2d_rows_cfg(3584, 2, 4, 64512) == (448, 16)
    assert sm_copy._t2d_rows_cfg(4608, 2, 4, 65280) == (576, 16)
    assert sm_copy._t2d_rows_cfg(5632, 2, 4, 64512) == (704, 16)
    assert sm_copy._t2d_rows_cfg(5632, 2, 4, 65520) == (704, 16)
    assert sm_copy._t2d_rows_cfg(7680, 2, 4, 65280) == (960, 16)
    assert sm_copy._t2d_rows_cfg(5632, 2, 4, 32760) == (704, 16)
    assert sm_copy._t2d_rows_cfg(5632, 2, 4, 32744) == (704, 16)
    assert sm_copy._t2d_rows_cfg(5632, 2, 4, 32768) == (704, 256)
    assert sm_copy._t2d_rows_cfg(5632, 2, 4, 65524) == (704, 256)
    assert sm_copy._t2d_rows_cfg(4608, 2, 4, 61440) == (576, 16)
    # wave285: cast g = 64 (m = 2048 * odd) continues above the 8192 cap
    # through m = 100352; n = 1024 is inside (wave291 later opened
    # n < 1024 and slabs > 1); g = 8 / 16 / 32 / 128 / 256 stay on the
    # cast tile
    assert r16c(10240, 1024) and r16c(10240, 1088) and r16c(10240, 32768)
    assert r16c(14336, 2112) and r16c(18432, 8192) and r16c(22528, 2112)
    assert r16c(26624, 2112) and r16c(51200, 8192) and r16c(100352, 2112)
    assert r16c(10240, 512)             # wave291
    assert not r16c(2101248, 2112)
    assert not r16c(8448, 4160)
    assert not r16c(2101248, 4160) and not r16c(16384, 4160)
    assert sm_copy._t2d_rows16_ok(10240, 2112, 2, 4, 2)     # wave291
    assert sm_copy._t2d_rows_cfg(10240, 2, 4, 4160) == (2560, 128)
    assert sm_copy._t2d_rows_cfg(100352, 2, 4, 2112) == (25088, 128)
    # wave290: cast g = 64 continues above 100352 through m = 2^20
    # (1046528 = 2048 * 511); n = 1024 stays inside (wave291 later
    # opened n < 1024 and slabs > 1); 1050624 = 2048 * 513 is past the
    # 2^20 cap (wave294 later raises the cap through 2^25)
    assert r16c(104448, 2112) and r16c(133120, 2112)
    assert r16c(522240, 1024) and r16c(1046528, 1024)
    assert r16c(104448, 1023) and r16c(1046528, 1023)     # wave291
    assert sm_copy._t2d_rows16_ok(104448, 2112, 2, 4, 2)     # wave291
    assert sm_copy._t2d_rows_cfg(104448, 2, 4, 2112) == (26112, 128)
    assert sm_copy._t2d_rows_cfg(1046528, 2, 4, 1024) == (261632, 128)
    # wave291: cast g = 64 above the cap also opens narrow n (>= 16) and
    # slabs 1..4; n >= 512 keeps m/4 x 128 (the n < 512 cfg from wave294);
    # n < 16 and (then) m > 2^20 stay tile, slabbed n = 128 stays tile
    assert r16c(104448, 16) and r16c(104448, 48) and r16c(104448, 192)
    assert r16c(104448, 384) and r16c(104448, 511) and r16c(104448, 1023)
    assert r16c(1046528, 192) and r16c(10240, 512)
    assert not r16c(104448, 12) and not r16c(104448, 15)
    assert sm_copy._t2d_rows16_ok(104448, 384, 2, 4, 2)
    assert sm_copy._t2d_rows16_ok(104448, 48, 2, 4, 4)
    assert sm_copy._t2d_rows16_ok(10240, 2112, 2, 4, 2)
    assert sm_copy._t2d_rows_cfg(104448, 2, 4, 16) == (13056, 16)
    assert sm_copy._t2d_rows_cfg(104448, 2, 4, 384) == (13056, 16)
    assert sm_copy._t2d_rows_cfg(104448, 2, 4, 511) == (13056, 32)
    assert sm_copy._t2d_rows_cfg(104448, 2, 4, 512) == (26112, 128)
    assert sm_copy._t2d_rows_cfg(104448, 2, 4, 1023) == (26112, 128)
    assert sm_copy._t2d_rows_cfg(1046528, 2, 4, 192) == (130816, 16)
    assert sm_copy._t2d_rows_cfg(10240, 2, 4, 48) == (1280, 16)
    # wave292: below the 8192 cap the cast g = 64 class (m = 2048 / 6144)
    # opens the narrow band 33 <= n <= 240 (m/8 x 32) and n >= 544
    # (m/4 x 128); n <= 32, 241..543 and g = 32 below the cap keep the tile
    assert r16c(2048, 33) and r16c(2048, 48) and r16c(2048, 240)
    assert r16c(2048, 544) and r16c(2048, 1023)
    assert r16c(6144, 48) and r16c(6144, 192) and r16c(6144, 600)
    assert not r16c(2048, 32) and not r16c(2048, 244)
    assert not r16c(2048, 256) and not r16c(2048, 512)
    assert not r16c(6144, 32) and not r16c(6144, 256)
    assert r16c(3072, 1024) and not r16c(3072, 96)
    assert sm_copy._t2d_rows_cfg(2048, 2, 4, 48) == (256, 16)
    assert sm_copy._t2d_rows_cfg(2048, 2, 4, 240) == (256, 16)
    assert sm_copy._t2d_rows_cfg(2048, 2, 4, 544) == (512, 128)
    assert sm_copy._t2d_rows_cfg(6144, 2, 4, 96) == (768, 16)
    assert sm_copy._t2d_rows_cfg(6144, 2, 4, 600) == (1536, 128)
    # wave294: cast g = 64 (m = 2048 * odd) cap rises from 2^20 to 2^25
    # and the narrow cfg takes m/8 x 16 where n < 32 or n % 8 == 0
    # (m/8 x 32 keeps the ragged tails, n >= 512 keeps m/4 x 128);
    # n < 16, slabs > 4 and m > 2^25 stay on the cast tile (wave295
    # later raises the cap through 2^26)
    assert r16c(1050624, 16) and r16c(1050624, 32) and r16c(1050624, 192)
    assert r16c(1050624, 1024) and r16c(1050624, 511)
    assert r16c(16779264, 64) and r16c(33552384, 64)
    assert not r16c(1050624, 12)
    assert sm_copy._t2d_rows16_ok(1050624, 64, 2, 4, 2)
    assert not sm_copy._t2d_rows16_ok(1050624, 64, 2, 4, 5)
    assert sm_copy._t2d_rows_cfg(1050624, 2, 4, 16) == (131328, 16)
    assert sm_copy._t2d_rows_cfg(1050624, 2, 4, 17) == (131328, 16)
    assert sm_copy._t2d_rows_cfg(1050624, 2, 4, 20) == (131328, 16)
    assert sm_copy._t2d_rows_cfg(1050624, 2, 4, 32) == (131328, 16)
    assert sm_copy._t2d_rows_cfg(1050624, 2, 4, 64) == (131328, 16)
    assert sm_copy._t2d_rows_cfg(1050624, 2, 4, 100) == (131328, 32)
    assert sm_copy._t2d_rows_cfg(1050624, 2, 4, 500) == (131328, 32)
    assert sm_copy._t2d_rows_cfg(1050624, 2, 4, 511) == (131328, 32)
    assert sm_copy._t2d_rows_cfg(1050624, 2, 4, 512) == (262656, 128)
    assert sm_copy._t2d_rows_cfg(16779264, 2, 4, 64) == (2097408, 16)
    assert sm_copy._t2d_rows_cfg(33552384, 2, 4, 64) == (4194048, 16)
    # wave295: the cast g = 64 cap rises again from 2^25 to 2^26 (now
    # that the wave294 BN 16 cfg launches 8 x 2 programs at n = 32);
    # the narrow cfg stays m/8 x 16 where n < 32 or n % 8 == 0; m > 2^26,
    # n < 16 and slabs > 4 stay on the cast tile (wave296 later raises
    # the cap through 2^27)
    assert r16c(33556480, 32) and r16c(41945088, 32)
    assert r16c(67106816, 32) and r16c(33556480, 48)
    assert r16c(33556480, 64) and r16c(67106816, 64)
    assert not r16c(33556480, 12)
    assert sm_copy._t2d_rows16_ok(33556480, 64, 2, 4, 2)
    assert not sm_copy._t2d_rows16_ok(33556480, 64, 2, 4, 5)
    assert sm_copy._t2d_rows_cfg(33556480, 2, 4, 32) == (4194560, 16)
    assert sm_copy._t2d_rows_cfg(33556480, 2, 4, 64) == (4194560, 16)
    assert sm_copy._t2d_rows_cfg(33556480, 2, 4, 100) == (4194560, 32)
    assert sm_copy._t2d_rows_cfg(67106816, 2, 4, 32) == (8388352, 16)
    assert sm_copy._t2d_rows_cfg(67106816, 2, 4, 64) == (8388352, 16)
    # wave296: the 2-D transpose kernel family computes its offsets in
    # int64 above 2^31 - 1 elements and the cast g = 64 cap rises from
    # 2^26 to 2^27; m > 2^27, n < 16 and slabs > 4 stay on the cast tile
    assert r16c(67110912, 24) and r16c(67110912, 32)
    assert r16c(67110912, 64) and r16c(83888128, 24)
    assert r16c(100665344, 24) and r16c(134215680, 16)
    assert r16c(134215680, 17) and r16c(134215680, 24)
    assert not r16c(134219776, 24) and not r16c(134219776, 32)
    assert not r16c(134215680, 12) and not r16c(134215680, 15)
    assert sm_copy._t2d_rows16_ok(134215680, 24, 2, 4, 2)
    assert not sm_copy._t2d_rows16_ok(134215680, 24, 2, 4, 5)
    assert sm_copy._t2d_rows16_ok(67110912, 32, 2, 4, 4)
    assert sm_copy._t2d_rows_cfg(67110912, 2, 4, 17) == (8388864, 16)
    assert sm_copy._t2d_rows_cfg(67110912, 2, 4, 24) == (8388864, 16)
    assert sm_copy._t2d_rows_cfg(67110912, 2, 4, 32) == (8388864, 16)
    assert sm_copy._t2d_rows_cfg(67110912, 2, 4, 100) == (8388864, 32)
    assert sm_copy._t2d_rows_cfg(83888128, 2, 4, 24) == (10486016, 16)
    assert sm_copy._t2d_rows_cfg(100665344, 2, 4, 24) == (12583168, 16)
    assert sm_copy._t2d_rows_cfg(134215680, 2, 4, 16) == (16776960, 16)
    assert sm_copy._t2d_rows_cfg(134215680, 2, 4, 17) == (16776960, 16)
    assert sm_copy._t2d_rows_cfg(134215680, 2, 4, 24) == (16776960, 16)
    assert sm_copy._t2d_rows_cfg(134215680, 2, 4, 100) == (16776960, 32)
    # wave286: cast g = 16 (m = 1024 * k + 512) continues above the 8192
    # cap through m = 2^21 for n >= 560 and one slab; n < 560, slabs > 1,
    # m > 2^21 and the other g classes stay on the cast tile
    assert r16c(8704, 560) and r16c(8704, 1024) and r16c(8704, 4160)
    assert r16c(12800, 2112) and r16c(33280, 2112)
    assert r16c(131584, 2112) and r16c(262656, 1024)
    assert r16c(2096640, 768)
    assert not r16c(8704, 512) and not r16c(8704, 544)
    assert not r16c(2097664, 768)
    assert not r16c(8448, 4160) and not r16c(2101248, 4160)
    assert not r16c(16384, 4160) and not r16c(2101248, 4160)
    assert not sm_copy._t2d_rows16_ok(8704, 2112, 2, 4, 2)
    assert sm_copy._t2d_rows_cfg(8704, 2, 4, 4160) == (2176, 16)
    assert sm_copy._t2d_rows_cfg(8704, 2, 4, 512) == (544, 256)
    assert sm_copy._t2d_rows_cfg(131584, 2, 4, 2112) == (32896, 16)
    assert sm_copy._t2d_rows_cfg(262656, 2, 4, 1024) == (65664, 16)
    assert sm_copy._t2d_rows_cfg(524800, 2, 4, 1024) == (32800, 8)
    assert sm_copy._t2d_rows_cfg(1048064, 2, 4, 1024) == (65504, 8)
    # wave289: above the cap cast g = 16 takes m/4 x 16 for n <= 10240,
    # and m >= 16384 runs it through n = 16384; the 1 MiB window, n >
    # 65520 and the in-gate m <= 8192 class keep the old cfg
    assert sm_copy._t2d_rows_cfg(8704, 2, 4, 560) == (2176, 16)
    assert sm_copy._t2d_rows_cfg(8704, 2, 4, 10240) == (2176, 16)
    assert sm_copy._t2d_rows_cfg(8704, 2, 4, 11264) == (1088, 16)
    assert sm_copy._t2d_rows_cfg(8704, 2, 4, 65520) == (1088, 16)
    assert sm_copy._t2d_rows_cfg(12800, 2, 4, 10240) == (3200, 16)
    assert sm_copy._t2d_rows_cfg(12800, 2, 4, 11264) == (1600, 16)
    assert sm_copy._t2d_rows_cfg(16896, 2, 4, 16384) == (4224, 16)
    assert sm_copy._t2d_rows_cfg(16896, 2, 4, 16385) == (2112, 16)
    assert sm_copy._t2d_rows_cfg(66048, 2, 4, 16384) == (16512, 16)
    assert sm_copy._t2d_rows_cfg(66048, 2, 4, 16385) == (8256, 16)
    assert sm_copy._t2d_rows_cfg(3584, 2, 4, 1088) == (448, 16)
    # wave287: cast g = 32 (m = 1024 * odd) continues above the 8192
    # cap through m = 2^22 for n >= 32 and one slab; n < 32, slabs > 1,
    # m > 2^22 and the other g classes stay on the cast tile
    assert r16c(9216, 32) and r16c(9216, 64) and r16c(9216, 768)
    assert r16c(9216, 1024) and r16c(9216, 4160) and r16c(11264, 4160)
    assert r16c(9216, 11264) and r16c(9216, 32752) and r16c(9216, 32753)
    assert r16c(263168, 1024) and r16c(4193280, 256)
    assert not r16c(9216, 16)
    assert not r16c(8448, 4160) and not r16c(2101248, 4160)
    assert not r16c(2101248, 4160) and not r16c(16384, 4160)
    assert not sm_copy._t2d_rows16_ok(9216, 2112, 2, 4, 2)
    assert sm_copy._t2d_rows_cfg(9216, 2, 4, 64) == (2304, 16)
    assert sm_copy._t2d_rows_cfg(9216, 2, 4, 4096) == (2304, 16)
    assert sm_copy._t2d_rows_cfg(9216, 2, 4, 4097) == (1152, 16)
    assert sm_copy._t2d_rows_cfg(9216, 2, 4, 10304) == (1152, 16)
    assert sm_copy._t2d_rows_cfg(9216, 2, 4, 32752) == (1152, 16)
    assert sm_copy._t2d_rows_cfg(9216, 2, 4, 32753) == (2304, 128)
    assert sm_copy._t2d_rows_cfg(263168, 2, 4, 1024) == (65792, 16)
    assert sm_copy._t2d_rows_cfg(4193280, 2, 4, 256) == (1048320, 16)
    # wave293: the cast g = 32 cap rises from 2^22 to 2^25; n >= 32 and
    # one slab still, m/4 x 16 cfg kept; n = 16, slabs > 1 and m > 2^25
    # stay on the cast tile
    assert r16c(4195328, 256) and r16c(4195328, 32)
    assert r16c(8389632, 128) and r16c(8389632, 32)
    assert r16c(12583936, 64) and r16c(12583936, 32)
    assert r16c(16776192, 64) and r16c(16778240, 64)
    assert r16c(20972544, 64) and r16c(33553408, 64)
    assert not r16c(33555456, 64) and not r16c(4195328, 16)
    assert not sm_copy._t2d_rows16_ok(4195328, 256, 2, 4, 2)
    assert sm_copy._t2d_rows_cfg(4195328, 2, 4, 256) == (1048832, 16)
    assert sm_copy._t2d_rows_cfg(16776192, 2, 4, 64) == (4194048, 16)
    assert sm_copy._t2d_rows_cfg(33553408, 2, 4, 64) == (8388352, 16)
    # wave288: cast g = 128 (m = 4096 * odd) continues above the 8192
    # cap through m = 2^21 for n >= 16 and one slab; n < 16, slabs > 1,
    # m > 2^21 and the other g classes stay on the cast tile; n < 512
    # takes m/4 x 32
    assert r16c(12288, 16) and r16c(12288, 512) and r16c(12288, 4160)
    assert r16c(20480, 64) and r16c(20480, 128) and r16c(20480, 1024)
    assert r16c(528384, 512) and r16c(2093056, 512)
    assert not r16c(12288, 8) and not r16c(2101248, 512)
    assert not r16c(8448, 4160) and not r16c(16384, 4160)
    assert not sm_copy._t2d_rows16_ok(12288, 512, 2, 4, 2)
    assert sm_copy._t2d_rows_cfg(12288, 2, 4, 8) == (3072, 32)
    assert sm_copy._t2d_rows_cfg(12288, 2, 4, 16) == (3072, 32)
    assert sm_copy._t2d_rows_cfg(12288, 2, 4, 384) == (3072, 32)
    assert sm_copy._t2d_rows_cfg(12288, 2, 4, 512) == (3072, 128)
    assert sm_copy._t2d_rows_cfg(20480, 2, 4, 64) == (5120, 32)
    assert sm_copy._t2d_rows_cfg(20480, 2, 4, 1024) == (5120, 128)
    assert sm_copy._t2d_rows_cfg(2093056, 2, 4, 512) == (523264, 128)
    assert sm_copy._t2d_rows_cfg(4096, 2, 4, 384) == (1024, 128)


def test_t2d_rows_kernel_bits():
    """The row kernel on a tall f32 source, specials included, against torch."""
    m, n = 512, 4096
    src = _src((n, m), F32)          # dense (N, M): the kernel reads a column
    ref = torch.empty_strided((n, m), (1, n))
    ref.copy_(src)
    got = torch.empty_strided((n, m), (1, n))
    with flag_gems.use_gems():
        sm_copy.copy_t2d_rows_kernel[(triton.cdiv(m, 32), triton.cdiv(n, 256))](
            src, got, m, n, BM=32, BN=256)
    assert torch.equal(_bits(got), _bits(ref))


def test_t2d_kernel_family_i64_offsets():
    """wave296: the 2-D transpose kernel family takes an I64 constexpr.

    I64=True promotes the runtime strides (M, N, SM) to int64, which is
    what lets the same kernels address more than 2^31 - 1 elements; on
    small shapes it must be bit identical to the int32 path.
    """
    m, n = 257, 389
    tm = min(256, triton.next_power_of_2(m))
    tn = min(32, triton.next_power_of_2(n))
    mt, nt = triton.cdiv(m, tm), triton.cdiv(n, tn)
    base = torch.randn(n, m, dtype=torch.float32)
    ref = torch.empty_strided((n, m), (1, n))
    ref.copy_(base)
    got = torch.empty_strided((n, m), (1, n))
    with flag_gems.use_gems():
        sm_copy.copy_t2d_kernel[(nt, mt, 1)](
            base, got, m, n, nt, TM=tm, TN=tn, FOLD=True, I64=True)
    assert torch.equal(_bits(got), _bits(ref))
    sm = mt * tm + 16
    pad = torch.empty((nt * tn, sm), dtype=torch.float32)
    pad.zero_()
    pad[:n, :m].copy_(base)
    got2 = torch.empty_strided((n, m), (1, n))
    with flag_gems.use_gems():
        sm_copy.copy_t2d_pad_kernel[(nt, mt, 1)](
            pad, got2, m, n, sm, TM=tm, TN=tn, I64=True)
    assert torch.equal(_bits(got2), _bits(ref))
    m2, n2 = 512, 4096
    src = _src((n2, m2), F32)
    ref2 = torch.empty_strided((n2, m2), (1, n2))
    ref2.copy_(src)
    got3 = torch.empty_strided((n2, m2), (1, n2))
    with flag_gems.use_gems():
        sm_copy.copy_t2d_rows_kernel[
            (triton.cdiv(m2, 32), triton.cdiv(n2, 256))](
            src, got3, m2, n2, BM=32, BN=256, I64=True)
    assert torch.equal(_bits(got3), _bits(ref2))


def test_t2d_rows_public_entries():
    """Tall f32 sources through both public entries, bit for bit."""
    base = torch.randn(4096, 512)    # tall: 8x more rows than columns
    dst = torch.empty_strided((4096, 512), (1, 4096))
    with flag_gems.use_gems():
        dst.zero_()
        dst.copy_(base)
    assert torch.equal(_bits(dst), _bits(base))
    with flag_gems.use_gems():
        out = base.t().contiguous()
    assert torch.equal(_bits(out), _bits(base.t().contiguous()))
    # and a tall slabbed source rides one row-kernel launch per slab
    b3 = torch.randn(2, 4096, 512)
    with flag_gems.use_gems():
        o3 = b3.transpose(-1, -2).contiguous()
    assert torch.equal(_bits(o3), _bits(b3.transpose(-1, -2).contiguous()))


def test_t2d_rows_wide_m_bits():
    """wave234/239's wide-m rows launches through both public entries, bit for bit.

    At m = 1024 and 2048 the source rows are 64 and 128 L1 lines apart, so the
    256-lane launch that the tall shapes use puts every lane on four sets; the
    rule narrows BN and takes BM = m/4 from m = 768.  Every source carries NaN,
    inf, -inf and -0.
    """
    expect = {
        (1024, 4096): (256, 128), (1024, 8192): (256, 128),
        (1280, 5120): (320, 32), (2048, 8192): (512, 64),
    }
    for (m, n), cfg in expect.items():
        assert sm_copy._t2d_rows_cfg(m, 4) == cfg, (m, n)
        base = _src((n, m), F32)          # dense (N, M)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "dst")
        with flag_gems.use_gems():
            out = base.t().contiguous()
        assert torch.equal(_bits(out), _bits(base.t().contiguous())), (m, n, "src")
    # the same rule rides one launch per slab
    s, m, n = 2, 1024, 4096
    base = _src((s, n, m), F32)
    dst = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F32)
    ref = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F32)
    ref.copy_(base)
    assert sm_copy._t2d_plan(dst, base) == (s, m, n)
    with flag_gems.use_gems():
        dst.zero_()
        dst.copy_(base)
    assert torch.equal(_bits(dst), _bits(ref))


def test_t2d_rows_g8_bits():
    """wave236's g = 8 rows launches through both public entries, bit for bit.

    g = 8 means m is a multiple of 128: past m = 384 the launch takes BM = m/4
    and BN = 64 and the gate opens past m = 1024; m = 128 keeps 32x256 and
    wave260 opens n >= 768 below 4m.  Every source carries NaN, inf, -inf
    and -0.
    """
    expect = {
        (128, 4096): (32, 256), (384, 4096): (96, 64),
        (640, 4096): (160, 64), (896, 4000): (224, 64),
        (1152, 4608): (288, 64), (1408, 5632): (352, 64),
        (1664, 8192): (416, 64), (1920, 8192): (480, 64),
    }
    for (m, n), cfg in expect.items():
        assert sm_copy._t2d_rows_ok(m, n), (m, n)
        assert sm_copy._t2d_rows_cfg(m, 4) == cfg, (m, n)
        base = _src((n, m), F32)          # dense (N, M)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "dst")
        with flag_gems.use_gems():
            out = base.t().contiguous()
        assert torch.equal(_bits(out), _bits(base.t().contiguous())), (m, n, "src")
    # the same rule rides one launch per slab
    s, m, n = 2, 4096, 896
    base = _src((s, n, m), F32)
    dst = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F32)
    ref = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F32)
    ref.copy_(base)
    assert sm_copy._t2d_plan(dst, base) == (s, m, n)
    with flag_gems.use_gems():
        dst.zero_()
        dst.copy_(base)
    assert torch.equal(_bits(dst), _bits(ref))


def test_t2d_rows_low_g_bits():
    """wave246: f32 g <= 4 on BM = m/4, BN = 128, gate to m = 4096.

    Covers the new cfg below 1024 (192, 320, 960), the g <= 4 classes past
    1024 (1088, 1216, 1984, 2112, 2752, 4032) and g = 8 past 2048 (2176,
    3456, 3968).  Both public entries, NaN/inf/-inf/-0 sources, bit for bit.
    """
    expect = {
        (192, 4096): (48, 128), (320, 4096): (80, 128), (960, 4096): (240, 128),
        (1088, 4608): (272, 128), (1216, 5120): (304, 128),
        (1984, 8192): (496, 128), (2112, 9216): (528, 128),
        (2752, 11776): (688, 128), (4032, 16384): (1008, 128),
        (2176, 8704): (544, 64), (3456, 13824): (864, 64),
        (3968, 15872): (992, 64),
    }
    for (m, n), cfg in expect.items():
        assert sm_copy._t2d_rows_ok(m, n), (m, n)
        assert sm_copy._t2d_rows_cfg(m, 4) == cfg, (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "dst")
        with flag_gems.use_gems():
            out = base.t().contiguous()
        assert torch.equal(_bits(out), _bits(base.t().contiguous())), (m, n)
    # g = 32/64 above 2048 and the far edge stay on the tile, bit for bit
    for m, n in ((2560, 10240), (3072, 12288), (4096, 16384)):
        assert not sm_copy._t2d_rows_ok(m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "tile")
    # the same rule rides one launch per slab
    s, m, n = 2, 1088, 8192
    base = _src((s, n, m), F32)
    dst = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F32)
    ref = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F32)
    ref.copy_(base)
    assert sm_copy._t2d_plan(dst, base) == (s, m, n)
    with flag_gems.use_gems():
        dst.zero_()
        dst.copy_(base)
    assert torch.equal(_bits(dst), _bits(ref))


def test_t2d_rows_low_n_bits():
    """wave260: f32 g <= 4 / g = 8 rows below n = 4m (n >= 768), and
    ceil(m/4) / ceil(m/8) row blocks when m % 4 != 0."""
    expect = {
        (1040, 1040): (260, 128), (1088, 768): (272, 128),
        (1088, 4351): (272, 128), (1600, 1536): (400, 128),
        (4032, 8064): (1008, 128), (528, 768): (132, 128),
        (1002, 4008): (251, 128), (1298, 5192): (325, 128),
        (1602, 6408): (401, 128), (397, 1588): (100, 64),
        (1152, 1152): (288, 64), (1152, 4607): (288, 64),
        (2176, 768): (544, 64), (3968, 1536): (992, 64),
    }
    for (m, n), cfg in expect.items():
        assert sm_copy._t2d_rows_ok(m, n), (m, n)
        assert sm_copy._t2d_rows_cfg(m, 4) == cfg, (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "dst")
        with flag_gems.use_gems():
            out = base.t().contiguous()
        assert torch.equal(_bits(out), _bits(base.t().contiguous())), (m, n)
    # tile negatives: below the 768 floor and g >= 32 below 4m
    for m, n in ((1040, 767), (3008, 512), (4032, 512), (2304, 512),
                 (2560, 2560), (4224, 512)):
        assert not sm_copy._t2d_rows_ok(m, n), (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "tile")
    # the same rule rides one launch per slab
    s, m, n = 2, 1002, 4008
    base = _src((s, n, m), F32)
    dst = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F32)
    ref = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F32)
    ref.copy_(base)
    assert sm_copy._t2d_plan(dst, base) == (s, m, n)
    with flag_gems.use_gems():
        dst.zero_()
        dst.copy_(base)
    assert torch.equal(_bits(dst), _bits(ref))


def test_t2d_rows_g16_low_and_tile_restore_bits():
    """wave261: f32 g = 16 takes rows from n = 768 below 4m, m = 512
    (g = 32, default 32x256 cfg) takes n >= 768, and the legacy m <= 2048
    gate returns the g >= 32 classes (m = 1024/1536/2048) to the tile."""
    expect = {
        (768, 768): (192, 32), (768, 2304): (192, 32),
        (1280, 768): (320, 32), (1280, 1280): (320, 32),
        (1792, 1792): (448, 32), (2304, 768): (576, 32),
        (2304, 2304): (576, 32), (2816, 2816): (704, 32),
        (3328, 3328): (416, 32), (3840, 3840): (480, 32),
        (512, 768): (32, 256), (512, 2047): (32, 256),
    }
    for (m, n), cfg in expect.items():
        assert sm_copy._t2d_rows_ok(m, n), (m, n)
        assert sm_copy._t2d_rows_cfg(m, 4) == cfg, (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "dst")
        with flag_gems.use_gems():
            out = base.t().contiguous()
        assert torch.equal(_bits(out), _bits(base.t().contiguous())), (m, n)
    # g >= 32 with m <= 2048 now keeps the tile (rows lost 0.72-0.81)
    for m, n in ((1024, 4096), (1024, 8192), (1536, 6144), (1536, 8192),
                 (2048, 8192), (2048, 16384)):
        assert not sm_copy._t2d_rows_ok(m, n), (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "tile")
        with flag_gems.use_gems():
            out = base.t().contiguous()
        assert torch.equal(_bits(out), _bits(base.t().contiguous())), (m, n)
    # below the 768 floor still stays on the tile
    for m, n in ((512, 512), (2304, 512), (3840, 512)):
        assert not sm_copy._t2d_rows_ok(m, n), (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "tile")
    # the same rule rides one launch per slab
    s, m, n = 2, 2304, 2304
    base = _src((s, n, m), F32)
    dst = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F32)
    ref = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F32)
    ref.copy_(base)
    assert sm_copy._t2d_plan(dst, base) == (s, m, n)
    with flag_gems.use_gems():
        dst.zero_()
        dst.copy_(base)
    assert torch.equal(_bits(dst), _bits(ref))


def test_t2d_rows_g16_mid_band_bits():
    """wave262: f32 g = 16 with 4096 < m <= 8192 (4352..7936) takes rows
    from n = 768 below 4m; n = 512 stays tile, m > 6912 keeps n <= 3.75m
    only (the last 6% before 4m reads 0.97-0.99), aligned n >= 4m for
    6912..7936 stays tile and the 8448+ below-4m band is not opened."""
    expect = {
        (4352, 768): (544, 32), (4352, 4352): (544, 32),
        (4352, 17407): (544, 32), (4864, 1024): (608, 32),
        (5376, 2048): (672, 32), (5888, 5888): (736, 32),
        (6400, 3072): (800, 32), (6912, 768): (864, 32),
        (7424, 1024): (928, 32), (7936, 2048): (992, 32),
        (7936, 29760): (992, 32),
    }
    for (m, n), cfg in expect.items():
        assert sm_copy._t2d_rows_ok(m, n), (m, n)
        assert sm_copy._t2d_rows_cfg(m, 4) == cfg, (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "dst")
        with flag_gems.use_gems():
            out = base.t().contiguous()
        assert torch.equal(_bits(out), _bits(base.t().contiguous())), (m, n, "src")
    # n = 512 below the floor, aligned n >= 4m for 6912..7936, and the
    # 8448+ below-4m band stay on the tile
    for m, n in ((4352, 512), (5888, 512), (7936, 512),
                 (6912, 27648), (7424, 29696), (7936, 31744),
                 (7936, 31743), (7424, 29695)):
        assert not sm_copy._t2d_rows_ok(m, n), (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "tile")
    for m, n in ((8448, 768), (8448, 8448), (11008, 2048)):
        assert not sm_copy._t2d_rows_ok(m, n), (m, n)
    # the same rule rides one launch per slab
    s, m, n = 2, 4352, 4352
    base = _src((s, n, m), F32)
    dst = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F32)
    ref = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F32)
    ref.copy_(base)
    assert sm_copy._t2d_plan(dst, base) == (s, m, n)
    with flag_gems.use_gems():
        dst.zero_()
        dst.copy_(base)
    assert torch.equal(_bits(dst), _bits(ref))


def test_t2d_rows_cliff_band_bits():
    """wave263: the tile cliff is 2^28 elements, not n >= 4m.  Rows takes
    g = 16/32/64/128 above it: high-band below-4m (8704, 16640) and the
    m < 8192 shapes whose n >= 4m crosses it (10240 g = 128, 3584 g = 32).
    Pad-under neighbours below 2^28 and g = 256 stay tile (wave266:
    the pad-over band joins rows).  Both public entries, NaN/inf/
    -inf/-0 sources, bit for bit."""
    expect = {
        (8704, 30976): (2176, 128), (8704, 34815): (2176, 128),
        (16640, 16643): (2080, 32), (10240, 30720): (2560, 64),
        (3584, 75008): (896, 128),
    }
    for (m, n), cfg in expect.items():
        assert sm_copy._t2d_rows_ok(m, n), (m, n)
        assert sm_copy._t2d_rows_cfg(m, 4) == cfg, (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(base)), (m, n, "dst")
    base = _src((30976, 8704), F32)
    with flag_gems.use_gems():
        out = base.t().contiguous()
    assert torch.equal(_bits(out), _bits(base.t().contiguous())), (8704,)
    # just below 2^28 stays on the tile (same cfgs as the positives)
    for m, n in ((8704, 30208), (16640, 15872), (10240, 25000)):
        assert not sm_copy._t2d_rows_ok(m, n), (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(base)), (m, n, "tile")


def test_t2d_rows_cliff_g256_bits():
    """wave264: g = 256 (m a multiple of 4096) joins the 2^28 cliff band for
    m = 4096 (large n: 4096x65536 1.40, 65537 1.41), m = 12288 (21846 1.07,
    49151 1.08) and m = 20480 (13108 1.10, 65536 1.09) only.  m = 16384
    stays tile (rows 6.6-8.7 ns/elem against tile 4.0-5.4) and m = 8192
    below 4m stays tile.  Both public entries, NaN/inf/-inf/-0, bit for
    bit."""
    expect = {
        (4096, 65536): (1024, 64), (4096, 65537): (1024, 64),
        (12288, 21846): (3072, 64), (20480, 13108): (5120, 64),
    }
    for (m, n), cfg in expect.items():
        assert sm_copy._t2d_rows_ok(m, n), (m, n)
        assert sm_copy._t2d_rows_cfg(m, 4) == cfg, (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(base)), (m, n, "dst")
    base = _src((65536, 4096), F32)
    with flag_gems.use_gems():
        out = base.t().contiguous()
    assert torch.equal(_bits(out), _bits(base.t().contiguous())), (4096,)
    # below 2^28, the excluded g = 256 m classes and m = 8192 stay tile
    for m, n in ((4096, 65000), (12288, 21000), (16384, 16385),
                 (8192, 32767)):
        assert not sm_copy._t2d_rows_ok(m, n), (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(base)), (m, n, "tile")


def test_t2d_rows_cliff_high_m_bits():
    """wave265: the 2^28 cliff band runs past the 20480 cap to m = 32512.

    g = 16: 20736x12946 1.45, 28928x9280 1.67, 32512x8257 2.43; g = 32:
    20992x12788 1.22, 32256x8323 1.20; g = 64: 21504x12484 1.15,
    29696x9040 1.17; g = 128: 22528x11916 1.10, 30720x8739 1.13;
    g = 256: 24576x10923 1.08, 28672x9363 1.14.  wave275 opens m = 32768
    on rows with BN = 8 (8192: 1941.3 -> 1288.9 ms, 1.51x); the
    below-2^28 neighbours stay tile.  Both public entries,
    NaN/inf/-inf/-0, bit for bit.
    """
    expect = {
        (20736, 12946): (5184, 16), (28928, 9280): (7232, 16),
        (32512, 8257): (8128, 16),
        (20992, 12788): (5248, 128), (32256, 8323): (8064, 128),
        (21504, 12484): (5376, 128), (29696, 9040): (7424, 128),
        (22528, 11916): (5632, 64), (30720, 8739): (7680, 64),
        (24576, 10923): (6144, 64), (28672, 9363): (7168, 64),
    }
    for (m, n), cfg in expect.items():
        assert sm_copy._t2d_rows_ok(m, n), (m, n)
        assert sm_copy._t2d_rows_cfg(m, 4) == cfg, (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(base)), (m, n, "dst")
    base = _src((8257, 32512), F32)
    with flag_gems.use_gems():
        out = base.t().contiguous()
    assert torch.equal(_bits(out), _bits(base.t().contiguous())), (32512,)
    for m, n in ((21504, 12000), (24576, 10500)):
        assert not sm_copy._t2d_rows_ok(m, n), (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(base)), (m, n, "tile")


def test_t2d_rows_cliff_pad_band_bits():
    """wave266: the tile cliff is the padded scratch buffer.

    The f32 tile route allocates a scratch buffer of ceil-to-pad-tile rows
    times (m rounded to the tile + 16) elements.  At >= 2^28 elements
    (with a 16K-element slack measured at 2048x130048) the allocator stops
    reusing it between calls and the tile pays page faults; the rows route
    allocates nothing.  Shapes whose raw m * n is below 2^28 but whose
    scratch is over join rows: 4096x65535 1.43, 4096x65280 1.43,
    1536x174760 1.68, 3584x74896 1.71, 2048x130048 1.45, 32512x8256 2.66,
    32256x8320 1.27.  Pad-under neighbours keep the tile: 1536x172928
    0.81, 3584x74496 0.81, 4096x49152 0.69, 32256x8192 0.87.  Both
    public entries, NaN/inf/-inf/-0, bit for bit.
    """
    expect = {
        (4096, 65535): (1024, 64), (1536, 174760): (384, 128),
        (3584, 74896): (896, 128), (32256, 8320): (8064, 128),
        (32512, 8256): (8128, 16), (21504, 12483): (5376, 128),
    }
    for (m, n), cfg in expect.items():
        assert sm_copy._t2d_rows_ok(m, n), (m, n)
        assert sm_copy._t2d_rows_cfg(m, 4) == cfg, (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(base)), (m, n, "dst")
    base = _src((65535, 4096), F32)
    with flag_gems.use_gems():
        out = base.t().contiguous()
    assert torch.equal(_bits(out), _bits(base.t().contiguous())), (4096,)
    for m, n in ((1536, 172928), (3584, 74496), (4096, 49152),
                 (32256, 8192), (4608, 57984)):
        assert not sm_copy._t2d_rows_ok(m, n), (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(base)), (m, n, "tile")


def test_t2d_rows_g16_high_m_band_bits():
    """wave268: f32 g = 16 above the 20480 cap runs rows for every n >= 768.

    Rows reads 2.2-2.3 ns/elem against the 512x64 padded tile's 2.6-2.8
    (20736x8000 1.19x, 28928x7000 1.21x, 30464x6000 1.19x, 21760x8000
    1.21x, 31488x8000 1.21x), and the m = 32512 non-aligned tile collapses
    to 4.8 ns/elem (32512x768 2.22x, 32512x2000 2.20x, 32512x8000 2.12x);
    aligned 32512x8192 still gains 1.12x.  g = 64 / 32 below the cliff
    (21504x8000 0.81, 32256x5000 0.85, 31744x6000 0.78) and n < 768 stay
    tile.  Both public entries, NaN/inf/-inf/-0, bit for bit.
    """
    expect = {
        (32512, 768): (8128, 16), (32512, 8000): (8128, 16),
        (32512, 8192): (8128, 16), (20736, 8000): (5184, 16),
        (28928, 7000): (7232, 16), (30464, 6000): (7616, 16),
    }
    for (m, n), cfg in expect.items():
        assert sm_copy._t2d_rows_ok(m, n), (m, n)
        assert sm_copy._t2d_rows_cfg(m, 4) == cfg, (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "dst")
    base = _src((8000, 32512), F32)
    with flag_gems.use_gems():
        out = base.t().contiguous()
    assert torch.equal(_bits(out), _bits(base.t().contiguous())), (32512,)
    for m, n in ((32512, 512), (21504, 8000), (31744, 6000),
                 (32256, 5000), (32768, 6000)):
        assert not sm_copy._t2d_rows_ok(m, n), (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "tile")


def test_t2d_rows_g16_cap40k_bits():
    """wave269: the f32 g = 16 above-20480 band runs to m = 40960.

    Rows reads 2.2-2.3 ns/elem against the tile's 2.6-2.9 under the pad
    cliff and 3.9-4.2 above it: 33024x768 1.24x, 33024x2000 1.19x,
    33024x8000 1.22x, 33024x8192 1.67x, 33536x8000 1.76x, 34048x8000
    1.71x, 34560x6000 1.20x, 35584x4000 1.22x, 36608x4000 1.18x,
    37632x4000 1.21x, 39680x3000 1.20x, 40704x3000 1.21x, 40704x4096
    1.16x.  wave270/271 extend the band through m = 524544; wave273
    through m = 1048576.  Both public entries, NaN/inf/-inf/-0, bit
    for bit.
    """
    expect = {
        (33024, 768): (8256, 16), (33024, 8000): (8256, 16),
        (33024, 8192): (8256, 16), (33536, 8000): (8384, 16),
        (34560, 6000): (8640, 16), (40704, 3000): (10176, 16),
        (40704, 4096): (10176, 16),
    }
    for (m, n), cfg in expect.items():
        assert sm_copy._t2d_rows_ok(m, n), (m, n)
        assert sm_copy._t2d_rows_cfg(m, 4) == cfg, (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "dst")
    base = _src((8000, 33024), F32)
    with flag_gems.use_gems():
        out = base.t().contiguous()
    assert torch.equal(_bits(out), _bits(base.t().contiguous())), (33024,)
    for m, n in ((1048832, 256),):
        assert not sm_copy._t2d_rows_ok(m, n), (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "tile")


def test_t2d_rows_g16_cap128k_bits():
    """wave270: the f32 g = 16 above-20480 band runs through m = 131072.

    Rows reads 2.13-2.26 ns/elem past 40960 and the tile is 2.63-8.91:
    41216x3000 1.19x, 41216x8000 1.75x, 42240x8000 1.75x, 48384x4000
    1.23x, 65280x2000 2.86x, 65280x8000 3.23x, 98048x2000 2.22x,
    130816x1024 1.39x, 130816x2000 4.04x.  wave271 extends the band
    through m = 524544; wave273 through m = 1048576.  Both public entries,
    NaN/inf/-inf/-0, bit for bit.
    """
    expect = {
        (41216, 3000): (10304, 16), (42240, 8000): (10560, 16),
        (48384, 4000): (12096, 16), (65280, 2000): (16320, 16),
        (98048, 2000): (24512, 16), (130816, 1024): (32704, 16),
    }
    for (m, n), cfg in expect.items():
        assert sm_copy._t2d_rows_ok(m, n), (m, n)
        assert sm_copy._t2d_rows_cfg(m, 4) == cfg, (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "dst")
    base = _src((3000, 41216), F32)
    with flag_gems.use_gems():
        out = base.t().contiguous()
    assert torch.equal(_bits(out), _bits(base.t().contiguous())), (41216,)
    for m, n in ((1048832, 256),):
        assert not sm_copy._t2d_rows_ok(m, n), (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "tile")


def test_t2d_rows_g16_cap512k_bits():
    """wave271: the f32 g = 16 above-20480 band runs through m = 524544.

    Rows reads 2.10-2.21 ns/elem past 131072 except in a narrow bad step
    around 2^18 (261888..262400: rows 5.2, tile 7.8-10.1) and 2^19
    (524032..524544: rows 5.8, tile 8.0-11.8); the tile is 2.5-4.0
    elsewhere.  wave272 moves the cfg to m/4 x 16 (BN = 8 on the 1 MiB
    stride steps): 131328x768 1.24x, 131328x1024 1.21x, 131328x2000 1.79x,
    131840x2000 1.90x, 164096x2000 1.86x, 196864x2000 1.86x, 261376x2000
    1.96x, 261888x768 1.95x, 262912x1024 1.83x, 327424x1024 1.90x,
    393472x1024 1.81x, 524032x768 2.03x, 524544x1024 1.38x.  m = 525056
    stays tile through wave272; wave273 runs the band through m = 1048576.
    Both public entries, NaN/inf/-inf/-0, bit for bit.
    """
    expect = {
        (131328, 1024): (32832, 16), (131840, 1024): (32960, 16),
        (164096, 1024): (41024, 16), (261376, 1024): (65344, 16),
        (261888, 768): (32736, 8), (262912, 1024): (65728, 16),
        (327424, 1024): (81856, 16), (524544, 1024): (65568, 8),
    }
    for (m, n), cfg in expect.items():
        assert sm_copy._t2d_rows_ok(m, n), (m, n)
        assert sm_copy._t2d_rows_cfg(m, 4) == cfg, (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "dst")
    base = _src((1024, 131328), F32)
    with flag_gems.use_gems():
        out = base.t().contiguous()
    assert torch.equal(_bits(out), _bits(base.t().contiguous())), (131328,)
    for m, n in ((1048832, 256),):
        assert not sm_copy._t2d_rows_ok(m, n), (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "tile")


def test_t2d_rows_g16_cap1m_bits():
    """wave273: the f32 g = 16 and g = 256 exact-stride bands run to 2^20.

    Fresh-process public-entry A/B (tile -> rows, ms): 525056x768 1645.8 ->
    485.7 (3.39x), 525056x1024 2124.7 -> 649.8 (3.27), 525568x1024 2122.0
    -> 644.4 (3.29), 526080x1024 2136.5 -> 644.0 (3.32), 526592x1024
    2133.0 -> 643.3 (3.32), 527104x1024 2136.4 -> 643.5 (3.32), 786176x768
    (3 MiB - 1 KiB bad stride) 6794.7 -> 1270.5 (5.35), 786432x768 (exact
    3 MiB) 6791.0 -> 1818.7 (3.73), 1048320x768 (4 MiB - 1 KiB) 9345.4 ->
    1565.4 (5.97), 1048576x768 (exact 4 MiB) 9965.2 -> 2362.8 (4.22).
    wave274 runs both bands through m = 2^21.  Both public entries,
    NaN/inf/-inf/-0, bit for bit.
    """
    expect = {
        (525056, 768): (131264, 16), (525568, 1024): (131392, 16),
        (786176, 768): (98272, 8), (786432, 768): (196608, 8),
        (1048320, 768): (131040, 8), (1048576, 768): (262144, 8),
    }
    for (m, n), cfg in expect.items():
        assert sm_copy._t2d_rows_ok(m, n), (m, n)
        assert sm_copy._t2d_rows_cfg(m, 4) == cfg, (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "dst")
        del base, dst, ref
    base = _src((1024, 525056), F32)
    with flag_gems.use_gems():
        out = base.t().contiguous()
    assert torch.equal(_bits(out), _bits(base.t().contiguous())), (525056,)
    for m, n in ((1048832, 256),):
        assert not sm_copy._t2d_rows_ok(m, n), (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "tile")


def _same_bits_blocked(dst_t, base):
    """Bit-exact compare of a column-major destination against base, blocked.

    Keeps the transient int view to one MiB of elements, so the 2^21 shapes
    never hold a second full plane next to dst and base.
    """
    n, m = base.shape
    it = torch.int16 if base.element_size() == 2 else torch.int32
    bi = max(1, (1 << 20) // max(1, m))
    bj = max(1, (1 << 20) // max(1, bi))
    for i0 in range(0, n, bi):
        i1 = min(n, i0 + bi)
        for j0 in range(0, m, bj):
            j1 = min(m, j0 + bj)
            a = dst_t[j0:j1, i0:i1].contiguous().view(it)
            b = base.T[j0:j1, i0:i1].contiguous().view(it)
            if not torch.equal(a, b):
                return False
    return True


def test_t2d_rows_g16_cap2m_bits():
    """wave274: the f32 g = 16 and g = 256 exact-stride bands run to 2^21.

    Fresh-process public-entry A/B (tile -> rows, ms): 1048832x768 (4 MiB
    + 1 KiB bad stride) 3269.1 -> 1683.7 (1.94x), 1048832x1024 8641.2 ->
    2057.3 (4.20), 1049344x768 3234.5 -> 968.8 (3.34), 1052416x768 3229.2
    -> 957.3 (3.37), 1310720x768 (exact 5 MiB) 11316.8 -> 2920.1 (3.88),
    1572864x768 (exact 6 MiB) 35423.7 -> 3497.7 (10.13), 1572864x1024
    50059.7 -> 4645.3 (10.78), 2097152x768 (exact 8 MiB) 46761.4 ->
    4662.9 (10.03).  m past 2^21 stays tile.  Both public entries,
    NaN/inf/-inf/-0, bit for bit.
    """
    expect = {
        (1048832, 768): (131104, 8), (1049344, 768): (262336, 16),
        (1310720, 768): (327680, 8), (1572864, 768): (393216, 8),
        (2097152, 768): (524288, 8),
    }
    for (m, n), cfg in expect.items():
        assert sm_copy._t2d_rows_ok(m, n), (m, n)
        assert sm_copy._t2d_rows_cfg(m, 4) == cfg, (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert _same_bits_blocked(dst.t(), base), (m, n, "dst")
        del base, dst
    base = _src((768, 1048832), F32)
    with flag_gems.use_gems():
        out = base.t().contiguous()
    assert _same_bits_blocked(out, base), (1048832, "src")
    del base, out
    for m, n in ((1048576, 512),):
        assert not sm_copy._t2d_rows_ok(m, n), (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "tile")


def test_t2d_rows_cliff_big_g_bits():
    """wave275: the 2^28 cliff band above m = 32512 opens g = 32/64/128/256.

    Fresh-process public-entry A/B (tile -> rows, ms): 32768x8192 (g = 256)
    1941.3 -> 1288.9 (1.51x), 49152x5462 1108.9 -> 1025.7 (1.08),
    65536x4096 2298.0 -> 1233.4 (1.86), 131072x2048 2462.4 -> 890.0 (2.77),
    516608x1024 (g = 32) 2106.8 -> 1283.9 (1.64), 517632x1024 2112.6 ->
    1301.0 (1.62), 516608x768 1620.5 -> 966.1 (1.68), 517120x1024 (g = 64)
    2020.3 -> 1295.9 (1.56), 518144x1024 (g = 128) 2044.3 -> 1542.1 (1.33),
    516096x1024 (g = 256) 2099.1 -> 1541.6 (1.36), 520192x1024 2027.2 ->
    1545.2 (1.31).  Below the cliff (254464x1024, 33792x7936) and n = 512
    stay tile.  Both public entries, NaN/inf/-inf/-0, bit for bit.
    """
    expect = {
        (32768, 8192): (8192, 8), (65536, 4096): (16384, 8),
        (516608, 1024): (129152, 16), (517120, 1024): (129280, 8),
        (518144, 1024): (129536, 8), (516096, 1024): (129024, 8),
    }
    for (m, n), cfg in expect.items():
        assert sm_copy._t2d_rows_ok(m, n), (m, n)
        assert sm_copy._t2d_rows_cfg(m, 4) == cfg, (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert _same_bits_blocked(dst.t(), base), (m, n, "dst")
        del base, dst
    base = _src((768, 516608), F32)
    with flag_gems.use_gems():
        out = base.t().contiguous()
    assert _same_bits_blocked(out, base), (516608, "src")
    del base, out
    for m, n in ((516608, 512), (254464, 1024), (33792, 7936)):
        assert not sm_copy._t2d_rows_ok(m, n), (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "tile")
        del base, dst, ref


def test_t2d_rows_g8_high_bits():
    """wave276: f32 g = 8 above m = 4096 takes rows for n >= 768, n < 4m.

    Public-entry A/B against the tile (tile -> rows, ms):
    32896x1024 1.7x, 65664x1024 1.8x, 32896x8192 1.4x, 32896x16384 1.2x,
    262016x1024 3.1x, 393344x1024 2.6x.  BN 16 under n = 12288, BN 64
    above; the 512 KiB-multiple stride window above 2^17 takes BN 8.
    n = 512 stays tile; 32896 past 4m stays tile (the wide band below
    20480 is covered by test_t2d_rows_g8_wide_bits).  Both public entries,
    NaN/inf/-inf/-0, bit for bit.
    """
    expect = {
        (4992, 1024): (1248, 16), (32896, 1024): (8224, 16),
        (65664, 1024): (16416, 16), (32896, 8192): (8224, 16),
        (32896, 12288): (8224, 64), (32896, 16384): (8224, 64),
        (131200, 1024): (32800, 8), (130944, 1024): (32736, 16),
        (262016, 1024): (65504, 8), (262272, 1024): (65568, 8),
        (393344, 1024): (98336, 8),
    }
    for (m, n), cfg in expect.items():
        assert sm_copy._t2d_rows_g(m, 4) == 8, (m, n)
        assert sm_copy._t2d_rows_ok(m, n), (m, n)
        assert sm_copy._t2d_rows_cfg(m, 4, 4, n) == cfg, (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert _same_bits_blocked(dst.t(), base), (m, n, "dst")
        del base, dst
    base = _src((1024, 32896), F32)
    with flag_gems.use_gems():
        out = base.t().contiguous()
    assert _same_bits_blocked(out, base), (32896, "src")
    del base, out
    for m, n in ((4224, 512), (32896, 512)):
        assert not sm_copy._t2d_rows_ok(m, n), (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "tile")
        del base, dst, ref


def test_t2d_rows_g8_wide_bits():
    """wave277: f32 g = 8 below 20480 also takes rows past 4m.

    Public-entry A/B vs the tile (interleaved, min of 2x2, bit exact,
    ms -> x): 4224x16896 1.05, 4224x32768 1.16, 4224x131072 1.14,
    4992x19968 1.06, 6272x25088 1.07, 7552x30208 1.07, 8320x33280
    1.06, 8320x65536 1.17, 12416x49664 1.07, 12416x65536 1.17,
    16512x66048 1.08 (tile 2.48-2.73 ns/elem, rows 2.31-2.38).  Cfg stays
    m/4 x 64 (n >= 4m > 12288).  n = 512 and 32896 past 4m stay tile.
    Both public entries, NaN/inf/-inf/-0, bit for bit.
    """
    expect = {
        (4224, 16896): (1056, 64), (4224, 32768): (1056, 64),
        (8320, 33280): (2080, 64), (8320, 65536): (2080, 64),
        (12416, 49664): (3104, 64),
    }
    for (m, n), cfg in expect.items():
        assert sm_copy._t2d_rows_g(m, 4) == 8, (m, n)
        assert sm_copy._t2d_rows_ok(m, n), (m, n)
        assert sm_copy._t2d_rows_cfg(m, 4, 4, n) == cfg, (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert _same_bits_blocked(dst.t(), base), (m, n, "dst")
        del base, dst
    base = _src((16896, 4224), F32)
    with flag_gems.use_gems():
        out = base.t().contiguous()
    assert _same_bits_blocked(out, base), (4224, "src")
    del base, out
    for m, n in ((4224, 512), (32896, 512)):
        assert not sm_copy._t2d_rows_ok(m, n), (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "tile")
        del base, dst, ref


def test_t2d_rows_g256_m16384_bits():
    """wave279: f32 g = 256 at m = 16384 joins the cliff band on aligned n
    and m = 8192 switches to BN 32.

    Fresh-process public-entry A/B (ms): 16384x16384 tile -> rows 1.46 ->
    1.11 (1.31x), 16384x32768 2.92 -> 2.23 (1.30), 16384x49152 4.30 -> 3.48
    (1.24), 16384x65536 7.14 -> 4.72 (1.51); 8192x32768 BN 64 -> BN 32
    1.39 -> 1.14 (1.22), 8192x49152 2.30 -> 1.71 (1.35), 8192x65536 3.18 ->
    2.28 (1.40).  16384x20000 (tile 4.02 vs rows 4.18) and 16384x40000
    (3.91 vs 4.27) stay tile on n % 512 != 0; 16384x16000 stays tile below
    the cliff.  Both public entries, NaN/inf/-inf/-0, bit for bit.
    """
    for m, n, cfg in ((8192, 32768, (2048, 32)),
                      (16384, 16384, (4096, 32))):
        assert sm_copy._t2d_rows_g(m, 4) == 256, (m, n)
        assert sm_copy._t2d_rows_ok(m, n), (m, n)
        assert sm_copy._t2d_rows_cfg(m, 4, 4, n) == cfg, (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert _same_bits_blocked(dst.t(), base), (m, n, "dst")
        del base, dst
    base = _src((16384, 16384), F32)
    with flag_gems.use_gems():
        out = base.t().contiguous()
    assert _same_bits_blocked(out, base), (16384, "src")
    del base, out
    for m, n in ((16384, 20000), (16384, 40000), (16384, 16000),
                 (16384, 65025), (16384, 65568)):
        assert not sm_copy._t2d_rows_ok(m, n), (m, n)


def test_t2d_rows_g256_exact_stride_bits():
    """wave272: f32 g = 256 at exact 1 MiB source row strides takes rows.

    The stride m*4 = k * 1 MiB puts every lane of a load on one L1 set, so
    the 32-lane launch collapses (262144x1024 tile 9.86, rows BN 32 6.75;
    524288x1024 rows BN 32 7.05) and the tile is slower still.  BN = 8
    reads 2.91-2.97 (262144x1024) and 2.90-2.93 (524288x1024) with
    m/4 x 8; n = 512 and 767 stay tile.  Both public entries,
    NaN/inf/-inf/-0, bit for bit.
    """
    for m, n, cfg in ((262144, 1024, (65536, 8)),
                      (524288, 768, (131072, 8))):
        assert sm_copy._t2d_rows_ok(m, n), (m, n)
        assert sm_copy._t2d_rows_cfg(m, 4) == cfg, (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "dst")
    base = _src((1024, 262144), F32)
    with flag_gems.use_gems():
        out = base.t().contiguous()
    assert torch.equal(_bits(out), _bits(base.t().contiguous())), (262144,)
    assert not sm_copy._t2d_rows_ok(262144, 512)
    assert not sm_copy._t2d_rows_ok(262144, 767)


def test_t2d_rows_f32_g16_high_bits():
    """wave256: f32 same-width g = 16 above m = 2048 takes the rows kernel.

    The padded 512x64 tile keeps its slow destination store on every
    n % 512 != 0; rows wins there through m = 7936 (BM = m/4 x 32 to
    m = 2816, m/8 x 32 above; m <= 2816 capped at n <= 14336).  Aligned
    n % 512 == 0 takes rows only for 4352 <= m <= 6400.  wave257
    extends the cap to m = 16384 (measured to 16128), where the tile
    cliff puts both aligned and non-aligned n on rows at m/8 x 32.
    wave259 raises the shared cap to 20480.
    Both public entries, NaN/inf/-inf/-0 sources, bit for bit.
    """
    expect = {
        (2304, 9248): (576, 32), (2304, 14080): (576, 32),
        (2816, 11296): (704, 32), (2816, 13056): (704, 32),
        (3328, 13344): (416, 32), (3840, 15392): (480, 32),
        (4352, 17408): (544, 32), (4352, 17440): (544, 32),
        (4352, 17407): (544, 32),
        (4864, 19488): (608, 32), (5376, 21760): (672, 32),
        (6400, 25600): (800, 32), (6912, 27680): (864, 32),
        (7424, 29728): (928, 32), (7936, 31776): (992, 32),
        (8448, 33792): (1056, 32), (8448, 33824): (1056, 32),
        (8960, 35840): (1120, 32), (8960, 35872): (1120, 32),
        (9472, 37920): (1184, 32), (10496, 42016): (1312, 32),
    }
    for (m, n), cfg in expect.items():
        assert sm_copy._t2d_rows_ok(m, n), (m, n)
        assert sm_copy._t2d_rows_cfg(m, 4) == cfg, (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "dst")
        with flag_gems.use_gems():
            out = base.t().contiguous()
        assert torch.equal(_bits(out), _bits(base.t().contiguous())), (m, n, "src")
    # aligned n with m < 4352 or m > 6400, the m <= 2816 n cap and the
    # aligned m > 6400 classes stay on the tile (wave262: n < 4m for
    # 4352..7936 now takes rows in test_t2d_rows_g16_mid_band_bits)
    for m, n in ((2304, 9216), (2816, 11264), (3328, 13312), (3840, 15360),
                 (2304, 14368), (2816, 14592)):
        assert not sm_copy._t2d_rows_ok(m, n), (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "tile")
    for m, n in ((6912, 27648), (7424, 29696), (7936, 31744),
                 (22528, 90112), (2560, 10256),
                 (3072, 12304), (3584, 14352)):
        assert not sm_copy._t2d_rows_ok(m, n), (m, n)
    # non-16-aligned n follows the same class (n % 512 != 0)
    assert sm_copy._t2d_rows_ok(2304, 9217) and sm_copy._t2d_rows_ok(2304, 9224)
    assert sm_copy._t2d_rows_ok(4352, 17424)
    # the same rule rides one launch per slab
    s, m, n = 2, 2304, 9248
    base = _src((s, n, m), F32)
    dst = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F32)
    ref = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F32)
    ref.copy_(base)
    assert sm_copy._t2d_plan(dst, base) == (s, m, n)
    with flag_gems.use_gems():
        dst.zero_()
        dst.copy_(base)
    assert torch.equal(_bits(dst), _bits(ref))


def test_t2d_rows_f32_high_g_bits():
    """wave258: f32 same-width g = 32/64/128/256 above m = 8192 take rows.

    One shape per class at n = 4m + 32 on the shipped cfg (m/4 x 128 for
    g = 32/64, m/4 x 64 for g = 128/256); the 8192 boundary and the 16384
    g = 256 aligned/non-aligned split are pinned in the gate test.  Both
    public entries, NaN/inf/-inf/-0 sources, bit for bit.
    """
    expect = {
        (8704, 34848): (2176, 128),
        (9216, 36896): (2304, 128),
        (10240, 40992): (2560, 64),
        (12288, 49184): (3072, 64),
    }
    for (m, n), cfg in expect.items():
        assert sm_copy._t2d_rows_ok(m, n), (m, n)
        assert sm_copy._t2d_rows_cfg(m, 4) == cfg, (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "dst")
        with flag_gems.use_gems():
            out = base.t().contiguous()
        assert torch.equal(_bits(out), _bits(base.t().contiguous())), (m, n, "src")


def test_t2d_rows_32cast_bits():
    """wave246: f32 -> f16/bf16 narrowing casts take the dedicated gate.

    g <= 4 in 96..2048 uses BM = m/4, BN = 128; power-of-two m = 128/256/512
    keep 32x256 and m = 1024 uses 256x128; 384/640/768/896, g = 8 above 1024
    and 2048 stay on the cast tile.  wave255 extends the g = 16 class to
    m = 7424 (BM = m/8, BN = 256 above 6400; m/4 x 32 through 6400).  Both
    public entries, NaN/inf/-inf/-0 sources, bit for bit.
    """
    shapes = ((96, 4096), (128, 4096), (192, 4096), (256, 4096),
              (320, 4096), (448, 4096), (512, 8192), (704, 4096),
              (960, 4096), (1024, 4096), (1088, 8192), (1280, 8192),
              (1536, 8192), (2080, 8320), (2336, 9344), (3008, 12032),
              (4128, 16512), (2304, 9216), (2816, 11264), (2560, 10240),
              (3072, 12288), (6912, 27648), (7424, 29696))
    for ddt in (F16, BF16):
        for m, n in shapes:
            assert sm_copy._t2d_rows32cast_ok(m, n), (m, n)
            base = _src((n, m), F32)
            dst = torch.empty_strided((n, m), (1, n), dtype=ddt)
            ref = torch.empty_strided((n, m), (1, n), dtype=ddt)
            ref.copy_(base)
            with flag_gems.use_gems():
                dst.zero_()
                dst.copy_(base)
            assert torch.equal(_bits(dst), _bits(ref)), (ddt, m, n, "dst")
            ref2 = base.t().to(ddt)
            out = torch.empty(m, n, dtype=ddt)
            with flag_gems.use_gems():
                out.zero_()
                out.copy_(base.t())
            assert torch.equal(_bits(out), _bits(ref2)), (ddt, m, n, "src")
    for m, n in ((384, 4096), (640, 4096), (768, 8192), (896, 4096),
                 (1152, 8192), (1408, 8192), (1664, 8192), (1920, 8192),
                 (2048, 8192), (2176, 8704), (2944, 11776),
                 (7936, 31744)):
        assert not sm_copy._t2d_rows32cast_ok(m, n), (m, n)
        base = _src((n, m), F32)
        dst = torch.empty_strided((n, m), (1, n), dtype=F16)
        ref = torch.empty_strided((n, m), (1, n), dtype=F16)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "tile")
    s, m, n = 2, 192, 4096
    base = _src((s, n, m), F32)
    dst = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F16)
    ref = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F16)
    ref.copy_(base)
    assert sm_copy._t2d_plan(dst, base) == (s, m, n)
    with flag_gems.use_gems():
        dst.zero_()
        dst.copy_(base)
    assert torch.equal(_bits(dst), _bits(ref))


def test_t2d_rows_16bit_bits():
    """wave244's 16-bit small-m rows launches through both public entries.

    m a multiple of 32 with g = gcd(m/32, 256) <= 2 takes BM = 64, BN = 256
    (32x256 for m = 96); m a multiple of 128 keeps the 16-bit tile.  Every
    source carries NaN, inf, -inf and -0.
    """
    expect = {
        (96, 4096): (32, 256), (160, 4096): (64, 256),
        (192, 4096): (64, 256), (224, 8192): (64, 256),
        (288, 4096): (64, 256), (320, 8192): (64, 256),
        (352, 4096): (64, 256),
    }
    for dt in (F16, BF16):
        for (m, n), cfg in expect.items():
            assert sm_copy._t2d_rows16_ok(m, n), (m, n)
            assert sm_copy._t2d_rows_cfg(m, 2) == cfg, (m, n)
            base = _src((n, m), dt)          # dense (N, M)
            dst = torch.empty_strided((n, m), (1, n), dtype=dt)
            ref = torch.empty_strided((n, m), (1, n), dtype=dt)
            ref.copy_(base)
            with flag_gems.use_gems():
                dst.zero_()
                dst.copy_(base)
            assert torch.equal(_bits(dst), _bits(ref)), (dt, m, n, "dst")
            with flag_gems.use_gems():
                out = base.t().contiguous()
            assert torch.equal(_bits(out), _bits(base.t().contiguous())), (
                dt, m, n, "src")
    # g >= 8 stays on the tile and remains bit-exact
    for m, n in ((128, 4096), (256, 4096), (512, 4096), (768, 8192),
                 (1024, 4096), (1536, 4096)):
        assert not sm_copy._t2d_rows16_ok(m, n)
        base = _src((n, m), F16)
        dst = torch.empty_strided((n, m), (1, n), dtype=F16)
        ref = torch.empty_strided((n, m), (1, n), dtype=F16)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "dst")
    # the same rule rides one launch per slab
    s, m, n = 2, 192, 4096
    base = _src((s, n, m), F16)
    dst = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F16)
    ref = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F16)
    ref.copy_(base)
    assert sm_copy._t2d_plan(dst, base) == (s, m, n)
    with flag_gems.use_gems():
        dst.zero_()
        dst.copy_(base)
    assert torch.equal(_bits(dst), _bits(ref))
    # f16/bf16 casts of the same width go through the rows route too
    m, n = 192, 4096
    base = _src((n, m), F16)
    dst = torch.empty_strided((n, m), (1, n), dtype=BF16)
    ref = torch.empty_strided((n, m), (1, n), dtype=BF16)
    ref.copy_(base)
    with flag_gems.use_gems():
        dst.zero_()
        dst.copy_(base)
    assert torch.equal(_bits(dst), _bits(ref)), ("f16->bf16", m, n)


def test_t2d_rows_16bit_large_m_bits():
    """wave245: 16-bit rows above the small-m band (BM = m/4, BN = 128).

    Both public entries, f16 and bf16, sources carrying NaN/inf/-inf/-0; the
    g >= 8 classes keep the tile.
    """
    shapes = ((384, 8192), (416, 4096), (544, 8192), (640, 4096),
              (1152, 4096), (2336, 4096))
    for dt in (F16, BF16):
        for m, n in shapes:
            assert sm_copy._t2d_rows16_ok(m, n), (m, n)
            assert sm_copy._t2d_rows_cfg(m, 2) == (m // 4, 128), (m, n)
            base = _src((n, m), dt)          # dense (N, M)
            dst = torch.empty_strided((n, m), (1, n), dtype=dt)
            ref = torch.empty_strided((n, m), (1, n), dtype=dt)
            ref.copy_(base)
            with flag_gems.use_gems():
                dst.zero_()
                dst.copy_(base)
            assert torch.equal(_bits(dst), _bits(ref)), (dt, m, n, "dst")
            with flag_gems.use_gems():
                out = base.t().contiguous()
            assert torch.equal(_bits(out), _bits(base.t().contiguous())), (
                dt, m, n, "src")
    for m, n in ((512, 4096), (768, 4096), (1024, 4096),
                 (1536, 4096), (2048, 4096)):
        assert not sm_copy._t2d_rows16_ok(m, n)
        base = _src((n, m), F16)
        dst = torch.empty_strided((n, m), (1, n), dtype=F16)
        ref = torch.empty_strided((n, m), (1, n), dtype=F16)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "dst")
    s, m, n = 2, 832, 4096
    base = _src((s, n, m), F16)
    dst = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F16)
    ref = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F16)
    ref.copy_(base)
    assert sm_copy._t2d_plan(dst, base) == (s, m, n)
    with flag_gems.use_gems():
        dst.zero_()
        dst.copy_(base)
    assert torch.equal(_bits(dst), _bits(ref))


def test_t2d_rows_16bit_same_wide_bits():
    """wave249: same-width 16-bit g = 8 and g = 16 rows classes.

    m = 1280/1792 and every g = 8 class above 2048 take m/4 x 64 at n >= 128;
    wave252 gives m = 768 the single-slab 96 <= n <= 384 band on the same
    m/4 x 64 cfg (outside it m = 768 stays on the tile).  The g = 16 classes
    take m/4 x 32 in the small-n band (m = 1536: n < 2048 and single-slab;
    above 2048: n < 2048) and wave250 extends that band to 2048 <= n < 4096
    for every m >= 4608; wave251 adds the n % 32 == 0 / n % 256 != 0 stride
    class (2048 <= n <= 3200 on m = 2560/3584, no cap above m = 4608).
    """
    expect = {
        (1280, 4096): (320, 64), (1792, 8192): (448, 64),
        (768, 96): (192, 64), (768, 128): (192, 64),
        (768, 192): (192, 64), (768, 320): (192, 64),
        (768, 384): (192, 64),
        (2304, 4096): (576, 64), (4864, 1024): (1216, 64),
        (6400, 2048): (1600, 64), (7936, 256): (1984, 16),
        (1536, 1024): (384, 32), (2560, 512): (640, 32),
        (4608, 1792): (1152, 16), (7680, 1792): (1920, 16),
        (4608, 2048): (1152, 32), (4608, 2176): (1152, 16),
        (5632, 3584): (1408, 32), (6656, 3072): (1664, 32),
        (7680, 2048): (1920, 32),
        (2560, 2112): (640, 32), (2560, 2176): (640, 32),
        (2560, 3200): (640, 32), (3584, 2112): (896, 16),
        (3584, 2432): (896, 16), (3584, 3200): (896, 16),
        (4608, 4128): (1152, 16), (6656, 4224): (1664, 16),
    }
    for dt in (F16, BF16):
        for (m, n), cfg in expect.items():
            assert sm_copy._t2d_rows16_ok(m, n), (m, n)
            assert sm_copy._t2d_rows_cfg(m, 2, 2, n) == cfg, (m, n)
            base = _src((n, m), dt)
            dst = torch.empty_strided((n, m), (1, n), dtype=dt)
            ref = torch.empty_strided((n, m), (1, n), dtype=dt)
            ref.copy_(base)
            with flag_gems.use_gems():
                dst.zero_()
                dst.copy_(base)
            assert torch.equal(_bits(dst), _bits(ref)), (dt, m, n, "dst")
            out = base.t().contiguous()
            with flag_gems.use_gems():
                got = base.t().contiguous()
            assert torch.equal(_bits(got), _bits(out)), (dt, m, n, "src")
    for m, n in ((768, 64), (768, 80), (768, 416), (768, 448),
                 (768, 1024), (768, 4096), (1536, 2048), (2560, 2048),
                 (2560, 2050), (2560, 2304), (2560, 4096), (3072, 4096),
                 (1024, 4096), (2304, 64), (4608, 4096), (4608, 5120),
                 (6656, 8192), (7680, 4608), (3584, 4128)):
        assert not sm_copy._t2d_rows16_ok(m, n)
        base = _src((n, m), F16)
        dst = torch.empty_strided((n, m), (1, n), dtype=F16)
        ref = torch.empty_strided((n, m), (1, n), dtype=F16)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "tile")
    for s, m, n in ((2, 2304, 1024), (2, 1280, 1024), (2, 768, 256),
                    (2, 768, 1024), (2, 4608, 512), (2, 1536, 1024),
                    (2, 4608, 2048), (2, 4608, 2176), (2, 7680, 3584),
                    (2, 4608, 4096), (2, 2560, 2176), (2, 3584, 3200),
                    (2, 4608, 4128)):
        base = _src((s, n, m), F16)
        dst = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F16)
        ref = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F16)
        ref.copy_(base)
        assert sm_copy._t2d_plan(dst, base) == (s, m, n)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (s, m, n)


def test_t2d_rows_16bit_g8_high_bits():
    """wave278: same-width 16-bit g = 8 above the 8192 cap runs rows.

    Public-entry cfg grid, min of 2x2 (ns/elem, tile -> rows): 8448x1024
    1.49 -> 1.40, 8448x16384 1.74 -> 1.47, 8448x32768 1.93 -> 1.73,
    33024x1024 1.51 -> 1.36, 33024x16384 1.76 -> 1.43, 33024x32768
    1.93 -> 1.69, 131328x1024 1.55 -> 1.43, 1049344x1024 4.03 -> 2.02.
    Small n takes BN 16 (8448x128 2.03 -> 1.29, 8448x512 1.48 -> 1.33);
    the bad-stride windows take BN 8 (262400x1024 4.84 -> 2.54, 524544x1024
    6.21 -> 1.90, 525056x1024 3.52 -> 2.06, 262400x4096 4.85 -> 2.01).
    n < 128 and past 2^21 stay tile; 262912x1024 (512 KiB + 1536 B) keeps
    BN 64.  Both public entries, NaN/inf/-inf/-0, bit for bit.

    wave280: at 1024 <= n <= 8192 the BN 64 arm reads 1.36-1.57 ns/elem when
    n % 512 != 0 and BN 16 reads 1.05-1.16 (65792x1088 1.30x, 65792x1280
    1.19, 131328x1088 1.37, 131328x1025 1.35, 33024x1088 1.28, 8448x2112
    1.09); n % 512 == 0 stays BN 64 (1536/2048/4096 1.00) and so does
    n > 8192 (8256/16448 1.00).  n = 1024 takes BN 16 from m = 65536 up
    (65792 1.11, 131328 1.16, 262912 1.05; 41216/33024 1.00, 8448 0.99).
    """
    expect = {
        (8448, 1024): (2112, 64), (8448, 128): (2112, 16),
        (8448, 512): (2112, 16), (33024, 1024): (8256, 64),
        (33024, 16384): (8256, 64), (131328, 1024): (32832, 16),
        (262400, 1024): (65600, 8), (524544, 1024): (131136, 8),
        (525056, 1024): (131264, 8), (262400, 4096): (65600, 8),
        (65792, 1088): (16448, 16), (65792, 8000): (16448, 16),
        (65792, 1024): (16448, 16), (131328, 1025): (32832, 16),
        (8448, 2112): (2112, 16), (33024, 1088): (8256, 16),
        (65792, 1536): (16448, 64), (65792, 2048): (16448, 64),
        (65792, 8256): (16448, 16), (65792, 10304): (16448, 16),
        (65792, 12352): (16448, 16), (65792, 13312): (16448, 64),
        (65792, 14400): (16448, 64),
    }
    for dt in (F16, BF16):
        for (m, n), cfg in expect.items():
            assert sm_copy._t2d_rows_g(m, 2) == 8, (m, n)
            assert sm_copy._t2d_rows16_ok(m, n), (m, n)
            assert sm_copy._t2d_rows_cfg(m, 2, 2, n) == cfg, (m, n)
            base = _src((n, m), dt)
            dst = torch.empty_strided((n, m), (1, n), dtype=dt)
            with flag_gems.use_gems():
                dst.zero_()
                dst.copy_(base)
            assert _same_bits_blocked(dst.t(), base), (dt, m, n, "dst")
            del base, dst
    base = _src((16384, 33024), F16)
    with flag_gems.use_gems():
        out = base.t().contiguous()
    assert _same_bits_blocked(out, base), (33024, "src")
    del base, out
    for m, n in ((8448, 64), (8448, 96), (2097408, 128)):
        assert not sm_copy._t2d_rows16_ok(m, n), (m, n)
        base = _src((n, m), F16)
        dst = torch.empty_strided((n, m), (1, n), dtype=F16)
        ref = torch.empty_strided((n, m), (1, n), dtype=F16)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "tile")
        del base, dst, ref


def test_t2d_rows_16bit_in_gate_bits():
    """wave281: same-width 16-bit gate interior g = 8 / g = 16 BN 16 arms.

    Kernel repeats, one process per shape, min of 3 rounds (ns/elem).
    g = 16 (m/4 x 32 -> m/4 x 16) from m = 3584: the n % 512 != 0 arm wins
    1.34-1.58 against 1.62-1.70 (3584x1088 1.53 vs 1.69, 4608x1088 1.42 vs
    1.66, 5632x1088 1.40 vs 1.65, 6656x1088 1.34 vs 1.63, 7680x1088 1.35 vs
    1.62, 3584x2112 1.56 vs 1.70, 6656x8000 1.47 vs 1.69, 6656x12352 1.64 vs
    1.72), n <= 1024 wins too (6656x256 1.33 vs 1.64, 6656x512 1.42 vs 1.62,
    4608x1024 1.52 vs 1.64, 5632x1024 1.51 vs 1.66) and the arm fades past
    12800 (12928 1.66 vs 1.71, 13184 1.71 vs 1.72).  Aligned n >= 1536 stays
    BN 32 (2048 1.92 vs 1.67, 4096 2.71 vs 1.73, 8192 1.87 vs 1.72, 12288
    1.97 vs 1.72); m = 1536/2560 stay BN 32 (2560x1088 1.92 vs 1.74).
    g = 8 (m/4 x 64 -> m/4 x 16) from m = 5376, 1024 <= n <= 8192 and
    n % 512 != 0 (5376x1088 1.36 vs 1.46, 5888x2112 1.37 vs 1.46, 6912x1088
    1.32 vs 1.48, 7936x1088 1.33 vs 1.46, 7936x2112 1.31 vs 1.43); m = 4864
    and aligned n or n outside 1024..8192 stay BN 64 (7936x1024 1.45 vs 1.41,
    7936x4096 2.71 vs 1.44, 7936x8256 1.44 vs 1.47).
    """
    expect = {
        (3584, 1088): (896, 16), (4608, 1024): (1152, 16),
        (5632, 2112): (1408, 16), (6656, 512): (1664, 16),
        (7680, 1088): (1920, 16), (6656, 8000): (1664, 16),
        (6656, 12352): (1664, 16),
        (6656, 2048): (1664, 32), (6656, 1536): (1664, 32),
        (2560, 1088): (640, 32), (1536, 1088): (384, 32),
        (5376, 1088): (1344, 16), (5888, 2112): (1472, 16),
        (6912, 1088): (1728, 16), (7936, 2112): (1984, 16),
        (4864, 1088): (1216, 64), (7936, 1024): (1984, 64),
        (7936, 4096): (1984, 64), (7936, 8256): (1984, 64),
        (6912, 768): (1728, 16), (5376, 256): (1344, 16),
        (5376, 512): (1344, 16), (6400, 512): (1600, 16),
        (6400, 768): (1600, 16), (7936, 640): (1984, 16),
        (7936, 768): (1984, 16),
    }
    for dt in (F16, BF16):
        for (m, n), cfg in expect.items():
            assert sm_copy._t2d_rows16_ok(m, n), (m, n)
            assert sm_copy._t2d_rows_cfg(m, 2, 2, n) == cfg, (m, n)
            base = _src((n, m), dt)
            dst = torch.empty_strided((n, m), (1, n), dtype=dt)
            with flag_gems.use_gems():
                dst.zero_()
                dst.copy_(base)
            assert _same_bits_blocked(dst.t(), base), (dt, m, n, "dst")
            del base, dst
    for m, n in ((7936, 1088), (3584, 2112), (6656, 512)):
        base = _src((n, m), F16)
        with flag_gems.use_gems():
            out = base.t().contiguous()
        assert _same_bits_blocked(out, base), (m, n, "src")
        del base, out


def test_t2d_rows_16bit_g8_wave283_bits():
    """wave283: high-band g = 8 unaligned arm to n = 12352; in-gate g = 8
    (m >= 5376) BN 16 below n = 1024 as well.

    Sequential kernel grid, one process per shape, min of 3 rounds (ns/elem,
    BN 64 -> BN 16): 33024x8320 1.40 -> 1.20, 33024x10304 1.42 -> 1.30,
    33024x12352 1.43 -> 1.41, 33024x14400 1.43 -> 1.51; 65792x8320 1.39 ->
    1.15, 65792x10304 1.41 -> 1.25, 65792x12352 1.41 -> 1.36, 65792x14400
    1.43 -> 1.45.  Aligned n stays BN 64 (33024x8192 1.41 vs 1.74, 33024x8704
    1.42 vs 1.63, 33024x6144 1.40 vs 2.10, 65792x8192 1.40 vs 1.45).  In-gate
    small n: 5376x256 1.44 -> 1.36, 5376x512 1.44 -> 1.37, 6400x768 1.41 ->
    1.32, 6912x768 1.41 -> 1.34, 7936x768 1.40 -> 1.34; m = 4864 stays BN 64
    (4864x512 1.41 vs 1.44, 4864x1088 1.48 vs 1.40 is not taken yet).
    Both entries, NaN/inf/-inf/-0, bit for bit.
    """
    expect = {
        (65792, 8320): (16448, 16), (65792, 10304): (16448, 16),
        (65792, 12352): (16448, 16), (33024, 8320): (8256, 16),
        (33024, 10304): (8256, 16), (33024, 12352): (8256, 16),
        (5376, 256): (1344, 16), (5376, 512): (1344, 16),
        (6400, 512): (1600, 16), (6400, 768): (1600, 16),
        (6912, 768): (1728, 16), (7936, 640): (1984, 16),
        (7936, 768): (1984, 16),
        (65792, 8192): (16448, 64), (65792, 13312): (16448, 64),
        (65792, 14400): (16448, 64), (33024, 8704): (8256, 64),
        (33024, 13312): (8256, 64), (4864, 512): (1216, 64),
        (4864, 1088): (1216, 64), (7936, 1024): (1984, 64),
    }
    for dt in (F16, BF16):
        for (m, n), cfg in expect.items():
            assert sm_copy._t2d_rows_g(m, 2) == 8, (m, n)
            assert sm_copy._t2d_rows16_ok(m, n), (m, n)
            assert sm_copy._t2d_rows_cfg(m, 2, 2, n) == cfg, (m, n)
            base = _src((n, m), dt)
            dst = torch.empty_strided((n, m), (1, n), dtype=dt)
            with flag_gems.use_gems():
                dst.zero_()
                dst.copy_(base)
            assert _same_bits_blocked(dst.t(), base), (dt, m, n, "dst")
            del base, dst
    base = _src((10304, 33024), F16)
    with flag_gems.use_gems():
        out = base.t().contiguous()
    assert _same_bits_blocked(out, base), (33024, 10304, "src")
    del base, out


def test_t2d_rows_16bit_cliff_bits():
    """wave267: same-width 16-bit tiles cross the pad cliff at 2^29 elements.

    The f16/bf16 tile scratch buffer is 1 GiB - 128 KiB at 2^29 - 65536
    elements; above that the tile slows from 1.7-1.9 to 3.0-3.3 ns/elem.
    Rows wins on the g = 16, 1536 <= m <= 3584 band: 1536x342400 1.54x,
    2560x207168 1.55x, 2560x207056 1.49x, 3584x148480 1.30x.  Pad-under
    neighbours keep the tile (1536x342336, 3584x148368); m = 4608 and
    slabs = 2 stay out.  wave268 adds g = 32 at m = 3072 (3072x172992
    1.16x, 3072x174784 1.22x), other g = 32 m values stay out.  Both
    public entries, NaN/inf/-inf/-0, bit for bit.
    """
    expect = {
        (1536, 342400): (384, 32), (2560, 207168): (640, 32),
        (2560, 207056): (640, 32), (3584, 148480): (896, 32),
        (3072, 172992): (768, 128), (3072, 174784): (768, 128),
    }
    for dt in (F16, BF16):
        for (m, n), cfg in expect.items():
            assert sm_copy._t2d_rows16_ok(m, n), (m, n)
            assert sm_copy._t2d_rows_cfg(m, 2) == cfg, (m, n)
            base = _src((n, m), dt)
            dst = torch.empty_strided((n, m), (1, n), dtype=dt)
            ref = torch.empty_strided((n, m), (1, n), dtype=dt)
            ref.copy_(base)
            with flag_gems.use_gems():
                dst.zero_()
                dst.copy_(base)
            assert torch.equal(_bits(dst), _bits(ref)), (dt, m, n, "dst")
    base = _src((342400, 1536), F16)
    with flag_gems.use_gems():
        out = base.t().contiguous()
    assert torch.equal(_bits(out), _bits(base.t().contiguous())), (1536,)
    for m, n in ((1536, 342336), (3584, 148368), (4608, 115712),
                 (5120, 105000), (1024, 508416)):
        assert not sm_copy._t2d_rows16_ok(m, n), (m, n)
        base = _src((n, m), F16)
        dst = torch.empty_strided((n, m), (1, n), dtype=F16)
        ref = torch.empty_strided((n, m), (1, n), dtype=F16)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n, "tile")
    assert not sm_copy._t2d_rows16_ok(2560, 207056, slabs=2)


def test_t2d_rows_16bit_cast_bits():
    """wave245: f16/bf16 -> f32 casts take the 16-bit rows route.

    Gate g <= 4 plus the m = 1024 cast class (64x256); both public entries
    (strided dst copy_ and the dense .to(F32) source-side path), slabs, and
    NaN/inf/-inf/-0 sources.
    """
    shapes = ((96, 4096), (128, 4096), (192, 4096), (384, 4096),
              (544, 4096), (640, 4096), (1024, 4096), (1152, 4096),
              (2336, 4096))
    for sdt in (F16, BF16):
        for m, n in shapes:
            assert sm_copy._t2d_rows16_ok(m, n, 2, 4), (m, n)
            base = _src((n, m), sdt)
            dst = torch.empty_strided((n, m), (1, n), dtype=F32)
            ref = torch.empty_strided((n, m), (1, n), dtype=F32)
            ref.copy_(base)
            with flag_gems.use_gems():
                dst.zero_()
                dst.copy_(base)
            assert torch.equal(_bits(dst), _bits(ref)), (sdt, m, n, "dst")
            ref2 = base.t().to(F32)
            out2 = torch.empty(m, n, dtype=F32)
            with flag_gems.use_gems():
                out2.zero_()
                out2.copy_(base.t())
            assert torch.equal(_bits(out2), _bits(ref2)), (sdt, m, n, "src")
    for m, n in ((256, 4096), (512, 4096), (1280, 4096), (1792, 4096),
                 (4096, 4096)):
        assert not sm_copy._t2d_rows16_ok(m, n, 2, 4)
        base = _src((n, m), F16)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n)
    s, m, n = 2, 544, 4096
    base = _src((s, n, m), F16)
    dst = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F32)
    ref = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F32)
    ref.copy_(base)
    with flag_gems.use_gems():
        dst.zero_()
        dst.copy_(base)
    assert torch.equal(_bits(dst), _bits(ref))


def test_t2d_rows_16bit_cast_wide_bits():
    """wave247/253/254: f16/bf16 -> f32 cast rows gate on the g = 16/32/64
    classes.

    m = 768 (g = 8), the g = 16/32/64 ladder above 1024 and wave253/254's
    g = 16 band floor at n = 560 (m > 1536; BM = m/16 below the old floor),
    both public entries, slabs, NaN/inf/-inf/-0 sources.
    """
    shapes = ((768, 4096), (768, 1024), (1536, 2048), (2048, 1024),
              (2560, 4096), (3072, 4096), (4608, 4096), (6144, 4096),
              (4608, 1024), (4608, 1536), (7680, 1024),
              (2560, 560), (2560, 568), (2560, 576), (2560, 768),
              (2560, 1024), (2560, 1408), (2560, 1792), (3584, 561),
              (3584, 640), (3584, 1024), (3584, 1408), (4608, 560),
              (4608, 768), (5632, 575), (5632, 640), (6656, 560),
              (7680, 574), (7680, 896))
    for sdt in (F16, BF16):
        for m, n in shapes:
            assert sm_copy._t2d_rows16_ok(m, n, 2, 4), (m, n)
            base = _src((n, m), sdt)
            dst = torch.empty_strided((n, m), (1, n), dtype=F32)
            ref = torch.empty_strided((n, m), (1, n), dtype=F32)
            ref.copy_(base)
            with flag_gems.use_gems():
                dst.zero_()
                dst.copy_(base)
            assert torch.equal(_bits(dst), _bits(ref)), (sdt, m, n, "dst")
            ref2 = base.t().to(F32)
            out2 = torch.empty(m, n, dtype=F32)
            with flag_gems.use_gems():
                out2.zero_()
                out2.copy_(base.t())
            assert torch.equal(_bits(out2), _bits(ref2)), (sdt, m, n, "src")
    for m, n in ((768, 512), (1536, 1024), (1536, 1792), (2048, 512),
                 (2560, 512), (2560, 559), (3584, 512), (4608, 512),
                 (5632, 559), (7680, 512), (8192, 4096)):
        assert not sm_copy._t2d_rows16_ok(m, n, 2, 4)
        base = _src((n, m), F16)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref = torch.empty_strided((n, m), (1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (m, n)
    for s, m, n in ((2, 768, 4096), (2, 1536, 2048), (2, 2048, 1024),
                    (2, 2560, 1024), (4, 2560, 1024), (2, 3584, 1408),
                    (2, 4608, 768), (4, 5632, 768)):
        base = _src((s, n, m), F16)
        dst = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F32)
        ref = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F32)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (s, m, n)


def test_t2d_rows_16bit_cast_bn16_bits():
    """wave282: f16/bf16 -> f32 cast g = 16 (m >= 3584) and g = 32 take BN 16.

    g = 16 takes m/8 x 16 on 560 <= n <= 65520 with n % 32768 != 0
    (kernel repeats: 3584x1088 2.34 vs 2.54, 4608x560 2.11 vs 2.56,
    5632x8000 2.26 vs 2.52, 6656x1088 1.98 vs 2.48, 7680x1088 1.91 vs
    2.48); m = 1536/2560 keep the old cfg, n = 32768 / 65528 keep BN 256.
    wave284: the upper bound 61440 -> 65520 (5632x64512 2.27 vs 2.59,
    65520 2.31 vs 2.59; 65524 ties, 65528 loses) and the hole is n = 32768
    alone (32760 2.34 vs 2.62).
    wave285: cast g = 64 (m = 2048 * odd) also continues above the 8192 cap
    through m = 100352, keeping m/4 x 128 (public entry: 10240x1088 43.9 ->
    34.8 ms, 10240x4160 149.6 -> 125.5, 14336x2112 109.5 -> 89.1); g = 8 /
    16 / 32 / 128 / 256 stay on the cast tile there.
    wave290: cast g = 64 continues through m = 2^20 (public entry:
    104448x2112 809.4 -> 668.4 ms, 108544x2112 1.25x, 133120x2112 1.23x,
    522240x1024 1.16x, 1046528x1024 1.20x); n < 1024 and slabs > 1 stay
    tile.
    wave291: cast g = 64 also opens narrow n (>= 16) and slabs 1..4
    (public entry: 104448x48 43.8 -> 16.6 ms, x64 48.2 -> 21.6, x192
    97.1 -> 64.0, x384 145.7 -> 127.7, x1023 365.6 -> 313.7, slabbed
    2x104448x2112 1527.8 -> 1275.9); n < 16 stays tile, n < 512 takes
    m/8 x 32 and n >= 512 keeps m/4 x 128.
    wave292: below the 8192 cap the cast g = 64 class (m = 2048 / 6144)
    opens the narrow band 33 <= n <= 240 with m/8 x 32 (public entry:
    2048x33 2.59x, x48 2.15x, x160 1.52x, x240 0.98-1.03; 6144x33
    3.27x, x48 2.77x, x128 1.21x, x240 0.98) and n >= 544 with
    m/4 x 128 (2048: 544 1.09, 600 1.08, 1023 1.07; 6144: 544 1.20,
    600 1.22, 768 1.16); 241..543 stays tile (2048: 256 0.95/1.18,
    384 0.66/0.92, 448 0.77/1.30, 512 0.93-0.96, 520 0.93; 6144: 256
    0.96/1.27, 384 1.06), n <= 32 ties.
    wave294: the cast g = 64 cap rises from 2^20 to 2^25 (public entry:
    1050624x64 447.9 -> 209.9 ms, 2099200x64 2.11x, 4196352x64 1783.5
    -> 837.1 (2.13x), 6146048x64 2.11x, 8390656x64 2.15x, 16779264x64
    7044.1 -> 3345.6 (2.11x), 25167872x64 2.11x, 33552384x64 14089.2 ->
    6691.9 (2.11x)); the narrow cfg takes m/8 x 16 where n < 32 or
    n % 8 == 0 (1050624: 16 1.10x, 17 2.95x, 24 4.89x, 32 431.9 -> 101.6
    (4.25x), 48 2.80x, 64 3.01 vs 3.12 ns/elem, 192 1.57x, 384 1.21x,
    480 3.01 vs 3.15) and m/8 x 32 keeps the ragged tails (100 3.35 vs
    3.54, 300 3.34 vs 3.55, 500 3.36 vs 3.55, 511 3.46 vs 3.85); n >= 512
    keeps m/4 x 128 (512 1.18x, 1024 1.20x); BN 8 reads 1.59 ns/elem but
    fails bit exactness and is rejected.
    wave295: the cast g = 64 cap rises again from 2^25 to 2^26 (public
    entry: 33556480x32 13477.6 -> 3215.7 ms (4.19x, 12.55 -> 2.99
    ns/elem), 41945088x32 16994.3 -> 4013.8 (4.23x), 67106816x32 27043.1
    -> 6412.8 (4.22x), 33556480x48 13769.3 -> 4818.7 (2.86x), 33556480x64
    ties 5633.0 -> 5677.5 (tile already 2.62 ns/elem there)); the narrow
    cfg stays m/8 x 16; 67110912 (2048 * 32769) is the first point above
    the cap and stays tile.
    wave296: the 2-D transpose kernels take an I64 constexpr that
    promotes M/N/SM to int64 above 2^31 - 1 elements (rows kernel 0.99x:
    1050624x64 3.31 -> 3.35 ns/elem, 33556480x32 3.25 -> 3.28) and the
    cast g = 64 cap rises from 2^26 to 2^27 (public entry: 67110912x24
    21145.3 -> 4381.7 ms (4.83x, 13.13 -> 2.72 ns/elem; repeat 4.75x),
    67110912x17 2.96x, 83888128x24 4.81x, 134215680x16 1.11x,
    134215680x17 1.07x; 67110912x32, 100665344x24 and 134215680x24 tie
    at 0.99-1.00 where their tiles already read 2.53-2.58 ns/elem);
    134219776 (2048 * 65537) is the first point above the cap and stays
    tile.
    wave286: cast g = 16 (m = 1024 * k + 512) continues above the cap
    through m = 2^21 for n >= 560 and one slab (public entry: 8704x4160
    104.4 -> 71.4 ms, 12800x2112 154.3 -> 99.8, 131584x2112 1572.0 ->
    890.4); inside the 1 MiB stride window it takes m/16 x 8 (523776x1024
    5.42 -> 2.61 ns/elem, 1048064x1024 5.83 -> 2.02).
    wave287: cast g = 32 (m = 1024 * odd) continues above the cap
    through m = 2^22 for n >= 32 and one slab (public entry: 9216x64
    4.90x, 9216x4160 123.1 -> 86.7 ms, 11264x4160 1.41x, 132096x4160
    1.44x, 263168x1024 1.48x, 4193280x256 1.54x); above the cap the cfg
    takes m/4 x 16 through n = 4096 (no lower bound: 9216x64 10.4 ->
    2.12 ns/elem) and m/8 x 16 through n = 32752 (9216x11264 2.36,
    32752 2.40); n = 32753 keeps m/4 x 128; 523264/525312 stay 1.45x.
    wave293: the cast g = 32 cap rises from 2^22 to 2^25 (public entry:
    4195328x256 3321.1 -> 2165.0 ms, 4197376x256 1.57x, 5243904x256
    1.51x, 6292480x256 1.55x, 8389632x128 1.60x, 12583936x64 4665.3 ->
    1590.5 (2.93x), 16776192x64 2.87x, 20972544x64 7748.4 -> 2639.7
    (2.94x), 25166848x64 2.92x, 33553408x64 12579.3 -> 4275.4 (2.94x));
    n = 32 at 4195328 1464.2 -> 261.8 (5.59x), 8389632 5.62x, 12583936
    5.44x; n = 512 ties (1.00, tile 2.55 ns/elem), n = 16 stays tile; m/8
    x 16 ties m/4 x 16 at 4195328x256 (1.55) and BN 32 loses (1.15);
    33555456x64, first above the new cap, reads 0.99.
    wave288: cast g = 128 (m = 4096 * odd) continues above the cap
    through m = 2^21 for n >= 16 and one slab (public entry: 20480x4160
    298.2 -> 275.0 ms, 94208x4160 1.20x, 126976x4160 1.17x, 528384x512
    1.14x, 2093056x512 1.17x); n < 512 takes m/4 x 32 (20480x64 3.04x,
    20480x128 1.73x, 20480x384 1.14x), n >= 512 keeps m/4 x 128
    (512 1.23, 1024 1.22, 4096 1.11, 8192 1.14, 32752 1.14, 65536
    1.14); n = 8 and m = 2101248 stay tile.  BN 128 alternates 2.8-3.1
    with 3.5-3.6 ns/elem at n = 512/2048 (BN 32 ties 1.00-1.03 there).
    wave289: cast g = 16 above the cap takes m/4 x 16 for n <= 10240
    (8704: 560 1.05, 1024 1.15-1.25, 3072 1.27, 8192 1.20, 10240 1.14;
    12800: 8192 1.28, 10240 1.11; 66048: 8192 1.37, 10240 1.06) and for
    m >= 16384 through n = 16384 (16896: 12288 1.15, 14336 1.00, 16384
    1.02; 66048: 12288 1.05); 8704 loses past 10240 (12288 0.92, 14336
    0.84, 16384 0.72) and keeps m/8 x 16 there, the window keeps
    m/16 x 8 and n > 65520 keeps BN 256.
    g = 32 takes m/4 x 16 on 1024 <= n <= 10304 (3072x1088 2.31 vs 2.89,
    5120x1088 2.20 vs 2.82, 7168x1088 2.16 vs 2.85) and keeps BN 128 past
    it (11264, 10752) and for g = 64 / g <= 4 / m = 768 / m = 1024.  Both
    public entries, NaN/inf/-inf/-0 sources, bit for bit.
    """
    expect = {
        (3584, 560): (448, 16), (3584, 1088): (448, 16),
        (3584, 4160): (448, 16), (3584, 16384): (448, 16),
        (4608, 560): (576, 16), (4608, 1024): (576, 16),
        (4608, 4160): (576, 16), (5632, 8000): (704, 16),
        (6656, 1088): (832, 16), (7680, 8000): (960, 16),
        (3072, 1024): (768, 16), (3072, 4160): (768, 16),
        (3072, 8192): (768, 16), (5120, 1088): (1280, 16),
        (7168, 1088): (1792, 16), (7168, 8000): (1792, 16),
        (2560, 1088): (160, 512), (1536, 2048): (192, 512),
        (3584, 32768): (448, 256), (4608, 65528): (576, 256),
        (3584, 64512): (448, 16), (4608, 61440): (576, 16),
        (5632, 32760): (704, 16), (5632, 32768): (704, 256),
        (5632, 65520): (704, 16),
        (3072, 11264): (768, 128), (7168, 11264): (1792, 128),
        (10240, 1088): (2560, 128), (10240, 4160): (2560, 128),
        (14336, 2112): (3584, 128), (22528, 2112): (5632, 128),
        (8704, 560): (2176, 16), (8704, 1024): (2176, 16),
        (8704, 4160): (2176, 16), (12800, 2112): (3200, 16),
        (131584, 2112): (32896, 16), (262656, 1024): (65664, 16),
        (9216, 64): (2304, 16), (9216, 4160): (1152, 16),
        (11264, 4160): (1408, 16), (9216, 11264): (1152, 16),
        (9216, 32752): (1152, 16), (9216, 32768): (2304, 128),
        (12288, 16): (3072, 32), (12288, 512): (3072, 128),
        (12288, 4160): (3072, 128), (20480, 64): (5120, 32),
        (20480, 128): (5120, 32), (20480, 1024): (5120, 128),
        (528384, 512): (132096, 128),
        (2048, 2048): (512, 128), (768, 4096): (96, 512),
        (1024, 4096): (32, 256), (1152, 4096): (288, 128),
    }
    for sdt in (F16, BF16):
        for (m, n), cfg in expect.items():
            assert sm_copy._t2d_rows16_ok(m, n, 2, 4), (m, n)
            assert sm_copy._t2d_rows_cfg(m, 2, 4, n) == cfg, (m, n)
            base = _src((n, m), sdt)
            dst = torch.empty_strided((n, m), (1, n), dtype=F32)
            ref = torch.empty_strided((n, m), (1, n), dtype=F32)
            ref.copy_(base)
            with flag_gems.use_gems():
                dst.zero_()
                dst.copy_(base)
            assert torch.equal(_bits(dst), _bits(ref)), (sdt, m, n, "dst")
            del base, dst, ref
    for m, n in ((3584, 1088), (4608, 560), (7168, 4160), (3072, 8192),
                 (10240, 2112), (8704, 2112), (12800, 2112),
                 (9216, 2112), (12288, 512)):
        base = _src((n, m), F16)
        with flag_gems.use_gems():
            out = base.t().to(F32)
        assert torch.equal(_bits(out), _bits(base.t().to(F32))), (m, n, "src")
        del base, out


def test_t2d_fold_slabbed_destination():
    """A big-slab transposed destination takes the folded grid (slabs * column
    blocks on axis 0) and still writes every slab."""
    m, n, s = 512, 512, 2            # 256 Ki elements a slab: above the fold gate
    base = _src((s, n, m), F32)
    dst = torch.empty_strided((s, n, m), (n * m, 1, n))
    ref = torch.empty_strided((s, n, m), (n * m, 1, n))
    ref.copy_(base)
    assert sm_copy._t2d_plan(dst, base) == (s, m, n)
    with flag_gems.use_gems():
        dst.zero_()
        dst.copy_(base)
    assert torch.equal(_bits(dst), _bits(ref))


def test_t2d_16bit_tile_bits():
    """wave232's 16-bit tile through both public entries, bit for bit.

    m <= 384 is the gated regime (the tile is 8192 elements with TM = m/2);
    512x8192 sits past the gate and must keep the old tile.  NaN, inf, -inf and
    -0 ride along in every source.
    """
    expect = {
        (256, 8192): (128, 64), (256, 4096): (128, 64),
        (128, 8192): (64, 128), (64, 16384): (32, 256),
        (200, 3000): (128, 64), (255, 1025): (128, 64),
        (384, 4096): (128, 64), (256, 700): (128, 64),
        (512, 8192): (256, 32),
    }
    for dt in (F16, BF16):
        for (m, n), tile in expect.items():
            base = _src((n, m), dt)       # dense (N, M)
            assert sm_copy._t2d_tile(m, n, 2) == tile, (m, n)
            # destination: a transposed view of the same shape
            dst = torch.empty_strided((n, m), (1, n), dtype=dt)
            with flag_gems.use_gems():
                dst.zero_()
                dst.copy_(base)
            assert torch.equal(_bits(dst), _bits(base)), (dt, m, n, "dst")
            # source: a transposed view into a dense destination
            with flag_gems.use_gems():
                out = base.t().contiguous()
            assert torch.equal(_bits(out), _bits(base.t().contiguous())), (
                dt, m, n, "src")


def test_t2d_16bit_large_m_tile_bits():
    """wave233's large-m tiles through both public entries, bit for bit.

    Past m = 384 the tile's TN follows the L1 aliasing rule, so 1024 keeps a
    16-row tile and 1536 a 32-row one; 2048 is past the measured edge and keeps
    512x64.  Every source carries NaN, inf, -inf and -0.
    """
    expect = {
        (400, 900): (256, 64),
        (640, 1024): (256, 64),
        (1024, 512): (512, 16),
        (1024, 2048): (512, 16),
        (1536, 1024): (256, 32),
        (2048, 1024): (512, 64),
    }
    for dt in (F16, BF16):
        for (m, n), tile in expect.items():
            base = _src((n, m), dt)       # dense (N, M)
            assert sm_copy._t2d_tile(m, n, 2) == tile, (m, n)
            dst = torch.empty_strided((n, m), (1, n), dtype=dt)
            with flag_gems.use_gems():
                dst.zero_()
                dst.copy_(base)
            assert torch.equal(_bits(dst), _bits(base)), (dt, m, n, "dst")
            with flag_gems.use_gems():
                out = base.t().contiguous()
            assert torch.equal(_bits(out), _bits(base.t().contiguous())), (
                dt, m, n, "src")


def test_t2d_f32_narrow_n_tile_bits():
    """wave235's narrow-n f32 tiles through both public entries, bit for bit.

    A tall narrow plane (n <= 512) replaces the 256x32 default with a TM that
    follows m and a TN of 8 (m a multiple of 1024) or 16; the n = 512 corner
    with m a multiple of 1024 keeps 512x64.  Every source carries NaN, inf,
    -inf and -0.
    """
    expect = {
        (512, 117): (256, 16), (512, 512): (256, 16),
        (1024, 32): (512, 8), (1024, 117): (512, 8),
        (1024, 384): (512, 8), (1024, 512): (512, 64),
        (1536, 256): (512, 16), (1536, 512): (512, 16),
        (2048, 64): (1024, 8), (2048, 384): (1024, 8),
        (2048, 512): (512, 64),
        (3001, 17): (1024, 16), (3001, 117): (1024, 16),
        (3001, 256): (1024, 16), (3001, 512): (1024, 16),
        (4096, 117): (1024, 8), (4096, 512): (512, 64),
        # guards: small m, the 640..960 band, wide n stay on the old tiles
        (129, 117): (256, 32), (256, 117): (256, 32),
        (640, 48): (256, 32), (640, 512): (256, 32),
        (768, 512): (256, 32), (896, 256): (256, 32),
        (256, 8192): (256, 32), (1024, 576): (512, 64),
    }
    for (m, n), tile in expect.items():
        assert sm_copy._t2d_tile(m, n, 4) == tile, (m, n)
    # unfolded slabs, 16-bit, f64 and a cast keep the old tile
    assert sm_copy._t2d_tile(1536, 256, 4, False) == (256, 32)
    assert sm_copy._t2d_tile(1024, 117, 2) == (512, 16)
    assert sm_copy._t2d_tile(1024, 117, 8) == (256, 32)
    assert sm_copy._t2d_tile(1024, 117, 4, True, 2) == (256, 32)
    for m, n in ((512, 117), (1024, 117), (1536, 256), (2048, 384),
                 (3001, 512), (4096, 117)):
        base = _src((n, m), F32)          # dense (N, M)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(base)), (m, n, "dst")
        with flag_gems.use_gems():
            out = base.t().contiguous()
        assert torch.equal(_bits(out), _bits(base.t().contiguous())), (
            m, n, "src")
    # the narrow rule also rides one launch per slab on a big slabbed plane
    s, m, n = 2, 1024, 512
    base = _src((s, n, m), F32)
    dst = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F32)
    ref = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F32)
    ref.copy_(base)
    assert sm_copy._t2d_plan(dst, base) == (s, m, n)
    with flag_gems.use_gems():
        dst.zero_()
        dst.copy_(base)
    assert torch.equal(_bits(dst), _bits(ref))


def test_t2d_16bit_tile_slabbed():
    """The 16-bit tile rule also applies per slab when a 3-D tensor is slabbed."""
    for dt in (F16, BF16):
        for s, m, n in ((2, 256, 4096), (3, 128, 8192), (2, 384, 4096),
                        (4, 256, 2048), (2, 1024, 4096), (2, 1536, 2048)):
            base = _src((s, n, m), dt)
            dst = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=dt)
            ref = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=dt)
            ref.copy_(base)
            assert sm_copy._t2d_plan(dst, base) == (s, m, n)
            with flag_gems.use_gems():
                dst.zero_()
                dst.copy_(base)
            assert torch.equal(_bits(dst), _bits(ref)), (dt, s, m, n)
            with flag_gems.use_gems():
                out = base.transpose(-1, -2).contiguous()
            assert torch.equal(_bits(out),
                               _bits(base.transpose(-1, -2).contiguous()))


def test_t2d_f32_padded_tile_bits():
    """wave237's padded-source f32 tile through both public entries, bit for bit.

    g = gcd(m/16, 256) >= 16 on the 512x64 tile and g = 32 on the 256x32 tile
    (m = 512, n >= 768) take the pad copy; g <= 8, the narrow-n tiles and a
    slabbed plane keep the plain tile.  Every source carries NaN, inf, -inf
    and -0.
    """
    padded = [(1024, 1024), (1024, 1025), (1024, 513), (1024, 512),
              (1280, 1024), (1280, 1025), (2304, 1024), (512, 768),
              (512, 1024), (512, 1536)]
    plain = [(1152, 1024), (1040, 1024), (768, 1024), (2048, 384),
             (512, 512), (1024, 117)]
    for m, n in padded:
        tm, tn = sm_copy._t2d_tile(m, n, 4, True, 4)
        assert sm_copy._t2d_pad_ok(m, n, 4, 4, True, 1, tm, tn), (m, n)
    for m, n in plain:
        tm, tn = sm_copy._t2d_tile(m, n, 4, True, 4)
        assert not sm_copy._t2d_pad_ok(m, n, 4, 4, True, 1, tm, tn), (m, n)
    for m, n in padded + plain:
        base = _src((n, m), F32)          # dense (N, M)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(base)), (m, n, "dst")
        with flag_gems.use_gems():
            out = base.t().contiguous()
        assert torch.equal(_bits(out), _bits(base.t().contiguous())), (
            m, n, "src")
    # a slabbed plane takes the padded route too (wave238)
    s, m, n = 2, 1024, 1024
    base = _src((s, n, m), F32)
    dst = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F32)
    ref = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F32)
    ref.copy_(base)
    assert sm_copy._t2d_plan(dst, base) == (s, m, n)
    tm, tn = sm_copy._t2d_tile(m, n, 4, True, 4)
    assert sm_copy._t2d_pad_ok(m, n, 4, 4, True, s, tm, tn)
    with flag_gems.use_gems():
        dst.zero_()
        dst.copy_(base)
    assert torch.equal(_bits(dst), _bits(ref))


def test_t2d_f32_padded_slab_bits():
    """wave238's padded source on folded slabbed f32 planes, bit for bit.

    Only the 512x64 slabbed class (g >= 16) takes the pad copy; the 256x32
    slabbed class, g <= 8 and unfolded slabbed planes keep the plain tile.
    Every source carries NaN, inf, -inf and -0.
    """
    padded = [(2, 1024, 1024), (2, 1024, 1025), (2, 1280, 1024),
              (3, 1536, 1536), (2, 2048, 512)]
    plain = [(2, 512, 1024), (2, 1152, 1024), (4, 512, 256)]
    for s, m, n in padded:
        fold = sm_copy._t2d_fold(s, m, n)
        tm, tn = sm_copy._t2d_tile(m, n, 4, fold, 4)
        assert sm_copy._t2d_pad_ok(m, n, 4, 4, fold, s, tm, tn), (s, m, n)
    for s, m, n in plain:
        fold = sm_copy._t2d_fold(s, m, n)
        tm, tn = sm_copy._t2d_tile(m, n, 4, fold, 4)
        assert not sm_copy._t2d_pad_ok(m, n, 4, 4, fold, s, tm, tn), (s, m, n)
    for s, m, n in padded + plain:
        base = _src((s, n, m), F32)
        dst = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F32)
        ref = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F32)
        ref.copy_(base)
        assert sm_copy._t2d_plan(dst, base) == (s, m, n)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (s, m, n, "dst")
        with flag_gems.use_gems():
            out = base.transpose(-1, -2).contiguous()
        assert torch.equal(_bits(out),
                           _bits(base.transpose(-1, -2).contiguous())), (
                               s, m, n, "src")


def test_t2d_16bit_padded_tile_bits():
    """wave238/239's 16-bit padded route through both public entries, bit for bit.

    m >= 2048 opens at g >= 16 and n >= 192, m = 1024/1536 at n >= 2048, m = 512
    at n >= 4096 with g_n >= 32 (2-D only); g <= 8 and the small-n shapes keep
    the plain tile.  Slabbed 16-bit follows the m = 1024/1536/m >= 2048 classes.
    Every source carries NaN, inf, -inf and -0.
    """
    padded = [(2048, 256), (2048, 1024), (4096, 512), (1024, 2048),
              (1536, 2048), (2048, 2304), (512, 4096), (512, 8192)]
    plain = [(1536, 1792), (768, 2048), (1024, 1536), (512, 1024),
             (512, 2048), (512, 4608), (2048, 128)]
    for dt in (F16, BF16):
        for m, n in padded:
            tm, tn = sm_copy._t2d_tile(m, n, 2, True, 2)
            assert sm_copy._t2d_pad_ok(m, n, 2, 2, True, 1, tm, tn), (m, n)
        for m, n in plain:
            tm, tn = sm_copy._t2d_tile(m, n, 2, True, 2)
            assert not sm_copy._t2d_pad_ok(m, n, 2, 2, True, 1, tm, tn), (m, n)
        for m, n in padded + plain:
            base = _src((n, m), dt)       # dense (N, M)
            dst = torch.empty_strided((n, m), (1, n), dtype=dt)
            with flag_gems.use_gems():
                dst.zero_()
                dst.copy_(base)
            assert torch.equal(_bits(dst), _bits(base)), (dt, m, n, "dst")
            with flag_gems.use_gems():
                out = base.t().contiguous()
            assert torch.equal(_bits(out), _bits(base.t().contiguous())), (
                dt, m, n, "src")
        # slabbed: the m = 1024/1536, m >= 2048 and m = 512 n >= 8192 classes
        # pad; m = 512 at n = 4096 stays plain
        for s, m, n in ((2, 2048, 512), (2, 1024, 2048), (2, 1536, 4096),
                        (2, 512, 8192)):
            tm, tn = sm_copy._t2d_tile(m, n, 2, True, 2)
            assert sm_copy._t2d_pad_ok(m, n, 2, 2, True, s, tm, tn), (s, m, n)
            base = _src((s, n, m), dt)
            dst = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=dt)
            ref = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=dt)
            ref.copy_(base)
            assert sm_copy._t2d_plan(dst, base) == (s, m, n)
            with flag_gems.use_gems():
                dst.zero_()
                dst.copy_(base)
            assert torch.equal(_bits(dst), _bits(ref)), (dt, s, m, n, "dst")
            with flag_gems.use_gems():
                out = base.transpose(-1, -2).contiguous()
            assert torch.equal(_bits(out),
                               _bits(base.transpose(-1, -2).contiguous())), (
                                   dt, s, m, n, "src")
        tm, tn = sm_copy._t2d_tile(512, 2048, 2, True, 2)
        assert not sm_copy._t2d_pad_ok(512, 2048, 2, 2, True, 2, tm, tn)
        tm, tn = sm_copy._t2d_tile(512, 8192, 2, True, 2)
        assert sm_copy._t2d_pad_ok(512, 8192, 2, 2, True, 2, tm, tn)
        # wave240: slabbed m = 512 pads from n = 8192, not at 4096
        tm, tn = sm_copy._t2d_tile(512, 4096, 2, True, 2)
        assert not sm_copy._t2d_pad_ok(512, 4096, 2, 2, True, 2, tm, tn)
        assert sm_copy._t2d_pad_ok(512, 4096, 2, 2, True, 1, tm, tn)


def test_t2d_swap_address_orientation_bits():
    """wave240: the tile kernels load in the destination orientation (no
    tl.trans); the f64 -> f16/bf16 cast keeps the old contiguous-load
    orientation.  Both public entries, every stride dtype pair, bit for bit.
    """
    pairs = [(F32, F32), (F16, F16), (BF16, BF16), (F64, F64),
             (F32, F16), (F16, F32), (F64, F32), (F64, F16), (F64, BF16)]
    for sdt, ddt in pairs:
        base = _src((512, 512), sdt)       # dense (N, M)
        dst = torch.empty_strided((512, 512), (1, 512), dtype=ddt)
        ref = torch.empty_strided((512, 512), (1, 512), dtype=ddt)
        ref.copy_(base)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (sdt, ddt, "dst")
        ref_src = base.t().to(ddt).contiguous()
        with flag_gems.use_gems():
            out = base.t().to(ddt)
        assert torch.equal(_bits(out), _bits(ref_src)), (sdt, ddt, "src")


def test_t2d_f32_pad_tile_256x128_bits():
    """wave241: the f32 padded route's 256x128 tile (2 KB destination rows),
    bit for bit through both public entries.  Widths that are not 2 KB rows
    (1152, 1280) keep the old tile.  Every source carries NaN, inf, -inf, -0.
    """
    tiles = [(1024, 1024), (512, 1024), (2048, 1024), (2048, 2048),
             (512, 1536), (1024, 2048), (1536, 1536)]
    for m, n in tiles:
        tm, tn = sm_copy._t2d_tile(m, n, 4, True, 4)
        assert sm_copy._t2d_pad_ok(m, n, 4, 4, True, 1, tm, tn), (m, n)
        assert sm_copy._t2d_pad_tile(m, n, 4) == (256, 128), (m, n)
    for m, n in tiles:
        base = _src((n, m), F32)          # dense (N, M)
        dst = torch.empty_strided((n, m), (1, n), dtype=F32)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(base)), (m, n, "dst")
        with flag_gems.use_gems():
            out = base.t().contiguous()
        assert torch.equal(_bits(out), _bits(base.t().contiguous())), (
            m, n, "src")
    # slabbed planes take the same tile; 1152/1280 widths keep the old one
    for s, m, n, tile in ((2, 1024, 1024, (256, 128)),
                          (2, 2048, 2048, (256, 128)),
                          (2, 1024, 1280, None)):
        base = _src((s, n, m), F32)
        dst = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F32)
        ref = torch.empty_strided((s, n, m), (n * m, 1, n), dtype=F32)
        ref.copy_(base)
        assert sm_copy._t2d_plan(dst, base) == (s, m, n)
        tm, tn = sm_copy._t2d_tile(m, n, 4, True, 4)
        assert sm_copy._t2d_pad_ok(m, n, 4, 4, True, s, tm, tn), (s, m, n)
        assert sm_copy._t2d_pad_tile(m, n, 4) == tile, (s, m, n)
        with flag_gems.use_gems():
            dst.zero_()
            dst.copy_(base)
        assert torch.equal(_bits(dst), _bits(ref)), (s, m, n, "dst")
        with flag_gems.use_gems():
            out = base.transpose(-1, -2).contiguous()
        assert torch.equal(_bits(out),
                           _bits(base.transpose(-1, -2).contiguous())), (
                               s, m, n, "src")
