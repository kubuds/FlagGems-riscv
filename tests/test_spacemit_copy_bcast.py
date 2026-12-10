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
"""copy_ from a source that broadcasts a single value (wave214).

``y.sum().backward()`` materialises ``ones_like(grad).expand(sizes)`` through
``aten.copy_``: the source has one element and every stride is zero.  The
generic pointwise copy read it through the full stride vector and lost its
vector form - 16.1 ms for the 802816-element f16 grad of a 56x56 step against
0.8 ms of fill - so the backend copy_ fills directly when every source stride
is zero.  These tests pin the value contract against torch's own fill and pin
the gate for the cases that must stay on the generic path.
"""

import importlib

import pytest
import torch

import flag_gems

copy_mod = importlib.import_module("flag_gems.ops.copy")

pytestmark = pytest.mark.skipif(
    getattr(flag_gems, "vendor_name", "spacemit") != "spacemit",
    reason="the broadcast-fill copy path lives in the backend copy_",
)

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


def _bits(t):
    w = {2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()]
    return t.reshape(-1).view(w)


def _fill_ref(shape, value, dtype):
    return torch.full(shape, value, dtype=dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dst_shape,src_shape", [
    ((4, 64, 56, 56), ()),
    ((8, 64, 32, 32), (1, 1)),
    ((4, 8, 16, 16), (1, 1, 1, 1)),
    ((1024,), (1,)),
    ((37,), (1,)),
])
def test_copy_single_value_bcast(dtype, dst_shape, src_shape):
    torch.manual_seed(11)
    src = (torch.randn(src_shape) * 0.5).to(dtype)
    if src.numel() > 1:
        src = src[(0,) * src.dim()]
    val = float(src.item())
    ref = _fill_ref(dst_shape, val, dtype)
    with flag_gems.use_gems():
        dst = torch.empty(dst_shape, dtype=dtype)
        dst.copy_(src.expand(dst_shape) if dst_shape != () else src)
        got = dst.clone()
        assert copy_mod._bcast1_ok(dst, src.expand(dst_shape)
                                   if dst_shape != () else src)
    assert torch.equal(_bits(got), _bits(ref))


def test_copy_zero_stride_storage_offset():
    """The one element may live at a nonzero storage offset of a bigger buffer."""
    with flag_gems.use_gems():
        v = torch.arange(16, dtype=torch.float16)
        src = v[5].expand(4, 8)
        dst = torch.empty(4, 8, dtype=torch.float16)
        dst.copy_(src)
        assert torch.equal(_bits(dst),
                           _bits(torch.full((4, 8), 5.0, dtype=torch.float16)))
        ref = torch.empty(4, 8, dtype=torch.float16).fill_(5.0)
        assert torch.equal(_bits(dst), _bits(ref))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_copy_single_value_dtype_change(dtype):
    with flag_gems.use_gems():
        src = torch.tensor(0.1, dtype=torch.float32)
        dst = torch.empty(64, dtype=dtype)
        dst.copy_(src)
        ref = torch.full((64,), float(src), dtype=dtype)
        assert torch.equal(_bits(dst), _bits(ref))


def test_copy_bcast_gate_off_cases():
    """Integer sources, a one-element dst, aliasing and any nonzero stride stay
    on the generic path."""
    with flag_gems.use_gems():
        si = torch.tensor(7, dtype=torch.int32)
        di = torch.zeros(16, dtype=torch.int32)
        di.copy_(si)
        assert not copy_mod._bcast1_ok(di, si)
        assert torch.equal(di, torch.full((16,), 7, dtype=torch.int32))

        s0 = torch.tensor(3.5, dtype=torch.float16)
        d1 = torch.empty(1, dtype=torch.float16)
        d1.copy_(s0)
        assert not copy_mod._bcast1_ok(d1, s0)
        assert torch.equal(_bits(d1), _bits(torch.full((1,), 3.5,
                                                       dtype=torch.float16)))

        m = torch.randn(1, 56, dtype=torch.float16)
        dm = torch.empty(64, 56, dtype=torch.float16)
        e = m.expand(64, 56)
        dm.copy_(e)
        assert not copy_mod._bcast1_ok(dm, e)
        assert torch.equal(_bits(dm), _bits(m.expand(64, 56).contiguous()))


def test_copy_alias_broadcast():
    with flag_gems.use_gems():
        d = (torch.randn(4, 8) * 0.5).to(torch.float16)
        d2 = d.clone()
        d2.copy_(d2[0].expand_as(d2))
        assert torch.equal(_bits(d2), _bits(d[0].expand_as(d2)))


def test_copy_noncontiguous_dst():
    with flag_gems.use_gems():
        dst = torch.empty(8, 64, dtype=torch.float16).t()
        src = torch.tensor(0.25, dtype=torch.float16)
        dst.copy_(src)
        ref = torch.empty(8, 64, dtype=torch.float16).t().fill_(0.25)
        assert torch.equal(_bits(dst), _bits(ref))


def test_copy_nan_inf():
    with flag_gems.use_gems():
        for v in (float("nan"), float("inf"), float("-inf")):
            src = torch.tensor(v, dtype=torch.float16)
            dst = torch.empty(64, dtype=torch.float16)
            dst.copy_(src)
            ref = torch.empty(64, dtype=torch.float16).fill_(v)
            assert torch.equal(_bits(dst), _bits(ref))


def test_copy_sum_backward_value():
    """The pattern the fast path exists for: sum's grad is all ones."""
    with flag_gems.use_gems():
        y = (torch.randn(2, 8, 16, 16) * 0.5).to(torch.float16)
        y.requires_grad_(True)
        y.sum().backward()
        ref = torch.ones(2, 8, 16, 16, dtype=torch.float16)
        assert torch.equal(_bits(y.grad), _bits(ref))
