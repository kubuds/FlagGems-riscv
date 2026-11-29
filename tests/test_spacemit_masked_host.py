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
"""masked_scatter / masked_select host path on the spacemit backend (wave160).

The host fallback used to materialise a broadcast mask with torch
(``contiguous()`` runs the gems copy kernel inside ``use_gems()``) and to index
with ``np.nonzero(m)[0]``; both are replaced by a stride-0 numpy view and
``np.flatnonzero``.  These tests pin the public entry against aten bit for bit,
for broadcast and same-shape masks, both dtypes paths and the in-place form.

References are always computed outside ``use_gems``.
"""

import pytest
import torch

import flag_gems


def _bits(t):
    if t.element_size() == 2:
        return t.view(torch.int16)
    return t.view(torch.int32)


def _assert_same(got, ref):
    assert got.shape == ref.shape
    assert got.dtype == ref.dtype
    assert torch.equal(_bits(got), _bits(ref)), (
        f"{(_bits(got) != _bits(ref)).sum().item()} elements differ"
    )


SCATTER_CASES = [
    ((2, 8, 64, 64), (1, 8, 1, 64)),
    ((512, 512), (512, 1)),
    ((512, 512), (1, 512)),
    ((256, 256), (256, 256)),
    ((1024,), (1024,)),
    ((3, 5, 7), (3, 5, 1)),
]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape,mask_shape", SCATTER_CASES)
def test_masked_scatter_broadcast(shape, mask_shape, dtype):
    gen = torch.Generator().manual_seed(sum(shape) * 31 + sum(mask_shape))
    inp = torch.randn(shape, generator=gen).to(dtype)
    mask = torch.rand(mask_shape, generator=gen) < 0.4
    source = torch.randn(inp.numel(), generator=gen).to(dtype)

    ref = torch.masked_scatter(inp, mask, source)
    with flag_gems.use_gems():
        got = torch.masked_scatter(inp, mask, source)
    _assert_same(got, ref)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("shape,mask_shape", SCATTER_CASES)
def test_masked_scatter_inplace(shape, mask_shape, dtype):
    gen = torch.Generator().manual_seed(sum(shape) * 17 + sum(mask_shape))
    inp = torch.randn(shape, generator=gen).to(dtype)
    mask = torch.rand(mask_shape, generator=gen) < 0.4
    source = torch.randn(inp.numel(), generator=gen).to(dtype)

    ref = inp.clone().masked_scatter_(mask, source)
    with flag_gems.use_gems():
        got = inp.clone().masked_scatter_(mask, source)
    _assert_same(got, ref)


def test_masked_scatter_all_false_and_empty():
    inp = torch.randn(2, 8, 64, 64)
    source = torch.randn(inp.numel())
    mask = torch.zeros(1, 8, 1, 64, dtype=torch.bool)
    ref = torch.masked_scatter(inp, mask, source)
    with flag_gems.use_gems():
        got = torch.masked_scatter(inp, mask, source)
    _assert_same(got, ref)

    empty = torch.empty(0)
    emask = torch.empty(0, dtype=torch.bool)
    esrc = torch.empty(0)
    ref = torch.masked_scatter(empty, emask, esrc)
    with flag_gems.use_gems():
        got = torch.masked_scatter(empty, emask, esrc)
    assert got.shape == ref.shape


SELECT_CASES = [
    ((2, 8, 64, 64), (1, 8, 1, 64)),
    ((512, 512), (512, 1)),
    ((512, 512), (1, 512)),
    ((1024,), (1024,)),
]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape,mask_shape", SELECT_CASES)
def test_masked_select_broadcast(shape, mask_shape, dtype):
    gen = torch.Generator().manual_seed(sum(shape) * 13 + sum(mask_shape))
    inp = torch.randn(shape, generator=gen).to(dtype)
    mask = torch.rand(mask_shape, generator=gen) < 0.4

    ref = torch.masked_select(inp, mask)
    with flag_gems.use_gems():
        got = torch.masked_select(inp, mask)
    _assert_same(got, ref)
