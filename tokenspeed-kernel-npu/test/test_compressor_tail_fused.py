# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")

from tokenspeed_kernel.ops.attention.dsv41.compressor_torch import (
    compressor_tail_scatter_torch,
)
from tokenspeed_kernel_npu.ops.dsv41_compressor import (
    compressor_tail_scatter_fused,
)

pytestmark = pytest.mark.skipif(
    not torch.npu.is_available(), reason="Ascend compressor tail tests require an NPU"
)

_PAGES = 64
_ROW = 512


def _field() -> torch.Tensor:
    return torch.randn(_PAGES, 2, 2, _ROW, device="npu", dtype=torch.float32)


def _operands(
    tokens: int, slots: list[int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    content = torch.randn(tokens, _ROW, device="npu", dtype=torch.float32)
    scores = torch.randn(tokens, _ROW, device="npu", dtype=torch.float32)
    return content, scores, torch.tensor(slots, device="npu", dtype=torch.int64)


def _check(content, scores, slots, field) -> None:
    reference = field.clone()
    compressor_tail_scatter_torch(content, scores, reference, slots)
    fused = field.clone()
    assert compressor_tail_scatter_fused(content, scores, fused, slots)
    torch.npu.synchronize()
    assert torch.equal(reference, fused)


@pytest.mark.parametrize("tokens", [1, 8, 128])
def test_distinct_slots_match_the_reference(tokens: int) -> None:
    slots = [index * 3 for index in range(tokens)]
    content, scores, slot_tensor = _operands(tokens, slots)
    _check(content, scores, slot_tensor, _field())


def test_shared_slots_keep_the_last_live_row() -> None:
    # Two tokens share slot 4 and three share slot 9; only the last live one
    # reaches the cache, and a repeated slot must not resurrect an older row.
    content, scores, slots = _operands(8, [0, 4, 9, -1, 4, 9, 11, 9])
    _check(content, scores, slots, _field())


def test_out_of_range_slots_skip_the_write() -> None:
    # Slot 0 stays untouched here, so the reference's clamped rewrite of an
    # inactive token lands on the value already stored there.
    content, scores, slots = _operands(6, [3, -1, 7, _PAGES * 2 + 5, 10, 13])
    _check(content, scores, slots, _field())


def test_honors_a_strided_field() -> None:
    # The caller hands over a channel slice of a wider arena, so the stride
    # between the content and score channels is not the row length.
    arena = torch.randn(_PAGES, 2, 2, 2, _ROW, device="npu", dtype=torch.float32)
    content, scores, slots = _operands(8, [index * 5 for index in range(8)])
    _check(content, scores, slots, arena[:, :, :, 0, :])


def test_unsupported_operands_fall_back() -> None:
    content, scores, slots = _operands(8, [index * 5 for index in range(8)])
    field = _field()
    assert not compressor_tail_scatter_fused(
        content.to(torch.bfloat16), scores, field, slots
    )
    assert not compressor_tail_scatter_fused(content, scores, field, slots[:4])
    # A channel-strided field keeps the element stride at 1; a strided element
    # axis is not the layout this leaf writes.
    assert not compressor_tail_scatter_fused(content, scores, field[..., ::2], slots)
