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

"""Ascend leaf for the V4.1 compressor tail write.

``compressor_tail_scatter_torch`` selects, per tail slot, the group's last
live row and then writes that row back. The reference does it with an argsort
over an int64 key: CANN has no AiCore argsort for integer dtypes, so the sort
alone runs on AiCpu at ~93us per call, and the surrounding masks, div/remainder
and gathers add a few hundred more launches per call. One Triton program per
token reproduces the same write with a single launch: a token writes only when
it is the last live token sharing its slot, which is exactly the row the
reference keeps, so the resulting cache bytes are identical.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_npu._triton import tl, triton

_ROW = 512


@triton.jit
def _compressor_tail_write_kernel(
    content,
    scores,
    tail,
    slots,
    capacity,
    tokens,
    content_stride,
    page_stride,
    row_stride,
    channel_stride,
    ROW: tl.constexpr,
):
    """Write one content/score pair for the last live token of each slot."""
    index = tl.program_id(0)
    slot = tl.load(slots + index).to(tl.int64)
    live = (slot >= 0) & (slot < capacity)
    # The reference clamps every slot into the field before computing the key,
    # so an out-of-range slot shares key 0 with the token that really owns it.
    target = tl.where(live, slot, 0)
    best = tl.zeros((), dtype=tl.int32)
    found = tl.zeros((), dtype=tl.int1)
    other = 0
    while other < tokens:
        peer = tl.load(slots + other).to(tl.int64)
        peer_live = (peer >= 0) & (peer < capacity)
        peer_target = tl.where(peer_live, peer, 0)
        same = peer_live & (peer_target == target)
        best = tl.where(same, other, best)
        found = found | same
        other += 1
    if live & found & (best == index):
        offsets = tl.arange(0, ROW)
        page = target // 2
        row = target % 2
        base = page.to(tl.int64) * page_stride + row.to(tl.int64) * row_stride
        source = index.to(tl.int64) * content_stride + offsets
        tl.store(tail + base + offsets, tl.load(content + source))
        tl.store(tail + base + channel_stride + offsets, tl.load(scores + source))


def compressor_tail_scatter_fused(
    content: torch.Tensor,
    scores: torch.Tensor,
    tail: torch.Tensor,
    slots: torch.Tensor,
) -> bool:
    """Write FP32 content/scores into the 2-row tail with one launch.

    Accepts the same operands as ``compressor_tail_scatter_torch``: FP32
    ``content``/``scores`` [T, 512], an FP32 ``tail`` [pages, 2, 2, 512] whose
    strides are honored, and int32/int64 ``slots`` [T]. Returns True when the
    fused leaf handled the call; False means the caller must use the torch
    reference, which keeps every dtype/stride combination working.
    """
    if content.dim() != 2 or content.shape[1] != _ROW:
        return False
    if scores.shape != content.shape:
        return False
    if content.dtype != torch.float32 or scores.dtype != torch.float32:
        return False
    if content.stride(1) != 1 or scores.stride(1) != 1:
        return False
    if content.device.type != "npu" or tail.device.type != "npu":
        return False
    if tail.dim() != 4 or tail.dtype != torch.float32:
        return False
    if tuple(tail.shape[1:3]) != (2, 2) or tail.shape[3] != _ROW:
        return False
    if tail.stride(3) != 1:
        return False
    if slots.dim() != 1 or slots.shape[0] != content.shape[0]:
        return False
    if slots.dtype not in (torch.int32, torch.int64) or slots.stride(0) != 1:
        return False
    tokens = content.shape[0]
    if tokens == 0:
        return True
    _compressor_tail_write_kernel[(tokens,)](
        content,
        scores,
        tail,
        slots,
        tail.shape[0] * 2,
        tokens,
        content.stride(0),
        tail.stride(0),
        tail.stride(1),
        tail.stride(2),
        ROW=_ROW,
        num_warps=4,
    )
    return True
