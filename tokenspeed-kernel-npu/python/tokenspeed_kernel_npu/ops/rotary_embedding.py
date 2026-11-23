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

"""Ascend rotary embedding operator."""

from __future__ import annotations

import torch
import torch_npu


def apply_rope(
    *,
    positions: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    head_size: int,
    cos_sin_cache: torch.Tensor,
    is_neox: bool = True,
    q_rope_out: torch.Tensor | None = None,
    k_rope_out: torch.Tensor | None = None,
) -> None:
    """Apply RoPE to Q and K, writing into outputs or the inputs in place."""
    q_out, k_out = torch_npu.npu_mrope(
        positions,
        q,
        k,
        cos_sin_cache.to(q.dtype),
        head_size,
        mrope_section=[0, 0, 0],
        rotary_mode="half" if is_neox else "interleave",
    )
    (q if q_rope_out is None else q_rope_out).copy_(q_out)
    (k if k_rope_out is None else k_rope_out).copy_(k_out)


def partial_rotary_mul_inplace(
    values: torch.Tensor,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    partial_slice: tuple[int, int],
) -> torch.Tensor:
    """Rotate ``values``' trailing RoPE channels in place with one fused operator.

    The adjacent-pair (interleaved) rotation that DeepSeek V4.1 uses is one
    ``aclnnInplacePartialRotaryMul`` launch, where the decomposed torch complex
    path costs several elementwise launches per call site.

    Args:
        values: Writable BF16 tensor ``[tokens, ..., head_dim]``. Strided inputs
            are rotated through a contiguous copy and written back, so the
            caller still gets the same tensor rotated in place.
        positions: Token positions, any shape flattened to ``tokens``.
        cos: FP32 ``[max_positions, rotary_dim]`` interleaved cosine table.
        sin: FP32 ``[max_positions, rotary_dim]`` interleaved sine table. Pass a
            negated table to undo the rotation.
        partial_slice: ``(start, end)`` of the rotated channels in ``head_dim``.

    Returns:
        The same ``values`` tensor, rotated in place.
    """
    start, end = partial_slice
    rotary_dim = end - start
    if cos.shape[-1] != rotary_dim or sin.shape[-1] != rotary_dim:
        raise ValueError("cos/sin tables must match the rotated channel count")
    tokens = values.shape[0]
    head_dim = values.shape[-1]
    if positions.numel() != tokens or not 0 <= start <= end <= head_dim:
        raise ValueError("positions or partial_slice disagree with the input shape")
    if not values.is_contiguous():
        staging = values.contiguous()
        _rotate_(staging, positions, cos, sin, start, end)
        values.copy_(staging)
        return values
    _rotate_(values, positions, cos, sin, start, end)
    return values


def _cann_transformer_ops():
    """Import the CANN transformer ops so ``torch.ops.cann_ops_transformer`` exists."""
    import cann_ops_transformer  # noqa: F401

    return torch.ops.cann_ops_transformer


def _rotate_(
    values: torch.Tensor,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    start: int,
    end: int,
) -> torch.Tensor:
    """Rotate a contiguous ``[tokens, ..., head_dim]`` tensor in place."""
    rotary_dim = end - start
    tokens = values.shape[0]
    head_dim = values.shape[-1]
    heads = values.numel() // (tokens * head_dim)
    view = values.view(tokens, 1, heads, head_dim)
    index = positions.reshape(-1).to(torch.int64).clamp_min(0)
    cos_rows = cos.index_select(0, index).reshape(tokens, 1, 1, rotary_dim)
    sin_rows = sin.index_select(0, index).reshape(tokens, 1, 1, rotary_dim)
    _cann_transformer_ops().inplace_partial_rotary_mul(
        view, cos_rows, sin_rows, rotary_mode="interleave", partial_slice=[start, end]
    )
    return values


__all__ = ["apply_rope", "partial_rotary_mul_inplace"]
