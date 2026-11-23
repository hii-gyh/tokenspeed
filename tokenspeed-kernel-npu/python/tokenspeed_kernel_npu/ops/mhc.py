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

"""Ascend mHC coefficient operators."""

from __future__ import annotations

import torch
import torch_npu  # noqa: F401

_HC_MULT = 4
_VENDOR_OPS_READY = False


def _ensure_vendor_ops() -> None:
    """Import the vendor package that registers ``torch.ops.cann_ops_transformer``."""
    global _VENDOR_OPS_READY
    if _VENDOR_OPS_READY:
        return
    import cann_ops_transformer  # noqa: F401  (registers the fused operators)

    _VENDOR_OPS_READY = True


def mhc_mixes_fused(
    residual: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    norm_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Derive mHC pre/post/combine coefficients with one fused operator.

    ``aclnnMhcPreSinkhorn`` runs the residual RMS scale, the mixing projection,
    the three sigmoid/softmax branches, and the Sinkhorn iterations as one
    launch, where the decomposed torch path costs a dozen elementwise launches
    plus a standalone FP32 GEMV per call.

    Only the coefficient outputs are used. The operator also collapses the
    streams with the coefficients it just produced, but this model collapses
    with the PREVIOUS sublayer's pre-mix, so that output is discarded.

    It is deliberately off the model's forward path: measured against the
    decomposed chain it is neutral on throughput and 1.6 ms/step worse on ITL,
    because the discarded collapse and the Sinkhorn traces cost work the
    decomposed chain can overlap. It stays as the tested capability a
    whole-block ``mega_mhc`` port would build on.

    Args:
        residual: Contiguous BF16 residual streams ``[T, 4, H]``.
        weight: Contiguous FP32 mixing projection ``[24, 4 * H]``.
        scale: Contiguous FP32 pre/post/combine scales ``[3]``.
        base: Contiguous FP32 mixing biases ``[24]``.
        norm_eps: Epsilon of the residual RMS scale.
        hc_eps: Epsilon added to the pre-mix and inside Sinkhorn.
        sinkhorn_iters: Positive Sinkhorn iteration count.

    Returns:
        FP32 pre ``[T, 4]``, post ``[T, 4]`` and combine ``[T, 4, 4]``
        coefficients, with the combine axes being input then output stream.
    """
    _ensure_vendor_ops()
    if residual.ndim != 3 or residual.shape[1] != _HC_MULT:
        raise ValueError("mhc_mixes_fused requires residual [T,4,H]")
    if residual.dtype != torch.bfloat16:
        raise ValueError("mhc_mixes_fused requires a BF16 residual")
    if weight.shape != (24, _HC_MULT * residual.shape[-1]):
        raise ValueError("mhc_mixes_fused mixing projection shape disagrees")
    if scale.shape != (3,) or base.shape != (24,):
        raise ValueError("mhc_mixes_fused requires FP32 scale [3] and base [24]")
    if any(
        not tensor.is_contiguous() or tensor.device != residual.device
        for tensor in (weight, scale, base)
    ):
        raise ValueError("mhc_mixes_fused requires contiguous colocated parameters")
    if sinkhorn_iters < 1:
        raise ValueError("mhc_mixes_fused requires a positive Sinkhorn iteration")
    tokens = residual.shape[0]
    if tokens == 0:
        raise ValueError("mhc_mixes_fused requires at least one token")
    # The operator's 3D (TND) form is Ascend 950/960 only; 910B takes [B,S,HC,H].
    # Rows selected out of a larger batch arrive strided, so normalize the layout.
    streams = residual.contiguous().unsqueeze(0)
    outputs = torch.ops.cann_ops_transformer.mhc_pre_sinkhorn(
        streams,
        weight,
        scale,
        base,
        _HC_MULT,
        int(sinkhorn_iters),
        float(hc_eps),
        float(norm_eps),
        True,
    )
    pre, post, comb = outputs[3], outputs[1], outputs[2]
    return (
        pre.reshape(tokens, _HC_MULT),
        post.reshape(tokens, _HC_MULT),
        comb.reshape(tokens, _HC_MULT, _HC_MULT),
    )


__all__ = ["mhc_mixes_fused"]
