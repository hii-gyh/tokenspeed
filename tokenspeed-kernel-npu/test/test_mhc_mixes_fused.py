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

"""Equivalence tests for the fused mHC coefficient operator."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from tokenspeed_kernel_npu.ops.mhc import mhc_mixes_fused

HC = 4
HC_EPS = 1e-6
NORM_EPS = 1e-6
ITERS = 20
# FP32 summation order differs between the fused kernel and the reference,
# so coefficients agree to roughly 1e-4 relative rather than bitwise.
TOL = 2e-3


def _tables(hidden: int, device: torch.device):
    generator = torch.Generator(device="cpu").manual_seed(1234)
    weight = (
        torch.rand(24, HC * hidden, generator=generator, dtype=torch.float32) * 0.04
        - 0.02
    )
    scale = torch.tensor([1.0, 0.5, 0.25], dtype=torch.float32)
    base = torch.linspace(-0.2, 0.2, 24, dtype=torch.float32)
    return (
        weight.to(device).contiguous(),
        scale.to(device),
        base.to(device),
    )


def _reference(residual, weight, scale, base):
    from tokenspeed_kernel.ops.residual import mhc_sinkhorn

    flat = residual.flatten(-2).float()
    rstd = torch.rsqrt(flat.square().mean(-1, keepdim=True) + NORM_EPS)
    mixes = F.linear(flat, weight) * rstd
    pre = torch.sigmoid(mixes[..., :HC] * scale[0] + base[:HC]) + HC_EPS
    post = 2 * torch.sigmoid(mixes[..., HC : 2 * HC] * scale[1] + base[HC : 2 * HC])
    comb = (
        (mixes[..., 2 * HC :] * scale[2] + base[2 * HC :])
        .unflatten(-1, (HC, HC))
        .softmax(-1)
        + HC_EPS
    ).contiguous()
    return pre, post, mhc_sinkhorn(comb, HC_EPS, ITERS)


@pytest.mark.parametrize("tokens", [1, 8, 32])
@pytest.mark.parametrize("hidden", [128, 5120])
def test_mhc_mixes_fused_matches_reference(tokens, hidden):
    device = torch.device("npu:0")
    weight, scale, base = _tables(hidden, device)
    generator = torch.Generator(device="cpu").manual_seed(7)
    residual = torch.randn(
        tokens, HC, hidden, generator=generator, dtype=torch.bfloat16
    ).to(device)
    pre, post, comb = mhc_mixes_fused(
        residual, weight, scale, base, NORM_EPS, HC_EPS, ITERS
    )
    pre_ref, post_ref, comb_ref = _reference(residual, weight, scale, base)

    assert pre.shape == (tokens, HC) and pre.dtype == torch.float32
    assert post.shape == (tokens, HC)
    assert comb.shape == (tokens, HC, HC) and comb.is_contiguous()
    for name, got, want in (("pre", pre, pre_ref), ("post", post, post_ref)):
        assert (got - want).abs().max().item() < TOL, name
    assert (comb - comb_ref).abs().max().item() < TOL


def test_mhc_mixes_fused_accepts_strided_rows():
    """Rows selected out of a padded batch must produce the same coefficients."""
    device = torch.device("npu:0")
    hidden = 512
    weight, scale, base = _tables(hidden, device)
    generator = torch.Generator(device="cpu").manual_seed(11)
    padded = torch.randn(6, HC, hidden, generator=generator, dtype=torch.bfloat16).to(
        device
    )
    rows = padded[1::2]
    assert not rows.is_contiguous()

    pre, post, comb = mhc_mixes_fused(
        rows, weight, scale, base, NORM_EPS, HC_EPS, ITERS
    )
    pre_ref, post_ref, comb_ref = _reference(rows.contiguous(), weight, scale, base)
    assert (pre - pre_ref).abs().max().item() < TOL
    assert (post - post_ref).abs().max().item() < TOL
    assert (comb - comb_ref).abs().max().item() < TOL


def test_mhc_mixes_fused_rejects_bad_contract():
    device = torch.device("npu:0")
    weight, scale, base = _tables(512, device)
    residual = torch.zeros(2, HC, 512, dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="residual"):
        mhc_mixes_fused(
            torch.zeros(2, 3, 512, dtype=torch.bfloat16, device=device),
            weight,
            scale,
            base,
            NORM_EPS,
            HC_EPS,
            ITERS,
        )
    with pytest.raises(ValueError, match="projection"):
        mhc_mixes_fused(residual, weight[:, :512], scale, base, NORM_EPS, HC_EPS, ITERS)
    with pytest.raises(ValueError, match="Sinkhorn"):
        mhc_mixes_fused(residual, weight, scale, base, NORM_EPS, HC_EPS, 0)
