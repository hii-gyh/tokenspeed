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

from tokenspeed_kernel_npu.ops.rotary_embedding import partial_rotary_mul_inplace

ROTARY_DIM = 64
MAX_POSITIONS = 1025


def _tables(device):
    inv_freq = 1.0 / (
        100000.0
        ** (
            torch.arange(0, ROTARY_DIM, 2, device=device, dtype=torch.float32)
            / ROTARY_DIM
        )
    )
    angles = (
        torch.arange(MAX_POSITIONS, device=device, dtype=torch.float32)[:, None]
        * inv_freq
    )
    cosine, sine = angles.cos(), angles.sin()
    # The fused operator reads one entry per rotated channel, so the adjacent
    # pair shares a value: cos[i], cos[i], sin[i], sin[i], ...
    return (
        cosine.repeat_interleave(2, dim=-1).contiguous(),
        sine.repeat_interleave(2, dim=-1).contiguous(),
        (-sine).repeat_interleave(2, dim=-1).contiguous(),
        inv_freq,
    )


def _reference(x, positions, inverse, inv_freq):
    """The torch complex path the fused operator replaces."""
    angle = positions.clamp_min(0).float().reshape(-1, 1) * inv_freq
    complex_freqs = torch.polar(torch.ones_like(angle), angle)
    if inverse:
        # The interface supplies -sin(angle), not sin(-angle). Device trig
        # approximations can differ by one FP32 ulp between those expressions,
        # which changes BF16 rounding at a small number of ties.
        complex_freqs = complex_freqs.conj()
    complex_freqs = complex_freqs.reshape(
        positions.numel(), *([1] * (x.ndim - 2)), ROTARY_DIM // 2
    )
    tail = torch.view_as_complex(
        x[..., -ROTARY_DIM:].float().contiguous().unflatten(-1, (-1, 2))
    )
    rotated = torch.view_as_real(tail * complex_freqs).flatten(-2).to(x.dtype)
    return torch.cat((x[..., :-ROTARY_DIM], rotated), dim=-1)


@pytest.mark.parametrize(
    "shape",
    [(1, 8, 512), (8, 8, 512), (64, 8, 512), (8, 1, 512), (8, 4, 128), (1, 4, 128)],
)
@pytest.mark.parametrize("inverse", [False, True])
def test_partial_rotary_mul_inplace_matches_complex_reference(shape, inverse):
    device = torch.device("npu:0")
    cos, sin, inverse_sin, inv_freq = _tables(device)

    x = torch.randn(*shape, device=device, dtype=torch.bfloat16).contiguous()
    positions = torch.arange(
        MAX_POSITIONS - 1 - shape[0],
        MAX_POSITIONS - 1,
        device=device,
        dtype=torch.int64,
    )
    expected = _reference(x.clone(), positions, inverse, inv_freq)

    out = partial_rotary_mul_inplace(
        x.clone(),
        positions,
        cos,
        inverse_sin if inverse else sin,
        (shape[-1] - ROTARY_DIM, shape[-1]),
    )

    # The operator is exact against the complex path it replaces: both apply
    # the same FP32 table entry, so any drift means a layout or slice mistake.
    assert torch.equal(out, expected)


def test_partial_rotary_mul_inplace_handles_strided_input():
    device = torch.device("npu:0")
    cos, sin, _, inv_freq = _tables(device)
    holder = torch.randn(4, 2, 512, device=device, dtype=torch.bfloat16)
    x = holder[:, 0]
    positions = torch.arange(4, device=device, dtype=torch.int64)
    expected = _reference(x.clone(), positions, False, inv_freq)

    out = partial_rotary_mul_inplace(x, positions, cos, sin, (448, 512))

    # The strided view is rotated through a contiguous copy, then written back,
    # so the caller still observes the rotation on its own tensor.
    assert torch.equal(out, expected)
    assert torch.equal(holder[:, 0], expected)


def test_partial_rotary_mul_inplace_rejects_mismatched_tables():
    device = torch.device("npu:0")
    cos, sin, _, _ = _tables(device)
    x = torch.randn(4, 1, 512, device=device, dtype=torch.bfloat16)
    positions = torch.arange(4, device=device, dtype=torch.int64)

    with pytest.raises(ValueError, match="rotated channel count"):
        partial_rotary_mul_inplace(x, positions, cos[:, :32], sin, (448, 512))

    with pytest.raises(ValueError, match="disagree with the input shape"):
        partial_rotary_mul_inplace(x, positions[:2], cos, sin, (448, 512))
