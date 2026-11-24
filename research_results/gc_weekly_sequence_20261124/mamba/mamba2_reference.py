"""Mamba-2 with a portable, unfused PyTorch SSD reference backend.

This is an independently written implementation of the scalar-identity SSD
recurrence and Mamba-2 block architecture, not Mamba-1 or an EMA substitute.
References checked 2026-11-12:
  Dao and Gu (2024), sections 5--7, https://arxiv.org/abs/2405.21060
  https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2_simple.py
  https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/ssd_minimal.py
The reference repository credits Tri Dao and Albert Gu and uses Apache-2.0:
https://github.com/state-spaces/mamba/blob/main/LICENSE
No upstream implementation or compiled kernel is vendored here.

We use one group for input-dependent B/C, scalar A per head, positive selective
dt, causal depthwise convolution, the D skip, and gate-before-RMS normalization.
Padding is removed from the token stream and restored as exact zero outputs;
it is not elapsed market time or a state reset. Real gaps need explicit inputs.
There is no residual connection or pre-norm inside this mixer; the caller owns
those. Weights and sequence arithmetic should normally be float32. This backend
supports Windows without Triton/causal-conv1d; official fused throughput claims
do not apply. Chunk-local matrices cost O(length * chunk_size); chunk boundary
states are composed by a logarithmic-depth associative scan, not a token loop.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


BACKEND = "mamba2_pytorch_ssd_reference"


def _decay_matrix(log_decay):
    """D[i,j] = exp(sum(a[j+1:i+1])) for j <= i, zero otherwise.

    Summing the segments directly avoids subtracting two long prefix sums.
    All valid rates supplied by Mamba2Block are nonpositive.
    """
    width = log_decay.shape[-1]
    positions = torch.arange(width, device=log_decay.device)
    past = positions[:, None] > positions[None, :]
    summands = log_decay.unsqueeze(-1).expand(*log_decay.shape, width)
    segments = summands.masked_fill(~past, 0).cumsum(-2)
    return segments.masked_fill(~(past | torch.eye(width, dtype=torch.bool,
                                                 device=log_decay.device)), -torch.inf).exp()


def _affine_prefix(decay, contribution):
    """Inclusive zero-initialized scan of s[k] = a[k]*s[k-1] + b[k]."""
    step = 1
    while step < decay.shape[-1]:
        propagated = decay[..., step:, None, None] * contribution[..., :-step, :, :]
        contribution = torch.cat((contribution[..., :step, :, :],
                                  contribution[..., step:, :, :] + propagated), dim=-3)
        decay = torch.cat((decay[..., :step],
                           decay[..., step:] * decay[..., :-step]), dim=-1)
        step *= 2
    return contribution


def ssd_chunk_scan(x, log_decay, b, c, chunk_size=32):
    """Evaluate discrete SSD and return (outputs, final_state).

    x[B,L,H,P] already includes dt; log_decay[B,L,H] is A*dt.
    b/c[B,L,G,N] have G=1 (shared) or G=H. The mathematical recurrence is
    S_t = exp(log_decay_t)*S_(t-1) + x_t outer b_t, y_t = S_t @ c_t,
    with zero initial state. final_state has shape [B,H,P,N].
    This function does not apply a D skip, gate, normalization, or padding mask.
    Float16/bfloat16 scan inputs are promoted to float32; float64 is preserved.
    """
    if x.ndim != 4 or log_decay.shape != x.shape[:3] or b.ndim != 4 or c.shape != b.shape:
        raise ValueError("SSD expects x[B,L,H,P], log_decay[B,L,H], b/c[B,L,G,N]")
    batch, length, heads, width = x.shape
    if b.shape[:2] != (batch, length) or b.shape[2] not in (1, heads):
        raise ValueError("B/C must share sequence dimensions, with one group or one per head")
    if not isinstance(chunk_size, int) or chunk_size < 1 or length < 1:
        raise ValueError("Positive chunk_size and nonempty sequences are required")
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    x, log_decay, b, c = (v.to(dtype) for v in (x, log_decay, b, c))
    block = min(length, chunk_size)
    padding = (-length) % block
    if padding:
        # Zero increments with a=0 leave the ending state unchanged.
        x = F.pad(x, (0, 0, 0, 0, 0, padding))
        log_decay = F.pad(log_decay, (0, 0, 0, padding))
        b = F.pad(b, (0, 0, 0, 0, 0, padding))
        c = F.pad(c, (0, 0, 0, 0, 0, padding))
    chunks = (length + padding) // block
    # Matrices are [batch, head/group, chunk, time, feature].
    x = x.reshape(batch, chunks, block, heads, width).permute(0, 3, 1, 2, 4)
    a = log_decay.reshape(batch, chunks, block, heads).permute(0, 3, 1, 2)
    b = b.reshape(batch, chunks, block, b.shape[2], b.shape[3]).permute(0, 3, 1, 2, 4)
    c = c.reshape(batch, chunks, block, c.shape[2], c.shape[3]).permute(0, 3, 1, 2, 4)

    local_kernel = torch.matmul(c, b.transpose(-1, -2)) * _decay_matrix(a)
    local_output = torch.matmul(local_kernel, x)
    # Reverse exclusive sum is the decay from a write until its chunk ends.
    tail = F.pad(a[..., 1:].flip(-1).cumsum(-1).flip(-1), (0, 1)).exp()
    writes = torch.matmul((x * tail.unsqueeze(-1)).transpose(-1, -2), b)
    chunk_ends = _affine_prefix(a.sum(-1).exp(), writes)
    chunk_starts = torch.cat((torch.zeros_like(chunk_ends[..., :1, :, :]),
                              chunk_ends[..., :-1, :, :]), dim=-3)
    carried = torch.matmul(c, chunk_starts.transpose(-1, -2)) * a.cumsum(-1).exp().unsqueeze(-1)
    output = (local_output + carried).permute(0, 2, 3, 1, 4)
    return output.reshape(batch, chunks * block, heads, width)[:, :length], chunk_ends[:, :, -1]


class Mamba2Block(nn.Module):
    """Causal Mamba-2 mixer [B,L,D] -> [B,L,D], with optional boolean mask.

    ``mask=False`` is absent padding. Leading, trailing, and interspersed
    padding all leave valid outputs equal to the corresponding compact stream.
    The backend is intentionally explicit in experiment metadata via ``backend``.
    ``d_model*expand`` must be divisible by ``headdim``.
    """

    backend = BACKEND

    def __init__(self, d_model, d_state=16, expand=2, headdim=16, d_conv=4, chunk_size=32):
        super().__init__()
        dimensions = (d_model, d_state, expand, headdim, d_conv, chunk_size)
        if any(not isinstance(v, int) or v < 1 for v in dimensions):
            raise ValueError("All Mamba-2 dimensions must be positive integers")
        self.d_model, self.d_state = d_model, d_state
        self.d_inner, self.headdim = d_model * expand, headdim
        self.d_conv, self.chunk_size = d_conv, chunk_size
        if self.d_inner % headdim:
            raise ValueError("d_model * expand must be divisible by headdim")
        self.nheads = self.d_inner // headdim
        conv_width = self.d_inner + 2 * d_state
        self.in_proj = nn.Linear(d_model, self.d_inner + conv_width + self.nheads, bias=False)
        self.conv = nn.Conv1d(conv_width, conv_width, d_conv, groups=conv_width, bias=True)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.norm_weight = nn.Parameter(torch.ones(self.d_inner))
        self.A_log = nn.Parameter(torch.empty(self.nheads).uniform_(1.0, 16.0).log())
        initial_dt = torch.empty(self.nheads).uniform_(math.log(.001), math.log(.1)).exp()
        self.dt_bias = nn.Parameter(initial_dt + torch.log(-torch.expm1(-initial_dt)))
        self.D = nn.Parameter(torch.ones(self.nheads))
        for parameter in (self.A_log, self.dt_bias, self.D):
            parameter._no_weight_decay = True

    def forward(self, x, mask=None):
        if x.ndim != 3 or x.shape[-1] != self.d_model or x.shape[1] < 1:
            raise ValueError("Expected nonempty x[B,L,d_model]")
        batch, length, _ = x.shape
        restore = None
        if mask is not None:
            if mask.shape != x.shape[:2] or mask.dtype != torch.bool or mask.device != x.device:
                raise ValueError("mask must be boolean [B,L] on the input device")
            restore = (mask.long().cumsum(-1) - 1).clamp_min(0)
            indices = restore.unsqueeze(-1).expand_as(x)
            x = torch.zeros_like(x).scatter_add(1, indices, x.masked_fill(~mask.unsqueeze(-1), 0))
            compact_mask = torch.arange(length, device=x.device)[None, :] < mask.sum(-1, keepdim=True)
        projected = self.in_proj(x)
        z, conv_input, dt = projected.split((self.d_inner, self.d_inner + 2 * self.d_state,
                                            self.nheads), dim=-1)
        convolved = F.silu(self.conv(F.pad(conv_input.transpose(1, 2), (self.d_conv - 1, 0))))
        values, b, c = convolved.transpose(1, 2).split((self.d_inner, self.d_state, self.d_state), dim=-1)
        # Keep transition/exponential and RMS arithmetic out of autocast.
        work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=x.device.type, enabled=False):
            values = values.to(work_dtype).reshape(batch, length, self.nheads, self.headdim)
            dt = F.softplus(dt.to(work_dtype) + self.dt_bias.to(work_dtype))
            if mask is not None:
                dt = dt.masked_fill(~compact_mask.unsqueeze(-1), 0)
            a = -self.A_log.to(work_dtype).exp() * dt
            y, _ = ssd_chunk_scan(values * dt.unsqueeze(-1), a,
                                  b.to(work_dtype).unsqueeze(-2), c.to(work_dtype).unsqueeze(-2),
                                  self.chunk_size)
            y = y + values * self.D.to(work_dtype)[None, None, :, None]
            y = y.reshape(batch, length, self.d_inner) * F.silu(z.to(work_dtype))
            y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-5) * self.norm_weight.to(work_dtype)
        output = self.out_proj(y.to(projected.dtype))
        if mask is not None:
            output = output.gather(1, restore.unsqueeze(-1).expand_as(output))
            output = output.masked_fill(~mask.unsqueeze(-1), 0)
        return output
