# Adapted from the project Inkling2 depth engine (8137317b), see source-manifest.json.
from typing import Tuple

import torch
import torch.nn.functional as F

H_DIM = 2304
RMS_EPS = 1e-6


def _block_attn_res_q1(
    blk_buf: torch.Tensor, n_blk: int, partial_fp32: torch.Tensor, q_w: torch.Tensor
) -> torch.Tensor:
    """Exact Inkling2LoopBlockAttentionResidual with num_queries=1 returning [B, Q, H] fp32."""
    # Concat block_states[..., :n_blk, :] + partial
    if n_blk == 0:
        stacked = partial_fp32.unsqueeze(-2)
    else:
        stacked = torch.cat(
            [blk_buf[:, :, :n_blk, :], partial_fp32.unsqueeze(-2)], dim=-2
        )
    stacked_n = stacked * torch.rsqrt(
        stacked.square().mean(dim=-1, keepdim=True) + RMS_EPS
    )
    logits = (stacked_n * q_w.view(1, 1, 1, H_DIM)).sum(dim=-1) * (H_DIM**-0.5)
    probs = F.softmax(logits, dim=-1).unsqueeze(-2)  # [B, Q, 1, M]
    return torch.matmul(probs, stacked_n).squeeze(-2)


def _block_attn_res_q3(
    blk_buf: torch.Tensor, n_blk: int, partial_fp32: torch.Tensor, q_w: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Inkling2LoopBlockAttentionResidual with num_queries=3 returning 3x [B, Q, H] fp32."""
    if n_blk == 0:
        stacked = partial_fp32.unsqueeze(-2)
    else:
        stacked = torch.cat(
            [blk_buf[:, :, :n_blk, :], partial_fp32.unsqueeze(-2)], dim=-2
        )
    stacked_n = stacked * torch.rsqrt(
        stacked.square().mean(dim=-1, keepdim=True) + RMS_EPS
    )
    # logits: [B, Q, M, 3] -> probs [B, Q, 3, M]
    logits = torch.matmul(stacked_n, q_w.t()) * (H_DIM**-0.5)
    probs = F.softmax(logits.transpose(-2, -1), dim=-1)
    out = torch.matmul(probs, stacked_n)  # [B, Q, 3, H]
    return out[:, :, 0, :], out[:, :, 1, :], out[:, :, 2, :]


def _compute_messages(
    prev_blk: torch.Tensor, prev_h_bf16: torch.Tensor, msg_q_layer: torch.Tensor
) -> torch.Tensor:
    """Exact Inkling2LoopMessageAttentionResidual: returns [B, Q, 4, H] fp32."""
    stacked = torch.cat(
        [prev_blk, prev_h_bf16.float().unsqueeze(-2)], dim=-2
    )  # [B, Q, 2, H]
    stacked_n = stacked * torch.rsqrt(
        stacked.square().mean(dim=-1, keepdim=True) + RMS_EPS
    )
    logits = torch.matmul(stacked_n, msg_q_layer.t()) * (H_DIM**-0.5)  # [B, Q, 2, 4]
    probs = F.softmax(logits.transpose(-2, -1), dim=-1)  # [B, Q, 4, 2]
    return torch.matmul(probs, stacked_n)  # [B, Q, 4, H]


def _apply_message_gate(
    h_fp32: torch.Tensor,
    msg_fp32: torch.Tensor,
    down_w: torch.Tensor,
    fg_w: torch.Tensor,
    mg_w: torch.Tensor,
) -> torch.Tensor:
    """Exact Inkling2LoopMessageGate in fp32."""
    hn = h_fp32 * torch.rsqrt(h_fp32.square().mean(dim=-1, keepdim=True) + RMS_EPS)
    mn = msg_fp32 * torch.rsqrt(msg_fp32.square().mean(dim=-1, keepdim=True) + RMS_EPS)
    cat = torch.cat([hn, mn], dim=-1).to(torch.bfloat16)
    g_h = F.linear(cat, down_w).float()
    fg = torch.tanh(F.linear(g_h, fg_w))
    mg = torch.tanh(F.linear(g_h, mg_w))
    return (1.0 - fg) * h_fp32 + mg * msg_fp32
