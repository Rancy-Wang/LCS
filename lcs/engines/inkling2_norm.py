# Adapted from the project Inkling2 depth engine (8137317b), see source-manifest.json.
from typing import Optional

import torch
import triton
import triton.language as tl

RMS_EPS = 1e-6


@triton.jit
def _rms_norm_kernel(
    X_ptr,
    W_ptr,
    Y_ptr,
    stride_x,
    stride_y,
    H_dim: tl.constexpr,
    eps: tl.constexpr,
    HAS_W: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H_dim
    x = tl.load(X_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / H_dim
    rstd = tl.rsqrt(var + eps)
    y = x * rstd
    if HAS_W:
        w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = y * w
    tl.store(Y_ptr + row * stride_y + offs, y.to(Y_ptr.dtype.element_ty), mask=mask)


def rms_norm_out(
    x: torch.Tensor, w: Optional[torch.Tensor], out: torch.Tensor, eps: float = RMS_EPS
):
    flat_x = x.reshape(-1, x.shape[-1])
    flat_o = out.reshape(-1, out.shape[-1])
    M, H = flat_x.shape
    BLOCK_H = triton.next_power_of_2(H)
    _rms_norm_kernel[(M,)](
        flat_x,
        w if w is not None else flat_x,
        flat_o,
        flat_x.stride(0),
        flat_o.stride(0),
        H,
        eps,
        HAS_W=(w is not None),
        BLOCK_H=BLOCK_H,
        num_warps=8 if BLOCK_H >= 2048 else 4,
    )


@triton.jit
def _q_norm_clip_log_kernel(
    Q_ptr,  # [B, Q, 24, 128] bf16
    Scale_ptr,  # [24, 128] fp32
    Pos_ptr,  # [B, Q] int32
    Out_ptr,  # [B, H, Q, D] bf16 (transposed for attn or [B, Q, H, D])
    sq_b,
    sq_q,
    sq_h,
    so_b,
    so_q,
    so_h,
    Q_len,
    qk_clip: tl.constexpr,
    use_log: tl.constexpr,
    D_dim: tl.constexpr,
):
    b = tl.program_id(0)
    q = tl.program_id(1)
    h = tl.program_id(2)
    offs = tl.arange(0, D_dim)
    x = tl.load(Q_ptr + b * sq_b + q * sq_q + h * sq_h + offs).to(tl.float32)
    sc = tl.load(Scale_ptr + h * D_dim + offs)
    x = x * sc
    norm = tl.sqrt(tl.sum(x * x, axis=0))
    clip = tl.minimum(qk_clip / (norm + 1e-6), 1.0)
    x = x * clip
    if use_log:
        pos = tl.load(Pos_ptr + b * Q_len + q).to(tl.float32)
        ratio = tl.maximum((pos + 1.0) / 8192.0, 1.0)
        x = x.to(tl.bfloat16).to(tl.float32) * (1.0 + 0.1 * tl.log(ratio))
    tl.store(
        Out_ptr + b * so_b + q * so_q + h * so_h + offs, x.to(Out_ptr.dtype.element_ty)
    )


@triton.jit
def _rel_norm_clip_log_kernel(
    R_ptr,  # [B, Q, 24, 16] bf16
    Scale_ptr,  # [24, 16] fp32
    Pos_ptr,  # [B, Q] int32
    Out_ptr,  # [B, Q, 24, 16] bf16
    Q_len,
    rel_clip: tl.constexpr,
    use_log: tl.constexpr,
    D_REL_dim: tl.constexpr,
):
    b = tl.program_id(0)
    q = tl.program_id(1)
    h = tl.program_id(2)
    offs = tl.arange(0, D_REL_dim)
    idx = ((b * Q_len + q) * 24 + h) * D_REL_dim + offs
    x = tl.load(R_ptr + idx).to(tl.float32)
    sc = tl.load(Scale_ptr + h * D_REL_dim + offs)
    x = x * sc
    norm = tl.sqrt(tl.sum(x * x, axis=0))
    x = x * tl.minimum(rel_clip / (norm + 1e-6), 1.0)
    if use_log:
        pos = tl.load(Pos_ptr + b * Q_len + q).to(tl.float32)
        ratio = tl.maximum((pos + 1.0) / 8192.0, 1.0)
        x = x.to(tl.bfloat16).to(tl.float32) * (1.0 + 0.1 * tl.log(ratio))
    tl.store(Out_ptr + idx, x.to(Out_ptr.dtype.element_ty))
