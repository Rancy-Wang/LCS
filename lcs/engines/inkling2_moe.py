# Adapted from the project Inkling2 depth engine (8137317b), see source-manifest.json.
"""Prefill and compact grouped expert kernels."""

import sgl_kernel
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from lcs.models.inkling2_weights import expert_matrix


@triton.jit
def _moe_gemm_kernel(
    A_ptr,
    W_ptr,
    C_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_pad_ptr,
    N_dim,
    K_dim,
    stride_am,
    stride_ak,
    stride_we,
    stride_wn,
    stride_wk,
    stride_cm,
    stride_cn,
    num_valid_tokens,
    topk_div: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    DIRECT: tl.constexpr = False,
):
    pid = tl.program_id(0)
    if DIRECT:
        num_pad = 8 * BLOCK_M
    else:
        num_pad = tl.load(num_tokens_post_pad_ptr)
    grid_m_active = tl.cdiv(num_pad, BLOCK_M)
    grid_n = tl.cdiv(N_dim, BLOCK_N)
    if pid >= grid_m_active * grid_n:
        return

    num_pid_in_group = GROUP_M * grid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(grid_m_active - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    expert_id = tl.load(expert_ids_ptr + pid_m)
    if expert_id < 0 or expert_id >= 128:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    if DIRECT:
        offs_tok = tl.where(offs_m == pid_m * BLOCK_M, pid_m, num_valid_tokens)
    else:
        offs_tok = tl.load(
            sorted_token_ids_ptr + offs_m, mask=offs_m < num_pad, other=num_valid_tokens
        )
    tok_mask = offs_tok < num_valid_tokens
    in_row = offs_tok // topk_div

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N_dim
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A_ptr + in_row[:, None] * stride_am + offs_k[None, :] * stride_ak
    w_ptrs = (
        W_ptr
        + expert_id * stride_we
        + offs_n[None, :] * stride_wn
        + offs_k[:, None] * stride_wk
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K_dim, BLOCK_K):
        k_mask = offs_k < (K_dim - k)
        a = tl.load(a_ptrs, mask=tok_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc = tl.dot(a, w, acc)
        a_ptrs += BLOCK_K * stride_ak
        w_ptrs += BLOCK_K * stride_wk

    c_ptrs = C_ptr + offs_tok[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(
        c_ptrs, acc.to(C_ptr.dtype.element_ty), mask=tok_mask[:, None] & n_mask[None, :]
    )


@triton.jit
def _softcapped_swiglu_kernel(
    GU_ptr, ACT_ptr, I_dim: tl.constexpr, BLOCK_I: tl.constexpr
):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    offs = col_blk * BLOCK_I + tl.arange(0, BLOCK_I)
    mask = offs < I_dim
    base_gu = GU_ptr + row * (2 * I_dim)
    g = tl.load(base_gu + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(base_gu + I_dim + offs, mask=mask, other=0.0).to(tl.float32)
    t_g = libdevice.tanh(g / 4.0)
    t_u = libdevice.tanh(u / 25.0)
    res = (4.0 * t_g) * tl.sigmoid(g) * (25.0 * t_u)
    tl.store(ACT_ptr + row * I_dim + offs, res.to(ACT_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _moe_reduce_k8_kernel(
    EXP_ptr, W_ptr, OUT_ptr, H_dim: tl.constexpr, BLOCK_H: tl.constexpr
):
    m = tl.program_id(0)
    ch_blk = tl.program_id(1)
    offs_h = ch_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs_h < H_dim
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    base_e = EXP_ptr + m * 8 * H_dim + offs_h
    base_w = W_ptr + m * 8
    for k in tl.static_range(8):
        val = tl.load(base_e + k * H_dim, mask=mask, other=0.0).to(tl.float32)
        wt = tl.load(base_w + k)
        acc += val * wt
    tl.store(OUT_ptr + m * H_dim + offs_h, acc.to(OUT_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _route(Logits, Bias, Ids, Weights, Valid):
    row = tl.program_id(0)
    i = tl.arange(0, 128)
    x = tl.sigmoid(tl.load(Logits + row * 128 + i))
    score = x + tl.load(Bias + i)
    total = 0.0
    for k in tl.static_range(8):
        idx = tl.argmax(score, axis=0)
        weight = tl.sum(tl.where(i == idx, x, 0.0), 0)
        tl.store(Ids + row * 8 + k, tl.where(tl.load(Valid + row), idx, 128))
        tl.store(Weights + row * 8 + k, weight)
        total += weight
        score = tl.where(i == idx, -float("inf"), score)
    for k in tl.static_range(8):
        wt = tl.load(Weights + row * 8 + k)
        tl.store(Weights + row * 8 + k, wt / (total + 1.0e-20) * 8.0)


def experts(x, lw, ids, weights, direct=False):
    """Exactly one 16-row tensor-core tile per active expert for T <= 6.
    T=1 has eight indexed blocks, with no sorting or padded route buffer.
    """
    m = x.shape[0]
    mk = m * 8
    bm = 16 if m <= 6 else 32

    def make(*shape, dtype=torch.bfloat16):
        return torch.empty(shape, device=x.device, dtype=dtype)

    if direct:
        assert m == 1
        sorted_ids = exp = num_pad = ids
        blocks = 8
    else:
        capacity = mk + 129 * (bm - 1)
        sorted_ids = make(capacity, dtype=torch.int32)
        exp = make(triton.cdiv(capacity, bm) + 1, dtype=torch.int32)
        num_pad = make(1, dtype=torch.int32)
        counts = make(130, dtype=torch.int32)
        sgl_kernel.moe_align_block_size(
            ids, 129, bm, sorted_ids, exp, num_pad, counts, True
        )
        blocks = min(mk, exp.numel())

    def project(inp, mat, divisor):
        n, k = mat.shape[1:]
        out = make(mk, n)
        _moe_gemm_kernel[(blocks * triton.cdiv(n, 64),)](
            inp,
            mat,
            out,
            sorted_ids,
            exp,
            num_pad,
            n,
            k,
            *inp.stride(),
            *mat.stride(),
            *out.stride(),
            mk,
            divisor,
            bm,
            64,
            64,
            4,
            direct,
            num_warps=4,
            num_stages=3,
        )
        return out

    gu = project(x, lw.gate_up_w, 8)
    act = make(mk, 1152)
    _softcapped_swiglu_kernel[(mk, 3)](gu, act, 1152, 512, num_warps=4)
    out = project(act, lw.down_w, 1)
    if m <= 6 and not direct:
        out.masked_fill_((ids.view(-1, 1) == 128), 0.0)
    result = torch.empty_like(x)
    _moe_reduce_k8_kernel[(m, 9)](
        out, weights, result, 2304, 256, num_warps=4, enable_fp_fusion=False
    )
    return result


def moe(x, lw, valid=None, trace=None, direct=True):
    x = x.view(-1, 2304)
    m = x.shape[0]
    if valid is None:
        scores = F.linear(x.float(), lw.router_w).sigmoid()
        ids = (scores + lw.router_bias).topk(8, sorted=False).indices
        weights = scores.gather(1, ids)
        weights = weights / (weights.sum(-1, keepdim=True) + 1.0e-20) * 8
        ids = ids.int()
    else:
        # M-independent routing matmul. No padding of the expert tensors.
        logit = F.linear(F.pad(x.float(), (0, 0, 0, 8 - m)), lw.router_w)
        ids = torch.empty((m, 8), dtype=torch.int32, device=x.device)
        weights = torch.empty_like(ids, dtype=torch.float32)
        _route[(m,)](logit, lw.router_bias, ids, weights, valid, num_warps=1)
    ids, perm = ids.sort(dim=-1)
    weights = weights.gather(1, perm)
    if trace is not None:
        trace.copy_(ids)
    return experts(x, lw, ids, weights, m == 1 and direct)


def ordered(x, lw):
    """Prefill GEMMs grouped by actual expert occupancy, with eager summation order.

    One host transfer of the histogram per layer. No ragged control flow in decode.
    """
    scores = F.linear(x.float(), lw.router_w).sigmoid()
    ids = (scores + lw.router_bias).topk(8, sorted=False).indices
    p = scores.gather(1, ids)
    weights = p / (p.sum(-1, keepdim=True) + 1e-20) * 8.0
    hist = ids.new_zeros(128)
    hist.scatter_add_(0, ids.flatten(), torch.ones_like(ids.flatten()))
    # The reference groups by expert, top-k slot, then token position.
    order = ids.T.flatten().argsort(stable=True)
    tok = order % len(x)
    sizes = hist.tolist()
    active = [i for i, c in enumerate(sizes) if c]
    pieces = x.index_select(0, tok).split([sizes[i] for i in active])
    gu = torch.cat(
        [
            F.linear(part, expert_matrix(lw, lw.gate_up_w, i))
            for i, part in zip(active, pieces)
        ]
    )
    g, u = gu.float().chunk(2, dim=-1)
    act = (
        torch.tanh(g / 4.0) * 4.0 * g.sigmoid() * (torch.tanh(u / 25.0) * 25.0)
    ).bfloat16()
    pieces = act.split([sizes[i] for i in active])
    down = torch.cat(
        [
            F.linear(part, expert_matrix(lw, lw.down_w, i))
            for i, part in zip(active, pieces)
        ]
    )
    output = torch.empty_like(down)
    output.index_copy_(0, tok * 8 + order // len(x), down)
    perm = ids.argsort(1)
    terms = (output.view(len(x), 8, -1) * weights.unsqueeze(-1)).gather(
        1, perm.unsqueeze(-1).expand(-1, -1, x.size(-1))
    )
    acc = terms[:, 0]
    for i in range(1, 8):
        acc = acc + terms[:, i]
    return acc.bfloat16()
