# Adapted from the project Inkling2 depth engine (8137317b), see source-manifest.json.
"""GPU-resident causal prefill shared by both generation paths."""

import math
from typing import Optional

import torch
import torch.nn.functional as F

from lcs.models.inkling2_weights import LayerWeights

from .inkling2_moe import moe
from .inkling2_norm import (
    _q_norm_clip_log_kernel,
    _rel_norm_clip_log_kernel,
    rms_norm_out,
)
from .inkling2_residual import (
    _apply_message_gate,
    _block_attn_res_q1,
    _block_attn_res_q3,
    _compute_messages,
)

H_DIM, HEAD_DIM, N_HEADS, N_KV_HEADS, D_REL = 2304, 128, 24, 8, 16
QK_CLIP, REL_CLIP, RMS_EPS = 22.627416997969522, 8.0, 1e-6


def causal(q, k, v, rel, sink, sliding):
    # Preserve BF16 rounding before the sink softmax. Limit transient scores.
    S = q.shape[0]
    k = k.transpose(0, 1).repeat_interleave(3, 0)
    v = v.transpose(0, 1).repeat_interleave(3, 0)
    rows = []
    for a in range(0, S, 512):
        b = min(a + 512, S)
        lo = max(0, a - 1023) if sliding else 0
        d = torch.arange(a, b, device=q.device)[:, None] - torch.arange(
            lo, b, device=q.device
        )
        bias = (
            rel[a:b]
            .transpose(0, 1)
            .gather(2, d.clamp(0, 1023)[None].expand(24, -1, -1))
        )
        bias.masked_fill_(d >= 1024, 0)
        scores = (q[a:b].transpose(0, 1) @ k[:, lo:b].transpose(1, 2)) * (128**-0.5)
        scores += bias
        scores.masked_fill_((d < 0) | (d >= 1024) if sliding else d < 0, -torch.inf)
        logits = torch.cat((scores, sink[a:b].T.unsqueeze(-1)), dim=-1)
        probs = logits.float().softmax(-1)[..., :-1].bfloat16()
        rows.append((probs @ v[:, lo:b]).transpose(0, 1))
    return torch.cat(rows, 0).contiguous()


@torch.inference_mode()
def prefill(w, prompt_ids):
    slots = len(w.layout.physical)
    dev = w.device
    S = len(prompt_ids)
    ids_t = torch.tensor([prompt_ids], device=dev, dtype=torch.long)
    pos_1d = torch.arange(S, device=dev, dtype=torch.int32)
    pos_2d = pos_1d.unsqueeze(0)

    k_all = torch.empty(
        (slots, N_KV_HEADS, S, HEAD_DIM), device=dev, dtype=torch.bfloat16
    )
    v_all = torch.empty(
        (slots, N_KV_HEADS, S, HEAD_DIM), device=dev, dtype=torch.bfloat16
    )
    ck_all = torch.zeros((slots, 1024, 3), device=dev, dtype=torch.bfloat16)
    cv_all = torch.zeros((slots, 1024, 3), device=dev, dtype=torch.bfloat16)
    ca_all = torch.zeros((slots, H_DIM, 3), device=dev, dtype=torch.bfloat16)
    cm_all = torch.zeros((slots, H_DIM, 3), device=dev, dtype=torch.bfloat16)

    def _prefill_sconv_static(
        x_sqh: torch.Tensor, conv_w: torch.Tensor, conv_state_out: torch.Tensor
    ):
        # x_sqh: [S, C] bf16 -> [1, C, S] fp32
        xc = x_sqh.t().unsqueeze(0).float()
        if S >= 3:
            conv_state_out.copy_(x_sqh[-3:].t())
        else:
            conv_state_out[:, -S:].copy_(x_sqh.t())
        conv_out = F.conv1d(xc, conv_w.unsqueeze(1), padding=3, groups=x_sqh.shape[1])[
            :, :, :S
        ]
        return (
            ((conv_out + xc) / math.sqrt(5.0))
            .squeeze(0)
            .t()
            .to(torch.bfloat16)
            .contiguous()
        )

    def _prefill_sconv_dynamic(
        x_sqh: torch.Tensor,
        dyn_in: torch.Tensor,
        sw: torch.Tensor,
        wp: torch.Tensor,
        conv_state_out: torch.Tensor,
    ):
        if S >= 3:
            conv_state_out.copy_(x_sqh[-3:].t())
        else:
            conv_state_out[:, -S:].copy_(x_sqh.t())
        dw = F.linear(dyn_in, wp).float().view(S, N_KV_HEADS, 1, 4)
        wts = sw.t().view(N_KV_HEADS, HEAD_DIM, 4) + dw  # [S, 8, 128, 4]
        xc = F.pad(x_sqh.float().t().unsqueeze(0), (3, 0))  # [1, 1024, S+3]
        win = (
            xc.unfold(-1, 4, 1)
            .flip(-1)
            .squeeze(0)
            .transpose(0, 1)
            .view(S, N_KV_HEADS, HEAD_DIM, 4)
        )
        out = ((win * wts).sum(-1).view(S, 1024) + x_sqh.float()) / 3.0
        return out.to(torch.bfloat16).contiguous()

    def _rms(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        out = torch.empty((x.shape[0], x.shape[1]), device=dev, dtype=torch.bfloat16)
        rms_norm_out(x, weight, out)
        return out

    h = F.embedding(ids_t, w.embed_w)[0]  # [S, H] bf16
    blk = torch.empty((1, S, 5, H_DIM), device=dev, dtype=torch.float32)
    n_blk = 0

    def _run_prefill_layer(lw: LayerWeights, slot: int, msgs: Optional[torch.Tensor]):
        nonlocal h, n_blk

        blk_res = h

        if lw.is_sliding:
            if lw.attn_res_q is None:
                af = h.float()
            else:
                af = _block_attn_res_q1(
                    blk.view(1, S, 5, H_DIM),
                    n_blk,
                    h.float().unsqueeze(0),
                    lw.attn_res_q,
                ).squeeze(0)
            if msgs is None:
                q_in = _rms(af, lw.in_ln_single)
                k_in = v_in = q_in
            else:
                mq, mk, mv, mm = msgs.unbind(-2)
                q_in = _rms(
                    _apply_message_gate(af, mq, lw.q_mg_down, lw.q_mg_fg, lw.q_mg_mg),
                    lw.in_ln_single,
                )
                k_in = _rms(
                    _apply_message_gate(af, mk, lw.k_mg_down, lw.k_mg_fg, lw.k_mg_mg),
                    lw.in_ln_single,
                )
                v_in = _rms(
                    _apply_message_gate(af, mv, lw.v_mg_down, lw.v_mg_fg, lw.v_mg_mg),
                    lw.in_ln_single,
                )
        else:
            qf, kf, vf = _block_attn_res_q3(
                blk.view(1, S, 5, H_DIM), n_blk, h.float().unsqueeze(0), lw.attn_res_q
            )
            qf, kf, vf = qf.squeeze(0), kf.squeeze(0), vf.squeeze(0)
            if msgs is not None:
                mq, mk, mv, mm = msgs.unbind(-2)
                qf = _apply_message_gate(qf, mq, lw.q_mg_down, lw.q_mg_fg, lw.q_mg_mg)
                kf = _apply_message_gate(kf, mk, lw.k_mg_down, lw.k_mg_fg, lw.k_mg_mg)
                vf = _apply_message_gate(vf, mv, lw.v_mg_down, lw.v_mg_fg, lw.v_mg_mg)
            q_in = _rms(qf, lw.q_in_ln)
            k_in = _rms(kf, lw.k_in_ln)
            v_in = _rms(vf, lw.v_in_ln)

        q_lin = F.linear(q_in, lw.q_w).view(1, S, N_HEADS, HEAD_DIM)
        q_ready = torch.empty_like(q_lin)
        _q_norm_clip_log_kernel[(1, S, N_HEADS)](
            q_lin,
            lw.q_norm_scale,
            pos_2d,
            q_ready,
            q_lin.stride(0),
            q_lin.stride(1),
            q_lin.stride(2),
            q_ready.stride(0),
            q_ready.stride(1),
            q_ready.stride(2),
            S,
            QK_CLIP,
            (not lw.is_sliding),
            HEAD_DIM,
        )
        k_lin = F.linear(k_in, lw.k_w)
        v_lin = F.linear(v_in, lw.v_w)
        if lw.is_sliding:
            kc = _prefill_sconv_static(k_lin, lw.k_conv_static, ck_all[slot]).view(
                S, N_KV_HEADS, HEAD_DIM
            )
            vc = _prefill_sconv_static(v_lin, lw.v_conv_static, cv_all[slot]).view(
                S, N_KV_HEADS, HEAD_DIM
            )
        else:
            kc = _prefill_sconv_dynamic(
                k_lin, k_in, lw.k_conv_static, lw.k_conv_wp, ck_all[slot]
            ).view(S, N_KV_HEADS, HEAD_DIM)
            vc = _prefill_sconv_dynamic(
                v_lin, v_in, lw.v_conv_static, lw.v_conv_wp, cv_all[slot]
            ).view(S, N_KV_HEADS, HEAD_DIM)

        # Clip K & Norm V
        kf_c = kc.float()
        kn = torch.linalg.vector_norm(kf_c, dim=-1, keepdim=True)
        k_normed = (
            (kf_c * (QK_CLIP / (kn + 1e-6)).clamp(max=1.0))
            .to(torch.bfloat16)
            .contiguous()
        )
        vf_c = vc.float()
        v_normed = (
            (vf_c * torch.rsqrt(vf_c.square().mean(-1, keepdim=True) + RMS_EPS))
            .to(torch.bfloat16)
            .contiguous()
        )

        k_all[slot].copy_(k_normed.transpose(0, 1))
        v_all[slot].copy_(v_normed.transpose(0, 1))

        # RelBias & Sink
        rel_st = F.linear(q_in, lw.rel_lin_w).view(1, S, N_HEADS, D_REL)
        _rel_norm_clip_log_kernel[(1, S, N_HEADS)](
            rel_st,
            lw.rel_norm_scale,
            pos_2d,
            rel_st,
            S,
            REL_CLIP,
            (not lw.is_sliding),
            D_REL,
        )
        rel_logits = torch.matmul(
            rel_st.squeeze(0), lw.rel_proj
        ).contiguous()  # [S, 24, 1024]
        sinks = F.linear(q_in, lw.sink_w).contiguous()  # [S, 24]

        a_out = causal(q_ready[0], k_normed, v_normed, rel_logits, sinks, lw.is_sliding)
        gate = torch.sigmoid(F.linear(q_in, lw.o_gate_w).float())
        o_in = (a_out.view(S, N_HEADS * HEAD_DIM).float() * gate).to(torch.bfloat16)
        o_out = F.linear(o_in, lw.o_w)
        pa_out = _prefill_sconv_static(o_out, lw.post_attn_conv_w, ca_all[slot])

        af_res = pa_out.float()
        if lw.is_boundary:
            blk[0, :, n_blk, :].copy_(blk_res.float())
            n_blk += 1
            res = af_res
        else:
            res = blk_res.float() + af_res

        mf_res = _block_attn_res_q1(
            blk.view(1, S, 5, H_DIM), n_blk, res.unsqueeze(0), lw.mlp_res_q
        ).squeeze(0)
        if msgs is not None:
            mf_res = _apply_message_gate(
                mf_res, mm, lw.m_mg_down, lw.m_mg_fg, lw.m_mg_mg
            )
        m_out = moe(_rms(mf_res, lw.post_attn_ln), lw)
        pm_out = _prefill_sconv_static(m_out, lw.post_mlp_conv_w, cm_all[slot])
        h = (res + pm_out.float()).to(torch.bfloat16)

    for lidx in range(6):
        _run_prefill_layer(w.layers[lidx], lidx, None)
    pre_h, pre_blk = h, blk[:, :, :1].clone()
    for r in range(1, w.layout.passes + 1):
        if r > 1:
            prev_h, prev_blk = h, blk[:, :, 2:3].clone()
            h = pre_h
            blk[:, :, :1].copy_(pre_blk)
            n_blk = 1
        for offset in range(12):
            msg = (
                None
                if r == 1
                else _compute_messages(prev_blk, prev_h[None], w.msg_res_q[offset])[0]
            )
            _run_prefill_layer(w.layers[6 + offset], w.layout.core(r) + offset, msg)
    assert n_blk == 3
    for lidx in range(18, 24):
        _run_prefill_layer(w.layers[lidx], lidx, None)
    assert n_blk == 4
    final = _block_attn_res_q1(blk[:, -1:], 4, h[None, -1:].float(), w.final_res_q)[0]
    logits = F.linear(_rms(final, w.final_norm_w), w.lm_head_w).float()
    return dict(
        length=S,
        logits=30 * torch.tanh(logits / 30),
        kv=(k_all, v_all),
        conv=(ck_all, cv_all, ca_all, cm_all),
        layout=w.layout,
    )
