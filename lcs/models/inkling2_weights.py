# Adapted from the project Inkling2 depth engine (8137317b), see source-manifest.json.
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import torch

from .inkling2 import GLOBAL, Layout


@dataclass
class LayerWeights:
    layer_idx: int
    is_sliding: bool
    is_boundary: bool
    is_loop: bool
    # AttnRes
    attn_res_q: Optional[torch.Tensor]  # [H] or [3, H] fp32
    mlp_res_q: torch.Tensor  # [H] fp32
    # MessageGates (loop only)
    q_mg_down: Optional[torch.Tensor]
    q_mg_fg: Optional[torch.Tensor]
    q_mg_mg: Optional[torch.Tensor]
    k_mg_down: Optional[torch.Tensor]
    k_mg_fg: Optional[torch.Tensor]
    k_mg_mg: Optional[torch.Tensor]
    v_mg_down: Optional[torch.Tensor]
    v_mg_fg: Optional[torch.Tensor]
    v_mg_mg: Optional[torch.Tensor]
    m_mg_down: Optional[torch.Tensor]
    m_mg_fg: Optional[torch.Tensor]
    m_mg_mg: Optional[torch.Tensor]
    # Input layernorms
    in_ln_single: Optional[torch.Tensor]  # sliding
    q_in_ln: Optional[torch.Tensor]  # full
    k_in_ln: Optional[torch.Tensor]
    v_in_ln: Optional[torch.Tensor]
    post_attn_ln: torch.Tensor
    # Attention projections
    q_w: torch.Tensor  # [3072, H] bf16
    q_norm_scale: torch.Tensor  # [24, 128] fp32
    k_w: torch.Tensor  # [1024, H] bf16
    v_w: torch.Tensor  # [1024, H] bf16
    o_w: torch.Tensor  # [H, 3072] bf16
    o_gate_w: torch.Tensor  # [3072, H] bf16
    sink_w: torch.Tensor  # [24, H] bf16
    rel_lin_w: torch.Tensor  # [384, H] bf16
    rel_norm_scale: torch.Tensor  # [24, 16] fp32
    rel_proj: torch.Tensor  # [16, 1024] bf16
    # K/V sconv (static on sliding, dynamic on full)
    k_conv_static: torch.Tensor  # [1024, 4] fp32 (static) or [4, 1024] fp32 (dynamic)
    k_conv_wp: Optional[torch.Tensor]  # [32, H] bf16
    v_conv_static: torch.Tensor
    v_conv_wp: Optional[torch.Tensor]
    # Post-attn & post-mlp sconv
    post_attn_conv_w: torch.Tensor  # [H, 4] fp32
    post_mlp_conv_w: torch.Tensor  # [H, 4] fp32
    # MoE
    router_w: torch.Tensor  # [128, H] fp32
    router_bias: torch.Tensor  # [128] fp32
    gate_up_w: torch.Tensor  # [128, 2304, 2304] bf16
    down_w: torch.Tensor  # [128, 2304, 1152] bf16


@dataclass
class Inkling2Weights:
    embed_w: torch.Tensor  # [201024, H] bf16 (embed_norm pre-folded!)
    lm_head_w: torch.Tensor  # [200058, H] bf16
    final_norm_w: torch.Tensor  # [H] bf16
    final_res_q: torch.Tensor  # [H] fp32
    msg_res_q: torch.Tensor  # [12, 4, H] fp32
    layers: List[LayerWeights]
    eos_token_id: int
    device: torch.device

    layout: Layout


def load_hf(path, R):
    """One CPU materialization. HF converts original mixed experts in bounded chunks."""
    from transformers.models.inkling2_loop import (
        Inkling2LoopForCausalLM,
        Inkling2LoopTextConfig,
    )

    layout = Layout.read(path, R)
    text = json.loads((Path(path) / "config.json").read_text())["text_config"]
    text["loop_config"]["num_passes"] = R
    cfg = Inkling2LoopTextConfig(**text)
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    hf, info = Inkling2LoopForCausalLM.from_pretrained(
        path,
        config=cfg,
        dtype=torch.bfloat16,
        device_map={"": "cpu"},
        use_kernels=False,
        local_files_only=True,
        output_loading_info=True,
    )
    unexpected = [k for k in info["unexpected_keys"] if "visual." not in k]
    assert not (
        unexpected
        or info["missing_keys"]
        or info["mismatched_keys"]
        or info["error_msgs"]
    ), info
    assert hf.config.loop_num_passes == R and hf.config.total_num_hidden_layers == len(
        layout.physical
    )
    assert all(p.device.type == "cpu" for p in hf.parameters())
    return hf.eval(), layout


@torch.no_grad()
def extract(hf, layout, device="cuda:0"):
    """Consume an already materialized model. All expert matrices are storage aliases."""
    dev = torch.device(device)
    hf.to(dev)
    tm = hf.model
    embed_w = torch.cat(
        [
            tm.embed_tokens.embed_norm(rows)
            for rows in tm.embed_tokens.weight.split(4096)
        ]
    )
    lm_head_w = (
        hf.lm_head.weight.detach().to(device=dev, dtype=torch.bfloat16).contiguous()
    )
    final_norm_w = (
        tm.norm.weight.detach().to(device=dev, dtype=torch.bfloat16).contiguous()
    )
    final_res_q = (
        tm.final_input.query.detach().to(device=dev, dtype=torch.float32).contiguous()
    )
    msg_res_q = (
        tm.message_input.query.detach().to(device=dev, dtype=torch.float32).contiguous()
    )

    layers: List[LayerWeights] = []
    for lidx in range(24):
        ly = tm.layers[lidx]
        is_sliding = lidx not in GLOBAL
        is_loop = 6 <= lidx < 18
        sa = ly.self_attn

        layers.append(
            LayerWeights(
                layer_idx=lidx,
                is_sliding=is_sliding,
                is_boundary=(lidx % 6 == 0),
                is_loop=is_loop,
                attn_res_q=(
                    ly.attention_input.query.detach().float().contiguous()
                    if ly.attention_input is not None
                    else None
                ),
                mlp_res_q=ly.mlp_input.query.detach().float().contiguous(),
                q_mg_down=(
                    ly.q_message_gate.down_proj.weight.detach()
                    .to(torch.bfloat16)
                    .contiguous()
                    if is_loop
                    else None
                ),
                q_mg_fg=(
                    ly.q_message_gate.forget_gate_proj.weight.detach()
                    .float()
                    .contiguous()
                    if is_loop
                    else None
                ),
                q_mg_mg=(
                    ly.q_message_gate.message_gate_proj.weight.detach()
                    .float()
                    .contiguous()
                    if is_loop
                    else None
                ),
                k_mg_down=(
                    ly.k_message_gate.down_proj.weight.detach()
                    .to(torch.bfloat16)
                    .contiguous()
                    if is_loop
                    else None
                ),
                k_mg_fg=(
                    ly.k_message_gate.forget_gate_proj.weight.detach()
                    .float()
                    .contiguous()
                    if is_loop
                    else None
                ),
                k_mg_mg=(
                    ly.k_message_gate.message_gate_proj.weight.detach()
                    .float()
                    .contiguous()
                    if is_loop
                    else None
                ),
                v_mg_down=(
                    ly.v_message_gate.down_proj.weight.detach()
                    .to(torch.bfloat16)
                    .contiguous()
                    if is_loop
                    else None
                ),
                v_mg_fg=(
                    ly.v_message_gate.forget_gate_proj.weight.detach()
                    .float()
                    .contiguous()
                    if is_loop
                    else None
                ),
                v_mg_mg=(
                    ly.v_message_gate.message_gate_proj.weight.detach()
                    .float()
                    .contiguous()
                    if is_loop
                    else None
                ),
                m_mg_down=(
                    ly.mlp_message_gate.down_proj.weight.detach()
                    .to(torch.bfloat16)
                    .contiguous()
                    if is_loop
                    else None
                ),
                m_mg_fg=(
                    ly.mlp_message_gate.forget_gate_proj.weight.detach()
                    .float()
                    .contiguous()
                    if is_loop
                    else None
                ),
                m_mg_mg=(
                    ly.mlp_message_gate.message_gate_proj.weight.detach()
                    .float()
                    .contiguous()
                    if is_loop
                    else None
                ),
                in_ln_single=(
                    ly.input_layernorm.weight.detach().to(torch.bfloat16).contiguous()
                    if is_sliding
                    else None
                ),
                q_in_ln=(
                    None
                    if is_sliding
                    else ly.q_input_layernorm.weight.detach()
                    .to(torch.bfloat16)
                    .contiguous()
                ),
                k_in_ln=(
                    None
                    if is_sliding
                    else ly.k_input_layernorm.weight.detach()
                    .to(torch.bfloat16)
                    .contiguous()
                ),
                v_in_ln=(
                    None
                    if is_sliding
                    else ly.v_input_layernorm.weight.detach()
                    .to(torch.bfloat16)
                    .contiguous()
                ),
                post_attn_ln=ly.post_attention_layernorm.weight.detach()
                .to(torch.bfloat16)
                .contiguous(),
                q_w=sa.q_proj.linear.weight.detach().to(torch.bfloat16).contiguous(),
                q_norm_scale=sa.q_proj.norm.scale.detach().float().contiguous(),
                k_w=sa.k_proj.linear.weight.detach().to(torch.bfloat16).contiguous(),
                v_w=sa.v_proj.linear.weight.detach().to(torch.bfloat16).contiguous(),
                o_w=sa.o_proj.linear.weight.detach().to(torch.bfloat16).contiguous(),
                o_gate_w=sa.o_proj.gate_proj.weight.detach()
                .to(torch.bfloat16)
                .contiguous(),
                sink_w=sa.sink_proj.weight.detach().to(torch.bfloat16).contiguous(),
                rel_lin_w=sa.relative_position_bias.linear.weight.detach()
                .to(torch.bfloat16)
                .contiguous(),
                rel_norm_scale=sa.relative_position_bias.norm.scale.detach()
                .float()
                .contiguous(),
                rel_proj=sa.relative_position_bias.proj.detach()
                .to(torch.bfloat16)
                .contiguous(),
                k_conv_static=(
                    sa.k_proj.sconv.conv1d.weight.detach()
                    .squeeze(1)
                    .float()
                    .contiguous()
                    if is_sliding
                    else sa.k_proj.sconv.static_weight.detach().float().contiguous()
                ),
                k_conv_wp=(
                    None
                    if is_sliding
                    else sa.k_proj.sconv.weight_proj.weight.detach()
                    .to(torch.bfloat16)
                    .contiguous()
                ),
                v_conv_static=(
                    sa.v_proj.sconv.conv1d.weight.detach()
                    .squeeze(1)
                    .float()
                    .contiguous()
                    if is_sliding
                    else sa.v_proj.sconv.static_weight.detach().float().contiguous()
                ),
                v_conv_wp=(
                    None
                    if is_sliding
                    else sa.v_proj.sconv.weight_proj.weight.detach()
                    .to(torch.bfloat16)
                    .contiguous()
                ),
                post_attn_conv_w=ly.post_attention_convolution.conv1d.weight.detach()
                .squeeze(1)
                .float()
                .contiguous(),
                post_mlp_conv_w=ly.post_mlp_convolution.conv1d.weight.detach()
                .squeeze(1)
                .float()
                .contiguous(),
                router_w=ly.mlp.gate.weight.detach().float().contiguous(),
                router_bias=ly.mlp.gate.e_score_correction_bias.detach()
                .float()
                .contiguous(),
                gate_up_w=ly.mlp.experts.gate_up_proj.detach().to(torch.bfloat16),
                down_w=ly.mlp.experts.down_proj.detach().to(torch.bfloat16),
            )
        )

        assert layers[-1].gate_up_w.data_ptr() == ly.mlp.experts.gate_up_proj.data_ptr()
        assert layers[-1].down_w.data_ptr() == ly.mlp.experts.down_proj.data_ptr()
    return Inkling2Weights(
        embed_w,
        lm_head_w,
        final_norm_w,
        final_res_q,
        msg_res_q,
        layers,
        200006,
        dev,
        layout,
    )


def audit(path, hf):
    """Re-read selected source rows, independently of HF's conversion ops."""
    from safetensors import safe_open

    rows = []
    mag = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    with safe_open(
        str(Path(path) / "model-00001-of-00001.safetensors"), framework="pt"
    ) as f:
        for j, layer in enumerate(hf.model.layers):
            prefix = f"model.llm.layers.{j}.mlp.experts."
            for name, mat in [
                ("w13", layer.mlp.experts.gate_up_proj),
                ("w2", layer.mlp.experts.down_proj),
            ]:
                key = prefix + name + "_weight"
                assert mat.dtype == torch.bfloat16 and mat.is_contiguous()
                for e, start in [(0, 0), (63, 1152), (127, 2296)]:
                    x = f.get_slice(key)[e, start : start + 8]
                    scales = f.get_slice(key + "_scale")[e, start : start + 8].float()
                    if j < 20:
                        raw = x.long()
                        codes = torch.stack([raw % 16, raw // 16], -1).flatten(1)
                        values = mag[codes % 8] * torch.where(codes >= 8, -1.0, 1.0)
                        scaled = values * scales.repeat_interleave(16, 1)
                        a = f.get_tensor(key + "_amax")[e]
                        d = f.get_tensor(key + "_outer_scale_denominator")[0]
                        # HF materializes the floating conversion inputs with
                        # the destination parameter dtype first.
                        y = scaled * (a.bfloat16().float() / d.bfloat16().float())
                        full = scaled * (a / d)
                    else:
                        y = full = x.float() * torch.exp2(
                            scales - 127
                        ).repeat_interleave(32, 1)
                    idx = torch.arange(start, start + 8)
                    if name == "w13":
                        idx = idx // 2 + 1152 * (idx % 2)
                    actual = mat[e].index_select(0, idx)
                    rows.append(
                        dict(
                            layer=j,
                            name=name,
                            expert=e,
                            n=actual.numel(),
                            bad=int((actual != y.bfloat16()).sum()),
                            raw_fp32_bad=int((actual != full.bfloat16()).sum()),
                        )
                    )
    return rows


def pack_experts(w):
    """In-place layout conversion, after legacy checks and releasing the HF wrapper."""
    # Every possible BF16 input has an exact FP32 activation lookup.
    x = (
        torch.arange(65536, device=w.device, dtype=torch.int32)
        .short()
        .view(torch.bfloat16)
        .float()
    )
    table = (torch.tanh(x / 4.0) * 4.0 * x.sigmoid(), torch.tanh(x / 25.0) * 25.0)
    for layer in w.layers:
        if getattr(layer, "packed", False):
            continue
        for key in ("gate_up_w", "down_w"):
            a = getattr(layer, key)
            e, n, k = a.shape
            packed = a.view(e, n // 64, 64, k // 16, 16).transpose(2, 3).contiguous()
            setattr(layer, key, packed.view_as(a))
            del a, packed
        layer.packed = True
        layer.table = table


def expert_matrix(layer, mat, i):
    a = mat[i]
    if not getattr(layer, "packed", False):
        return a
    n, k = a.shape
    return a.view(n // 64, k // 16, 64, 16).transpose(1, 2).reshape(n, k)
