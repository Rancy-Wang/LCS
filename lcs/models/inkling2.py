"""Text-only Inkling 2 physical weights and logical cache layout."""

import json
from dataclasses import dataclass
from pathlib import Path

GLOBAL = (5, 11, 17, 23)
EOS = 200006
PAD = 199999
VOCAB = 200058


@dataclass(frozen=True)
class Layout:
    varloop: bool
    passes: int

    def __post_init__(self):
        if self.passes not in ((3, 4, 5) if self.varloop else (3,)):
            raise ValueError(
                f"unsupported depth {self.passes} for varloop={self.varloop}"
            )

    @property
    def physical(self):
        return tuple(range(24)) + tuple(range(6, 18)) * (self.passes - 1)

    def core(self, depth):
        if not 1 <= depth <= self.passes:
            raise IndexError(depth)
        return 6 if depth == 1 else 24 + 12 * (depth - 2)

    @property
    def visits(self):
        return (
            list(range(18)) + list(range(24, len(self.physical))) + list(range(18, 24))
        )

    @classmethod
    def read(cls, path, passes):
        root = json.loads((Path(path) / "config.json").read_text())
        text = root["text_config"]
        loop = text["loop_config"]
        expected = dict(
            hidden_size=2304,
            intermediate_size=1152,
            num_hidden_layers=24,
            num_attention_heads=24,
            num_key_value_heads=8,
            head_dim=128,
            n_routed_experts=128,
            num_experts_per_tok=8,
            route_scale=8.0,
            d_rel=16,
            rel_extent=1024,
            sconv_kernel_size=4,
            sliding_window_size=1024,
            use_gate_bias=True,
            mlp_gate_softcap=4.0,
            mlp_up_softcap=25.0,
            n_layers_per_attn_res_block=6,
            unpadded_vocab_size=VOCAB,
            final_logit_softcapping=30.0,
            local_layer_ids=[i for i in range(24) if i not in GLOBAL],
        )
        for k, v in expected.items():
            if text.get(k) != v:
                raise ValueError((k, v, text.get(k)))
        if (
            loop["core_start"],
            loop["core_end"],
            loop["gate_rank"],
            loop["num_passes"],
            root["eos_token_id"],
        ) != (6, 18, 64, 3, EOS):
            raise ValueError(loop)
        return cls(loop["is_varloop"], passes)
