import torch

from lcs.engines.inkling2_graph import target_attention
from lcs.engines.inkling2_native import verifier_conv
from lcs.engines.inkling2_state import accept
from lcs.models.inkling2 import EOS, PAD


def test_causal_ring():
    torch.manual_seed(820)
    kw = dict(dtype=torch.bfloat16)
    bank = torch.randn(2, 1024, 8, 128, **kw)
    tail = torch.randn(2, 5, 8, 128, **kw)
    x = torch.randn(5, 24, 128, **kw)
    rel = torch.randn(5, 24, 1024, **kw)
    sink = torch.randn(5, 24, **kw)
    verify = target_attention(1022, x, rel, sink, bank, tail, True)
    for j in range(5):
        y = target_attention(
            1022 + j,
            x[j : j + 1],
            rel[j : j + 1],
            sink[j : j + 1],
            bank,
            tail[:, j : j + 1],
            True,
        )
        assert torch.equal(y[0], verify[j])
        bank[:, (1022 + j) % 1024] = tail[:, j]


def test_sconv_isolation():
    torch.manual_seed(23)
    hist = torch.randn(3, 6656).bfloat16()
    raw = torch.zeros(5, 6656, dtype=hist.dtype)
    d = torch.randn_like(hist)
    before = d.clone()
    for off, c in [(0, 1024), (1024, 1024), (2048, 2304), (4352, 2304)]:
        x = torch.randn(6, c).bfloat16()
        w = torch.randn(c, 4)
        out = verifier_conv(x, w, off, 5, hist, raw, d)
        assert torch.equal(raw[:, off : off + c], x[:5])
        isolated = verifier_conv(
            x[-1:], w, off, 0, hist * float("nan"), raw, before.clone()
        )
        assert torch.equal(out[-1:], isolated)
        assert torch.equal(d[2, off : off + c], x[-1])


def test_stop_clips_published_count():
    for v in [EOS, PAD]:
        x = torch.tensor([1, 2, v, 4, 5])
        p = torch.tensor([2, v, 4, 5, 6])
        for budget in (1, 4, 5):
            n, root, _ = accept(
                x, torch.tensor([5]), p, torch.arange(5), torch.tensor([budget])
            )
            assert int(n) == min(2, budget)
            assert int(root) == p[int(n) - 1]


def test_prepack():
    from types import SimpleNamespace

    from lcs.models.inkling2_weights import expert_matrix, pack_experts

    torch.manual_seed(5)
    a, b = [torch.randn((3, 128, k)).bfloat16() for k in (128, 64)]
    layer = SimpleNamespace(gate_up_w=a, down_w=b)
    w = SimpleNamespace(device=a.device, layers=[layer])
    pack_experts(w)
    pack_experts(w)
    for original, packed in [(a, layer.gate_up_w), (b, layer.down_w)]:
        assert all(
            torch.equal(original[j], expert_matrix(layer, packed, j)) for j in range(3)
        )
        assert torch.equal(
            original[1, 69, 23], packed[1].view(2, -1, 64, 16)[1, 1, 5, 7]
        )
