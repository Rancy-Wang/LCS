"""Eight-slot transactional acceptance, independent of CUDA."""

import torch

from lcs.engines.inkling2_state import accept, recover, signals
from lcs.models.inkling2 import EOS, Layout


def test_tap_addresses_and_policy():
    order = Layout(False, 3).visits
    assert [order[i] for i in (5, 23, 41)] == [5, 29, 47]
    assert signals(3, "df") == (3,)
    assert signals(3, "late") == signals(3, "late_tail") == (2,)


def test_wide_recovery_and_stops():
    for width in range(3, 9):
        cols = torch.arange(width)
        tokens = cols + 100
        for accepted in range(1, width + 1):
            pred = tokens + 1
            pred[accepted - 1] = 99
            count, root, edge = accept(
                tokens, torch.tensor([width]), pred, cols, torch.tensor([width])
            )
            assert count == accepted and root == 99 and edge == accepted - 1
            archives = [
                (count, cols + 99, torch.tensor([2])),
                (count, cols + 300, torch.tensor([3])),
            ]
            new, size, owner = recover(tokens, count, root, archives, cols)
            assert owner == 0 and size == 2 and new[:2].tolist() == [99, 100]
            new, size, owner = recover(tokens, count, root, [], cols)
            assert owner == -1 and size == 1 and new[0] == 99
            pred[accepted - 1] = EOS
            count, root, _ = accept(
                tokens, torch.tensor([width]), pred, cols, torch.tensor([width])
            )
            assert count == accepted and root == EOS


def test_sibling_requires_correct_rejection_edge_and_anchor():
    cols = torch.arange(8)
    path = cols + 34
    for b in range(1, 8):
        for seed in (808, 809):
            for count in range(1, 9):
                branch = (torch.tensor([b]), cols + seed, torch.tensor([2]))
                out, width, who = recover(
                    path, torch.tensor([count]), torch.tensor([808]), [branch], cols
                )
                use = b == count and seed == 808
                assert (width.item(), who.item()) == ((2, 0) if use else (1, -1))
                assert out[0] == 808 and out[1] == (809 if use else 0)


def test_symmetric_totals_count_the_prefill_token_once():
    from benchmarks.summarize_inkling2_hybrid import compare

    rows = []
    for dec in [1.0, 3.0]:
        for s in "ALDH":
            turn = dict(
                emit=3,
                width=4,
                next_width=2,
                archive=False,
                head_offered=int(s == "H"),
                head_hits=int(s == "H"),
                tail_hits={"D": 2, "H": 1}.get(s, 0),
            )
            seconds = dec if s == "A" else dec / 2.0
            rows.append(
                dict(
                    n=4,
                    side=s,
                    decode=seconds,
                    prefill=0.5,
                    e2e=seconds + 0.5,
                    cycles=[] if s == "A" else [turn],
                )
            )
    v = compare(rows)
    assert v["A"]["decode_tps"] == 1.5 and v["A"]["e2e_tps"] == 1.6
    assert v["H"]["head_share"] == 0.5 and v["H"]["decode_vs_A"] == 2.0
    assert v["D"]["gamma"] == 3 and v["H"]["e2e_vs_D"] == 1.0
