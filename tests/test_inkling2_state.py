import random

import pytest
import torch

from lcs.engines.inkling2_state import accept, advance, recover, signals
from lcs.models.inkling2 import EOS, GLOBAL, PAD, Layout


def test_mapping():
    for r in (3, 4, 5):
        l = Layout(True, r)
        assert len(l.physical) == 12 * (r + 1)
        assert sorted(l.visits) == list(range(len(l.physical)))
        assert sum(i in GLOBAL for i in l.physical) == 2 * (r + 1)
        for d in range(1, r + 1):
            base = l.core(d)
            assert l.physical[base : base + 12] == tuple(range(6, 18))
        assert signals(r, "sparse") == (1, r - 1)
        assert signals(r, "tail") == (1,)
        if r >= 4:
            assert signals(r, "start2")[0] == 2
    for v, r in ((False, 4), (False, 5), (True, 2), (True, 6)):
        with pytest.raises(ValueError):
            Layout(v, r)


def test_ownership():
    g = random.Random(123)
    for _ in range(1200):
        r = g.choice([3, 4, 5])
        w = g.randint(1, r)
        rem = g.randint(1, r)
        x = [g.randrange(1, 13) for _ in range(r)]
        pred = x[1:] + [13]
        pred[g.randrange(r)] = g.choice([EOS, PAD, 71])
        m = 0
        for i in range(min(w, rem)):
            m += 1
            if pred[i] in (EOS, PAD) or i + 1 == w or pred[i] != x[i + 1]:
                break
        cols = torch.arange(r)
        n, root, _ = accept(
            torch.tensor(x),
            torch.tensor([w]),
            torch.tensor(pred),
            cols,
            torch.tensor([rem]),
        )
        assert n.item() == m and root.item() == pred[m - 1]
        older = [root.item(), 52, 54] + [0] * (r - 3)
        sources = [
            (n, torch.tensor(older), torch.tensor([3])),
            (n, torch.full((r,), -1), torch.tensor([r])),
        ]
        y, size, owner = recover(torch.tensor(x), n, root, sources, cols)
        assert y.tolist() == older and size.item() == 3 and owner.item() == 0
        history = torch.arange(3 * 13).view(13, 3)
        raw = 100 + torch.arange(r * 13).view(r, 13)
        assert torch.equal(
            advance(history, raw, n), torch.cat((history, raw[:m].T), 1)[:, -3:]
        )


def test_archive_requires_all_ancestors():
    cols = torch.arange(5)
    x = torch.tensor([1, 2, 3, 4, 5])
    n = torch.tensor([3])
    c = torch.tensor([7])
    for t, size in [([2, 8, 7, 6, 1], 1), ([2, 3, 7, 6, 1], 3)]:
        y, w, _ = recover(
            x, n, c, [(torch.tensor([1]), torch.tensor(t), torch.tensor([5]))], cols
        )
        assert w.item() == size and y[0] == 7


def test_ring_and_raw_rollback():
    for R in (3, 4, 5):
        for length in (1023, 1024, 1025, 2049):
            ring = torch.arange(1024)
            for m in range(1, R + 1):
                private = torch.arange(length, length + R)
                expected = ring.clone()
                private[m:] = -999
                actual = ring.clone()
                actual[private[:m] % 1024] = private[:m]
                for p in range(length, length + m):
                    expected[p % 1024] = p
                assert torch.equal(actual, expected)
