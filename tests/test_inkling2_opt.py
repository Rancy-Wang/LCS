"""Geometry and ownership contracts for the optimized decode path."""

import torch

from lcs.engines.inkling2_state import accept, recover


def test_narrow_keeps_full_chain():
    for r in (3, 4, 5):
        cols = torch.arange(r)
        old = torch.zeros_like(cols)
        width = torch.tensor([1])
        root = torch.tensor([7])
        n, z, _ = accept(old, width, root.expand_as(cols), cols, torch.tensor([9]))
        chain = cols + 7
        new, w, owner = recover(old, n, z, [(n, chain, torch.tensor([r]))], cols)
        assert n == 1 and w == r and owner == 0 and torch.equal(new, chain)


def test_absolute_split_tiles():
    for n in [1, 23, 127, 1023, 1024, 1025, 2048, 4050]:
        for t in range(1, 6):
            for ns in (8, 16):
                for local in (False, True):
                    lo = max(n - 1023, 0) if local else 0
                    start = lo // (ns * 64) * (ns * 64)
                    tiles = [
                        i
                        for s in range(ns)
                        for a in range(start + s * 64, n + t, 64 * ns)
                        for i in range(a, min(n + t, a + 64))
                        if i >= lo
                    ]
                    for j in range(t):
                        keep = [
                            i
                            for i in tiles
                            if i <= n + j and (not local or n + j - i < 1024)
                        ]
                        assert sorted(keep) == list(
                            range(max(0, n + j - 1023) if local else 0, n + j + 1)
                        )
                        if local:
                            assert len(set(i % 1024 for i in keep)) == len(keep)
