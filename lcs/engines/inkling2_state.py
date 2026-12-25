"""Proposal ownership and acceptance, shared between CPU and captured GPU code."""

import torch

from lcs.models.inkling2 import EOS, PAD


def signals(r, policy):
    if r == 3 and policy in ("late", "late_tail"):
        return (2,)
    if policy in ("df", "sibling", "frontier"):
        return (r,)
    if policy == "dense":
        return tuple(range(1, r))
    if policy == "sparse":
        return (1, r - 1)
    if policy == "single" or policy == "tail":
        return (1,)
    if r > 3 and policy == "pivot2":
        return (1, 2, r - 1)
    if r > 3 and policy == "start2":
        return (2, r - 1)
    raise ValueError((r, policy))


def first_bad(tokens, width, pred, cols):
    bad = (tokens[1:] != pred[:-1]) & (cols[:-1] + 1 < width)
    return torch.where(bad, cols[:-1], width - 1).amin().reshape(1)


def accept(tokens, width, pred, cols, remaining):
    edge = first_bad(tokens, width, pred, cols)
    ends = (pred == EOS) | (pred == PAD)
    first_stop = torch.where(ends, cols + 1, width).amin().reshape(1)
    n = torch.minimum(torch.minimum(edge + 1, first_stop), remaining)
    return n, pred.gather(0, (n - 1).clamp_min(0)), edge


def recover(tokens, count, root, archives, cols):
    """Select a single legal path. Source offsets are relative to the old prefix."""
    result = root.expand_as(tokens)
    size = torch.ones_like(count)
    owner = torch.full_like(count, -1)
    for i, (base, chain, length) in enumerate(archives):
        absolute = base + cols
        known = tokens.gather(0, absolute.clamp_max(len(tokens) - 1))
        ancestry = ((cols >= length) | (absolute >= count) | (known == chain)).all()
        j = count - base
        idx = (j + cols).clamp(0, len(tokens) - 1)
        proposed = chain.gather(0, idx)
        keep = ancestry & (j >= 0) & (length - j >= size) & (proposed[:1] == root)
        size = torch.where(keep, length - j, size)
        result = torch.where(keep, proposed, result)
        owner = torch.where(keep, i, owner)
    return torch.where(cols < size, result, 0), size, owner


def advance(history, raw, count):
    """Raw inputs are [..., T, channels], history is [..., channels, 3]."""
    seq = torch.cat((history, raw.transpose(-2, -1)), dim=-1)
    return seq.index_select(-1, torch.arange(3, device=raw.device) + count)
