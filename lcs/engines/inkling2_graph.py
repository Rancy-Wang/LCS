"""Layer graphs separated by true-length target attention.

The only CPU state is the committed length already returned at the preceding
delivery boundary. No device reads or synchronizations occur between segments.
"""

import torch


def target_attention(length, q, rel, sink, cache, ver, local):
    rows = []
    for i in range(len(q)):
        end = length + i + 1
        first = max(0, end - 1024) if local else 0
        start = first % 1024 if local else first
        n = length - first
        prior = [cache[:, start : start + n]]
        if start + n > cache.size(1):
            prior.append(cache[:, : start + n - cache.size(1)])
        kv = torch.cat([*prior, ver[:, : i + 1]], dim=1)
        k, v = kv.transpose(1, 2).repeat_interleave(3, dim=1).unbind(0)
        scores = (q[i, :, None] @ k.transpose(1, 2)) * (128**-0.5)
        bias = rel[i, :, : min(1024, end)].flip(-1)
        scores[:, :, -bias.shape[-1] :] += bias[:, None]
        scores = torch.cat((scores, sink[i, :, None, None]), dim=-1)
        prob = scores.float().softmax(-1)[..., :-1].bfloat16()
        rows.append((prob @ v).reshape(1, 3072))
    return rows[0] if len(rows) == 1 else torch.cat(rows)


class Segments:
    def __init__(self, attention=target_attention):
        self.attention = attention
        self.pool = torch.cuda.graph_pool_handle()
        self.parts = []

    def begin(self):
        self.g = torch.cuda.CUDAGraph()
        self.g.capture_begin(pool=self.pool)

    def before_attention(self, *args):
        # Pin both input and output addresses across the graph boundary.
        out = args[0].new_empty((len(args[0]), 3072))
        self.g.capture_end()
        self.parts.append((self.g, args, out))
        self.begin()
        return out

    def end(self):
        self.g.capture_end()

    def replay(self, length):
        for graph, args, out in self.parts:
            graph.replay()
            out.copy_(self.attention(length, *args))
        self.g.replay()
