"""Private-tail LCS MQ attention, derived from Floodgates split/cache attention.

Apache-2.0; source MisakiTaro0414/floodgates@351b77a. New code keeps verification
and speculative tails separate from committed KV. One traversal per source;
the shallow speculative lane reads a distinct KV0 source inside that traversal.
Absolute position tiling preserves the DET=1 verifier's arithmetic.
"""
import math
import torch
import triton
import triton.language as tl
from lcs.engines.decode_attn import _combine_kernel
from lcs.engines.decode_attn_batch import _cfg, CFGN


@triton.jit
def _split(Q, KC, VC, K0, V0, VK, VV, VK0, VV0, SK, SV, LENS, WIDTH, BASE, START,
           OP, MP, LP, B: tl.constexpr, H: tl.constexpr, D: tl.constexpr, TMAX: tl.constexpr,
           W: tl.constexpr, R: tl.constexpr, UT: tl.constexpr, SHALLOW: tl.constexpr,
           CH: tl.constexpr, BT: tl.constexpr, NS: tl.constexpr, SCALE: tl.constexpr):
    h, s, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    L = tl.load(LENS + b).to(tl.int32)
    width = tl.load(WIDTH + b).to(tl.int32)
    base = tl.load(BASE + b).to(tl.int32)
    start_slot = tl.load(START + b).to(tl.int32)
    rq, rd = tl.arange(0, 16), tl.arange(0, D)
    q = tl.load(Q + ((b * R + rq[:, None]) * H + h) * D + rd[None, :], rq[:, None] < R, 0)
    m = tl.full((16,), float('-inf'), tl.float32)
    den = tl.zeros((16,), tl.float32)
    acc = tl.zeros((16, D), tl.float32)
    co = (b * H + h) * TMAX * D
    vo = (b * H + h) * W * D
    # Exactly the DET cache attention absolute tiling for verification queries.
    end = tl.minimum((s + 1) * CH, L + width)
    for n0 in range(s * CH, end, BT):
        rn = n0 + tl.arange(0, BT)
        cm = (rn < L) & (rn < end)
        tm = (rn >= L) & (rn < end)
        k = tl.load(KC + co + rn[:, None] * D + rd[None, :], cm[:, None], 0)
        v = tl.load(VC + co + rn[:, None] * D + rd[None, :], cm[:, None], 0)
        kt = tl.load(VK + vo + (rn - L)[:, None] * D + rd[None, :], tm[:, None], 0)
        vt = tl.load(VV + vo + (rn - L)[:, None] * D + rd[None, :], tm[:, None], 0)
        k = tl.where(tm[:, None], kt, k)
        v = tl.where(tm[:, None], vt, v)
        scores = tl.dot(q, tl.trans(k)) * SCALE
        if SHALLOW:
            k0 = tl.load(K0 + co + rn[:, None] * D + rd[None, :], cm[:, None], 0)
            v0 = tl.load(V0 + co + rn[:, None] * D + rd[None, :], cm[:, None], 0)
            kt0 = tl.load(VK0 + vo + (rn - L)[:, None] * D + rd[None, :], tm[:, None], 0)
            vt0 = tl.load(VV0 + vo + (rn - L)[:, None] * D + rd[None, :], tm[:, None], 0)
            k0 = tl.where(tm[:, None], kt0, k0)
            v0 = tl.where(tm[:, None], vt0, v0)
            q0 = tl.where(rq[:, None] == W, q, 0)
            scores0 = tl.dot(q0, tl.trans(k0)) * SCALE
            scores = tl.where(rq[:, None] == W, scores0, scores)
        allowed = (rn[None, :] < end) & (rn[None, :] <= L + rq[:, None])
        if UT > 0:
            allowed = tl.where(rq[:, None] == W, (rn[None, :] < end) & (rn[None, :] < L + base), allowed)
        scores = tl.where(allowed, scores, float('-inf'))
        nm = tl.maximum(m, tl.max(scores, 1))
        safe = tl.where(nm == float('-inf'), 0., nm)
        alpha = tl.exp(m - safe)
        p = tl.exp(scores - safe[:, None])
        den = den * alpha + tl.sum(p, 1)
        if SHALLOW:
            av = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            av0 = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v0)
            acc = tl.where(rq[:, None] == W, av0, av)
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m = nm
    # Only the speculative query reads its private branch tail. Verification
    # queries retain their partials exactly (including no extra FP arithmetic).
    if UT > 0:
        if s == 0:
            rs = tl.arange(0, 16)
            valid = (rs >= start_slot) & (rs < UT)
            so = (b * H + h) * 4 * D
            sk = tl.load(SK + so + rs[:, None] * D + rd[None, :], valid[:, None], 0)
            sv = tl.load(SV + so + rs[:, None] * D + rd[None, :], valid[:, None], 0)
            scores = tl.dot(q, tl.trans(sk)) * SCALE
            scores = tl.where(valid[None, :], scores, float('-inf'))
            nm = tl.maximum(m, tl.max(scores, 1))
            safe = tl.where(nm == float('-inf'), 0., nm)
            alpha = tl.exp(m - safe)
            p = tl.exp(scores - safe[:, None])
            new_acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), sv)
            new_den = den * alpha + tl.sum(p, 1)
            m = tl.where(rq == W, nm, m)
            den = tl.where(rq == W, new_den, den)
            acc = tl.where(rq[:, None] == W, new_acc, acc)
    N: tl.constexpr = B * R
    off = (h * NS + s) * N + b * R + rq
    tl.store(OP + off[:, None] * D + rd[None, :], acc, rq[:, None] < R)
    tl.store(MP + off, m, rq < R)
    tl.store(LP + off, den, rq < R)


@triton.jit
def _split_fast(Q, KC, VC, K0, V0, VK, VV, VK0, VV0, SK, SV, LENS, WIDTH, BASE, START,
                OP, MP, LP, B: tl.constexpr, H: tl.constexpr, D: tl.constexpr, TMAX: tl.constexpr,
                W: tl.constexpr, R: tl.constexpr, UT: tl.constexpr, SHALLOW: tl.constexpr,
                CH: tl.constexpr, BT: tl.constexpr, NS: tl.constexpr, SCALE: tl.constexpr):
    h, s, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    L = tl.load(LENS + b).to(tl.int32)
    width = tl.load(WIDTH + b).to(tl.int32)
    base = tl.load(BASE + b).to(tl.int32)
    start = tl.load(START + b).to(tl.int32)
    rq, rd = tl.arange(0, 16), tl.arange(0, D)
    q = tl.load(Q + ((b * R + rq[:, None]) * H + h) * D + rd[None, :], rq[:, None] < R, 0)
    m = tl.full((16,), float('-inf'), tl.float32)
    den = tl.zeros((16,), tl.float32)
    acc = tl.zeros((16, D), tl.float32)
    co = (b * H + h) * TMAX * D
    vo = (b * H + h) * W * D
    end = tl.minimum((s + 1) * CH, L)
    for n0 in range(s * CH, end, BT):
        rn = n0 + tl.arange(0, BT)
        mask = rn < end
        k = tl.load(KC + co + rn[:, None] * D + rd[None, :], mask[:, None], 0)
        v = tl.load(VC + co + rn[:, None] * D + rd[None, :], mask[:, None], 0)
        scores = tl.dot(q, tl.trans(k)) * SCALE
        if SHALLOW:
            k0 = tl.load(K0 + co + rn[:, None] * D + rd[None, :], mask[:, None], 0)
            v0 = tl.load(V0 + co + rn[:, None] * D + rd[None, :], mask[:, None], 0)
            scores0 = tl.dot(q, tl.trans(k0)) * SCALE
            scores = tl.where(rq[:, None] == W, scores0, scores)
        scores = tl.where(mask[None, :], scores, float('-inf'))
        nm = tl.maximum(m, tl.max(scores, 1))
        safe = tl.where(nm == float('-inf'), 0., nm)
        alpha = tl.exp(m - safe)
        p = tl.exp(scores - safe[:, None])
        den = den * alpha + tl.sum(p, 1)
        if SHALLOW:
            av = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            av0 = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v0)
            acc = tl.where(rq[:, None] == W, av0, av)
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m = nm
    if s == 0:
        rn = tl.arange(0, 16)
        tail = rn < width
        branch = (rn >= W + start) & (rn < W + UT)
        k = tl.load(VK + vo + rn[:, None] * D + rd[None, :], tail[:, None], 0)
        v = tl.load(VV + vo + rn[:, None] * D + rd[None, :], tail[:, None], 0)
        so = (b * H + h) * 4 * D
        sk = tl.load(SK + so + (rn - W)[:, None] * D + rd[None, :], branch[:, None], 0)
        sv = tl.load(SV + so + (rn - W)[:, None] * D + rd[None, :], branch[:, None], 0)
        k = tl.where(branch[:, None], sk, k)
        v = tl.where(branch[:, None], sv, v)
        scores = tl.dot(q, tl.trans(k)) * SCALE
        if SHALLOW:
            k0 = tl.load(VK0 + vo + rn[:, None] * D + rd[None, :], tail[:, None], 0)
            v0 = tl.load(VV0 + vo + rn[:, None] * D + rd[None, :], tail[:, None], 0)
            k0 = tl.where(branch[:, None], sk, k0)
            v0 = tl.where(branch[:, None], sv, v0)
            scores0 = tl.dot(q, tl.trans(k0)) * SCALE
            scores = tl.where(rq[:, None] == W, scores0, scores)
        allowed = tail[None, :] & (rn[None, :] <= rq[:, None])
        if UT > 0:
            allowed = tl.where(rq[:, None] == W,
                               (tail[None, :] & (rn[None, :] < base)) | branch[None, :], allowed)
        scores = tl.where(allowed, scores, float('-inf'))
        nm = tl.maximum(m, tl.max(scores, 1))
        safe = tl.where(nm == float('-inf'), 0., nm)
        alpha = tl.exp(m - safe)
        p = tl.exp(scores - safe[:, None])
        den = den * alpha + tl.sum(p, 1)
        if SHALLOW:
            av = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            av0 = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v0)
            acc = tl.where(rq[:, None] == W, av0, av)
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m = nm
    N: tl.constexpr = B * R
    off = (h * NS + s) * N + b * R + rq
    tl.store(OP + off[:, None] * D + rd[None, :], acc, rq[:, None] < R)
    tl.store(MP + off, m, rq < R)
    tl.store(LP + off, den, rq < R)


@triton.jit
def _store_tail(K, V, VK, VV, SK, SV, B: tl.constexpr, H: tl.constexpr,
                D: tl.constexpr, W: tl.constexpr, R: tl.constexpr, UT: tl.constexpr,
                VS: tl.constexpr):
    t, h = tl.program_id(0), tl.program_id(1)
    b, r = t // R, t % R
    d = tl.arange(0, D)
    k = tl.load(K + (t * H + h) * D + d)
    v = tl.load(V + t * VS + h * D + d)
    if r < W:
        off = ((b * H + h) * W + r) * D + d
        tl.store(VK + off, k); tl.store(VV + off, v)
    else:
        off = ((b * H + h) * 4 + UT - 1) * D + d
        tl.store(SK + off, k); tl.store(SV + off, v)


@triton.jit
def _commit(VK, VV, KC, VC, LENS, COUNT, B: tl.constexpr, H: tl.constexpr,
            D: tl.constexpr, W: tl.constexpr, TMAX: tl.constexpr):
    layer, b, h = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    r, d = tl.arange(0, 16), tl.arange(0, D)
    count, L = tl.load(COUNT + b), tl.load(LENS + b)
    src = (((layer * B + b) * H + h) * W + r[:, None]) * D + d[None, :]
    dst = (((layer * B + b) * H + h) * TMAX + L + r[:, None]) * D + d[None, :]
    mask = (r[:, None] < count) & (r[:, None] < W)
    k = tl.load(VK + src, mask, 0); v = tl.load(VV + src, mask, 0)
    tl.store(KC + dst, k, mask); tl.store(VC + dst, v, mask)


class LCSAttention:
    def __init__(self, B, H, D, tmax, width, device, det=False):
        self.B, self.H, self.D, self.tmax, self.W = B, H, D, tmax, width
        self.det = det
        self.ch, self.bt, self.nw, self.ns = (256, 64, 4, 2) if det else _cfg(CFGN, B)
        self.splits = math.ceil(tmax / self.ch)
        self.workspaces = {}
        for R in (width, width + 1):
            N = B * R
            self.workspaces[R] = (torch.empty(H, self.splits, N, D, device=device, dtype=torch.float32),
                                  torch.empty(H, self.splits, N, device=device),
                                  torch.empty(H, self.splits, N, device=device))

    def store(self, k, v, vk, vv, sk, sv, ut):
        R = self.W + (ut > 0)
        _store_tail[(self.B * R, self.H)](k, v, vk, vv, sk, sv, self.B, self.H,
                                        self.D, self.W, R, ut, v.stride(0), num_warps=4)

    def __call__(self, q, kc, vc, k0, v0, vk, vv, vk0, vv0, sk, sv,
                 lens, width, base, start, ut, shallow):
        B,H,D,W = self.B,self.H,self.D,self.W
        R=W+(ut>0); N=B*R
        op,mp,lp=self.workspaces[R]
        out=torch.empty(N,H,D,device=q.device,dtype=q.dtype)
        kernel = _split if self.det else _split_fast
        kernel[(H,self.splits,B)](q,kc,vc,k0,v0,vk,vv,vk0,vv0,sk,sv,lens,width,base,start,
            op,mp,lp,B,H,D,self.tmax,W,R,ut,shallow,self.ch,self.bt,self.splits,D**-.5,
            num_warps=self.nw,num_stages=1 if shallow else self.ns)
        _combine_kernel[(H,N)](op,mp,lp,out,op.stride(0),op.stride(1),op.stride(2),mp.stride(0),mp.stride(1),
            out.stride(1),out.stride(0),NS=self.splits,NSP=triton.next_power_of_2(self.splits),D=D,num_warps=4)
        return out.reshape(N,H*D)

    def commit(self,vk,vv,kc,vc,lens,count):
        _commit[(vk.shape[0]*vk.shape[1],self.B,self.H)](vk,vv,kc,vc,lens,count,
            self.B,self.H,self.D,self.W,self.tmax,num_warps=4)
