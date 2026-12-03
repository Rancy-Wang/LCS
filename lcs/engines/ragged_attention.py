"""Packed ragged form of the validated LCS private-tail attention kernels.

Derived from lcs_attention / Floodgates Apache-2.0 kernels. Only query/output
addresses differ: verifier rows are packed at QS, piggyback rows at NVER+b.
Fixed private KV ownership and DET absolute-position arithmetic are preserved.
"""
import math
import torch
import triton
import triton.language as tl
from lcs.engines.decode_attn import _combine_kernel
from lcs.engines.decode_attn_batch import _cfg, CFGN
from lcs.engines.lcs_attention import _commit

@triton.jit
def _rag_split(Q, KC, VC, K0, V0, VK, VV, VK0, VV0, SK, SV, LENS, WIDTH, BASE, START, QS,
           OP, MP, LP, NVER: tl.constexpr, B: tl.constexpr, H: tl.constexpr, D: tl.constexpr, TMAX: tl.constexpr,
           W: tl.constexpr, R: tl.constexpr, UT: tl.constexpr, SHALLOW: tl.constexpr,
           CH: tl.constexpr, BT: tl.constexpr, NS: tl.constexpr, SCALE: tl.constexpr, SKIP_IDLE: tl.constexpr):
    h, s, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    L = tl.load(LENS + b).to(tl.int32)
    width = tl.load(WIDTH + b).to(tl.int32)
    base = tl.load(BASE + b).to(tl.int32)
    start_slot = tl.load(START + b).to(tl.int32)
    rq, rd = tl.arange(0, 16), tl.arange(0, D)
    qi = tl.where(rq < W, tl.load(QS + b).to(tl.int32) + rq, NVER + b)
    qm = (rq < width) | ((rq == W) & (UT > 0))
    q = tl.load(Q + (qi[:, None] * H + h) * D + rd[None, :], qm[:, None], 0)
    m = tl.full((16,), float('-inf'), tl.float32)
    den = tl.zeros((16,), tl.float32)
    acc = tl.zeros((16, D), tl.float32)
    co = (b * H + h) * TMAX * D
    vo = (b * H + h) * W * D
    active = (width > 0) if SKIP_IDLE else True
    if active:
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
    else:
        # A zero partial with finite normalizers gives zero after combine.
        # No committed or private KV is read for a finished row.
        m = tl.zeros((16,), tl.float32)
        den = tl.full((16,), 1., tl.float32)
    N: tl.constexpr = NVER + B * (UT > 0)
    off = (h * NS + s) * N + qi
    tl.store(OP + off[:, None] * D + rd[None, :], acc, qm[:, None])
    tl.store(MP + off, m, qm)
    tl.store(LP + off, den, qm)


@triton.jit
def _rag_split_fast(Q, KC, VC, K0, V0, VK, VV, VK0, VV0, SK, SV, LENS, WIDTH, BASE, START, QS,
                OP, MP, LP, NVER: tl.constexpr, B: tl.constexpr, H: tl.constexpr, D: tl.constexpr, TMAX: tl.constexpr,
                W: tl.constexpr, R: tl.constexpr, UT: tl.constexpr, SHALLOW: tl.constexpr,
                CH: tl.constexpr, BT: tl.constexpr, NS: tl.constexpr, SCALE: tl.constexpr, SKIP_IDLE: tl.constexpr):
    h, s, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    L = tl.load(LENS + b).to(tl.int32)
    width = tl.load(WIDTH + b).to(tl.int32)
    base = tl.load(BASE + b).to(tl.int32)
    start = tl.load(START + b).to(tl.int32)
    rq, rd = tl.arange(0, 16), tl.arange(0, D)
    qi = tl.where(rq < W, tl.load(QS + b).to(tl.int32) + rq, NVER + b)
    qm = (rq < width) | ((rq == W) & (UT > 0))
    q = tl.load(Q + (qi[:, None] * H + h) * D + rd[None, :], qm[:, None], 0)
    m = tl.full((16,), float('-inf'), tl.float32)
    den = tl.zeros((16,), tl.float32)
    acc = tl.zeros((16, D), tl.float32)
    co = (b * H + h) * TMAX * D
    vo = (b * H + h) * W * D
    active = (width > 0) if SKIP_IDLE else True
    if active:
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
    else:
        # A zero partial with finite normalizers gives zero after combine.
        # No committed or private KV is read for a finished row.
        m = tl.zeros((16,), tl.float32)
        den = tl.full((16,), 1., tl.float32)
    N: tl.constexpr = NVER + B * (UT > 0)
    off = (h * NS + s) * N + qi
    tl.store(OP + off[:, None] * D + rd[None, :], acc, qm[:, None])
    tl.store(MP + off, m, qm)
    tl.store(LP + off, den, qm)



@triton.jit
def _store_packed(K,V,VK,VV,SK,SV,QS,WIDTH,NVER:tl.constexpr,B:tl.constexpr,
                  H:tl.constexpr,D:tl.constexpr,W:tl.constexpr,UT:tl.constexpr,VS:tl.constexpr):
    b,h=tl.program_id(0),tl.program_id(1)
    r,d=tl.arange(0,16),tl.arange(0,D)
    width=tl.load(WIDTH+b)
    qi=tl.where(r<W,tl.load(QS+b)+r,NVER+b)
    valid=(r<width)|((r==W)&(UT>0))
    k=tl.load(K+(qi[:,None]*H+h)*D+d[None,:],valid[:,None],0)
    v=tl.load(V+qi[:,None]*VS+h*D+d[None,:],valid[:,None],0)
    off=((b*H+h)*W+r[:,None])*D+d[None,:]
    tl.store(VK+off,k,(r<W)[:,None]);tl.store(VV+off,v,(r<W)[:,None])
    if UT>0:
        so=((b*H+h)*4+UT-1)*D+d
        sk=tl.sum(tl.where((r==W)[:,None],k,0),0)
        sv=tl.sum(tl.where((r==W)[:,None],v,0),0)
        tl.store(SK+so,sk);tl.store(SV+so,sv)


@triton.jit
def _rope_store_packed(Y,COS,SIN,Q,VK,VV,SK,SV,QS,WIDTH,
                       NVER:tl.constexpr,H:tl.constexpr,D:tl.constexpr,
                       W:tl.constexpr,UT:tl.constexpr,SY:tl.constexpr):
    """Original rope_qk arithmetic, with K/V written directly to private banks."""
    b,h,r=tl.program_id(0),tl.program_id(1),tl.program_id(2)
    width=tl.load(WIDTH+b)
    t=tl.where(r<W,tl.load(QS+b)+r,NVER+b)
    valid=(r<width)|((r==W)&(UT>0))
    d=tl.arange(0,D)
    rr=(d+D//2)%D
    sign=tl.where(d<D//2,-1.0,1.0)
    c=tl.load(COS+t*D+d,valid,0).to(tl.float32)
    s=tl.load(SIN+t*D+d,valid,0).to(tl.float32)
    base=Y+t*SY+h*D
    q=tl.load(base+d,valid,0).to(tl.float32)
    qr=tl.load(base+rr,valid,0).to(tl.float32)
    qo=(q*c+sign*qr*s).to(tl.bfloat16)
    tl.store(Q+(t*H+h)*D+d,qo,valid)
    k=tl.load(base+H*D+d,valid,0).to(tl.float32)
    kr=tl.load(base+H*D+rr,valid,0).to(tl.float32)
    ko=(k*c+sign*kr*s).to(tl.bfloat16)
    v=tl.load(base+2*H*D+d,valid,0)
    off=((b*H+h)*W+r)*D+d
    tl.store(VK+off,ko,r<W)
    tl.store(VV+off,v,r<W)
    if UT>0:
        if r==W:
            off=((b*H+h)*4+UT-1)*D+d
            # The old store reduces one spec lane plus zeros. Preserve its
            # positive-zero result as well as every nonzero BF16 value.
            tl.store(SK+off,tl.where(ko==0,0.,ko))
            tl.store(SV+off,tl.where(v==0,0.,v))


class RaggedLCSAttention:
    def __init__(self,B,H,D,tmax,width,device,det,skip_idle=True):
        self.B,self.H,self.D,self.tmax,self.W=B,H,D,tmax,width
        self.device,self.det=device,det
        self.skip_idle=skip_idle  # False is the paired numerical/performance control.
        self.ch,self.bt,self.nw,self.ns=(256,64,4,2) if det else _cfg(CFGN,B)
        self.splits=math.ceil(tmax/self.ch)
        self.ws={}

    def workspace(self,N):
        if N not in self.ws:
            self.ws[N]=(torch.zeros(self.H,self.splits,N,self.D,device=self.device,dtype=torch.float32),
                        torch.full((self.H,self.splits,N),float('-inf'),device=self.device),
                        torch.zeros(self.H,self.splits,N,device=self.device))
        return self.ws[N]

    def store(self,k,v,vk,vv,sk,sv,qs,width,N,ut):
        _store_packed[(self.B,self.H)](k,v,vk,vv,sk,sv,qs,width,N,self.B,self.H,self.D,self.W,ut,v.stride(0),num_warps=4)

    def rope_store(self,y,cos,sin,vk,vv,sk,sv,qs,width,N,ut):
        q=torch.empty(N+self.B*(ut>0),self.H,self.D,device=y.device,dtype=y.dtype)
        _rope_store_packed[(self.B,self.H,self.W+(ut>0))](
            y,cos,sin,q,vk,vv,sk,sv,qs,width,N,self.H,self.D,self.W,ut,y.stride(0),num_warps=1)
        return q

    def __call__(self,q,kc,vc,k0,v0,vk,vv,vk0,vv0,sk,sv,lens,width,base,start,qs,N,ut,shallow):
        total=N+self.B*(ut>0);op,mp,lp=self.workspace(total)
        out=torch.empty(total,self.H,self.D,device=self.device,dtype=q.dtype)
        kernel=_rag_split if self.det else _rag_split_fast
        kernel[(self.H,self.splits,self.B)](q,kc,vc,k0,v0,vk,vv,vk0,vv0,sk,sv,lens,width,base,start,qs,
            op,mp,lp,N,self.B,self.H,self.D,self.tmax,self.W,self.W+(ut>0),ut,shallow,
            self.ch,self.bt,self.splits,self.D**-.5,self.skip_idle,num_warps=self.nw,num_stages=1 if shallow else self.ns)
        _combine_kernel[(self.H,total)](op,mp,lp,out,op.stride(0),op.stride(1),op.stride(2),mp.stride(0),mp.stride(1),
            out.stride(1),out.stride(0),NS=self.splits,NSP=triton.next_power_of_2(self.splits),D=self.D,num_warps=4)
        return out.reshape(total,self.H*self.D)

    def commit(self,vk,vv,kc,vc,lens,count):
        _commit[(vk.shape[0]*vk.shape[1],self.B,self.H)](vk,vv,kc,vc,lens,count,
            self.B,self.H,self.D,self.W,self.tmax,num_warps=4)
