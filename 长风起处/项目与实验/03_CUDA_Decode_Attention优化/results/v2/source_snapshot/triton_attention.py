"""Independent Triton cross-check and GQA Tensor Core implementation.

Design references: FlashInfer grouped-query reuse and FlashAttention split-KV.
No upstream implementation is copied; pinned references/licenses are retained.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _simt(Q,K,V,O,P,L, QB:tl.constexpr,QH:tl.constexpr,KB:tl.constexpr,KH:tl.constexpr,KT:tl.constexpr,
          VB:tl.constexpr,VH:tl.constexpr,VT:tl.constexpr,HQ:tl.constexpr,HK:tl.constexpr,
          T:tl.constexpr,D:tl.constexpr,S:tl.constexpr,N:tl.constexpr,SCALE:tl.constexpr,DYNAMIC:tl.constexpr):
    row=tl.program_id(0); split=tl.program_id(1)
    b=row//HQ; h=row%HQ; kv=h//(HQ//HK)
    d=tl.arange(0,D); t=split*N+tl.arange(0,N)
    limit=tl.load(L) if DYNAMIC else T
    q=tl.load(Q+b*QB+h*QH+d).to(tl.float32)
    k=tl.load(K+b*KB+kv*KH+t[:,None]*KT+d[None,:],t[:,None]<limit,0).to(tl.float32)
    score=tl.sum(k*q[None,:],axis=1)*SCALE*1.4426950408889634
    score=tl.where(t<limit,score,float('-inf'))
    m=tl.max(score,0); safe=tl.maximum(m,-1.e30); p=tl.exp2(score-safe); denom=tl.sum(p,0)
    v=tl.load(V+b*VB+kv*VH+t[:,None]*VT+d[None,:],t[:,None]<limit,0).to(tl.float32)
    acc=tl.sum(p[:,None]*v,axis=0)
    if S==1: tl.store(O+row*D+d,acc/denom)
    else:
        base=(row*S+split)*(D+2)
        tl.store(P+base+d,acc); tl.store(P+base+D,m); tl.store(P+base+D+1,denom)


@triton.jit
def _tensor(Q,K,V,O,P,L,QB:tl.constexpr,QH:tl.constexpr,KB:tl.constexpr,KH:tl.constexpr,KT:tl.constexpr,
            VB:tl.constexpr,VH:tl.constexpr,VT:tl.constexpr,HQ:tl.constexpr,HK:tl.constexpr,
            T:tl.constexpr,D:tl.constexpr,S:tl.constexpr,N:tl.constexpr,SCALE:tl.constexpr,DYNAMIC:tl.constexpr):
    group=tl.program_id(0); split=tl.program_id(1); head_tile=tl.program_id(2)
    b=group//HK; kv=group%HK
    g=head_tile*16+tl.arange(0,16); h=kv*(HQ//HK)+g
    d=tl.arange(0,D); t=split*N+tl.arange(0,N)
    limit=tl.load(L) if DYNAMIC else T
    q=tl.load(Q+b*QB+h[:,None]*QH+d[None,:],g[:,None]<(HQ//HK),0)
    k=tl.load(K+b*KB+kv*KH+d[:,None]+t[None,:]*KT,t[None,:]<limit,0)
    score=tl.dot(q,k)*SCALE*1.4426950408889634
    score=tl.where(t[None,:]<limit,score,float('-inf'))
    m=tl.max(score,1); safe=tl.maximum(m,-1.e30); p=tl.exp2(score-safe[:,None]); denom=tl.sum(p,1)
    v=tl.load(V+b*VB+kv*VH+t[:,None]*VT+d[None,:],t[:,None]<limit,0)
    acc=tl.dot(p.to(tl.float16),v)
    if S==1:
        tl.store(O+(b*HQ+h[:,None])*D+d[None,:],acc/denom[:,None],g[:,None]<(HQ//HK))
    else:
        base=((b*HQ+h)*S+split)*(D+2)
        tl.store(P+base[:,None]+d[None,:],acc,g[:,None]<(HQ//HK))
        tl.store(P+base+D,m,g<(HQ//HK)); tl.store(P+base+D+1,denom,g<(HQ//HK))


@triton.jit
def _merge(P,O,D:tl.constexpr,S:tl.constexpr,SP:tl.constexpr):
    row=tl.program_id(0); s=tl.arange(0,SP); d=tl.arange(0,D)
    base=(row*S+s)*(D+2)
    m=tl.load(P+base+D,s<S,float('-inf')); denom=tl.load(P+base+D+1,s<S,0)
    factor=tl.exp2(m-tl.max(m,0))
    denom=tl.sum(factor*denom,0)
    acc=tl.load(P+base[:,None]+d[None,:],s[:,None]<S,0)
    out=tl.sum(acc*factor[:,None],0)/denom
    tl.store(O+row*D+d,out)


def triton_decode(q,k,v,*,chunk=256,tensor_cores=False,scale=None,length=None):
    if (any(x.ndim!=4 or not x.is_cuda or x.requires_grad for x in [q,k,v])
            or q.device!=k.device or q.device!=v.device
            or not all(x.dtype==torch.float16 and x.stride(-1)==1 for x in [q,k,v])):
        raise ValueError('Triton variant requires inference CUDA FP16 Q/K/V with last stride 1')
    b,hq,qlen,d=q.shape; bk,hk,t,dk=k.shape
    if (not 1<=b<=16 or not 1<=hq<=128 or qlen!=1 or bk!=b or k.shape!=v.shape or dk!=d
            or hk<1 or hq%hk or d not in [64,128,256] or not 1<=t<=8192
            or chunk not in [128,256,512,1024]):
        raise ValueError('Unsupported Triton decode shape/chunk')
    splits=triton.cdiv(t,chunk)
    factor=d**-0.5 if scale is None else scale
    if not __import__('math').isfinite(factor) or factor<=0:
        raise ValueError('scale must be finite and positive')
    if length is not None and (length.device!=q.device or length.dtype!=torch.long or length.numel()!=1):
        raise ValueError('Graph-owned length must be one int64 on the input device')
    with torch.cuda.device(q.device):
        out=torch.empty(q.shape,device=q.device,dtype=q.dtype)
        partial=torch.empty((b*hq,splits,d+2),device=q.device,dtype=torch.float32) if splits>1 else out
        kwargs=dict(QB=q.stride(0),QH=q.stride(1),KB=k.stride(0),KH=k.stride(1),KT=k.stride(2),
                    VB=v.stride(0),VH=v.stride(1),VT=v.stride(2),HQ=hq,HK=hk,T=t,D=d,S=splits,N=chunk,SCALE=factor,DYNAMIC=length is not None)
        logical=q if length is None else length
        if tensor_cores:
            _tensor[(b*hk,splits,triton.cdiv(hq//hk,16))](q,k,v,out,partial,logical,**kwargs,num_warps=4,num_stages=2)
        else:
            _simt[(b*hq,splits)](q,k,v,out,partial,logical,**kwargs,num_warps=4)
        if splits>1:
            _merge[(b*hq,)](partial,out,D=d,S=splits,SP=triton.next_power_of_2(splits),num_warps=4)
    return out
