"""One causal tracker. Dense image-to-box cross-attention and a latent motion distribution.
All proposal coordinates are represented in native RGB, including the thermal-only condition.
"""
import torch
from torch import nn
import torch.nn.functional as F

def overlap(p,g):
 a,b=p[...,:2],g[...,:2];w,h=p[...,2:],g[...,2:]
 inter=(torch.minimum(a+w/2,b+h/2)-torch.maximum(a-w/2,b-h/2)).clamp_min(0).prod(-1)
 return inter/(w.prod(-1)+h.prod(-1)-inter).clamp_min(1e-8)
def signed(x):return torch.asinh(x)
def mlp(a,b,c):
 return nn.Sequential(nn.Linear(a,b),nn.SiLU(),nn.Linear(b,b),nn.SiLU(),nn.Linear(b,c))

def bounds(p,shape):
    lo=torch.minimum((p[:,:2]-.5*p[:,2:]).clamp_min(0),shape-1)
    hi=torch.minimum((p[:,:2]+.5*p[:,2:]).clamp_min(1),shape)
    wh=(hi-lo).clamp_min(1)
    return torch.cat([lo+.5*wh,wh],1)

class MeasurementTracker(nn.Module):
 """Simultaneous visual and displacement attention. Position competes over seven scene states
 and the entire local field, while extent can preserve prior scale independently."""
 def __init__(self,motion=True):
    super().__init__()
    self.motion=motion
    y,x=torch.meshgrid(torch.arange(14),torch.arange(14),indexing='ij')
    self.register_buffer('grid',torch.stack((x,y),-1).float().view(1,-1,2))
    self.register_buffer('types',torch.eye(7).float()[None])
    self.proposals=mlp(7+3+2+2,32,16)
    self.vote=mlp(16+16,24,1)
    self.appearance=mlp(3+4+4+4+2,48,32)
    self.local=mlp(32+4,48,2)
    self.reserve=mlp(32+4+2+2+2+2,48,2)
    self.sharp=nn.Parameter(torch.ones(2))
 def forward(self,maps,state,win,init,scene,shape,mode):
    n=len(win);wh=state[:,2:].clamp_min(1);xy=state[:,:2]
    side=(4*win[:,2:].prod(1,keepdim=True).sqrt()).ceil()
    tokens=maps.flatten(2).transpose(1,2);conf=tokens[:,:,:1].clamp(.0001,.9999)
    centres=win[:,None,:2]+((self.grid+tokens[:,:,1:3])/14-.5)*side[:,None]
    sizes=(tokens[:,:,3:5]*side[:,None]).clamp_min(1)
    logsize=(sizes/wh[:,None]).log()
    unavailable=scene.abs().sum((-1,-2))==0
    if not self.motion: scene=torch.zeros_like(scene)
    raw=torch.cat([scene.view(n,6,5),scene.new_zeros(n,1,5)],1)
    delta=raw[:,:,:2];d=delta/wh[:,None]
    code=self.types.expand(n,-1,-1)
    miss=F.pad(unavailable.repeat_interleave(3,dim=1),(0,1))
    v=self.proposals(torch.cat((code,raw[:,:,2:],signed(d),signed(d.abs())),-1))
    context=v.masked_fill(miss[:,:,None],-torch.inf).amax(1,keepdim=True)
    logits=self.vote(torch.cat((v,context.expand_as(v)),-1)).squeeze(-1).masked_fill(miss,-torch.inf)
    prob=logits.softmax(1)
    slide=(prob[:,:,None]*delta).sum(1)
    moved=xy+slide
    rel=(centres-xy[:,None])/wh[:,None]
    r=(centres-moved[:,None])/wh[:,None]
    f=self.appearance(torch.cat((conf,conf.log(),torch.log1p(-conf),signed(rel),signed(rel.abs()),signed(r),signed(r.abs()),logsize,logsize.abs(),(sizes/init[:,None]).log().abs()),-1))
    # No camera or sensor identity in the appearance competition, only box geometry and motion.
    ctx=torch.cat([(wh/init).log(),signed((slide/wh).abs())],1)
    loc=self.local(torch.cat((f,ctx[:,None].expand(-1,196,-1)),2))+self.sharp.exp()*conf.log()
    # Gauge evidence near the actual visual modes rather than pooling extreme background tokens.
    heat=loc.softmax(1)
    focus=(heat[:,:,:1]*f).sum(1)
    pos=(centres*heat[:,:,:1]).sum(1)
    ext=(logsize*heat[:,:,1:]).sum(1)
    entropy=-(loc.log_softmax(1)*heat).sum(1)
    mass=(conf*heat).sum(1)
    metrics=torch.cat([focus,ctx,entropy,mass,signed((pos-moved)/wh),ext],1)
    logit=self.reserve(metrics)
    keep=logit.sigmoid()
    pxy=torch.lerp(pos,moved,keep[:,:1])
    pwh=wh*torch.exp((1-keep[:,1:])*ext)
    probs=torch.cat((prob[:,:3].sum(1,keepdim=True),prob[:,3:6].sum(1,keepdim=True),prob[:,6:]),1)
    return torch.cat([pxy,pwh],1),moved,keep,probs

def fft_input(x):
    # N x 5 x H x W uint8, downsampled native scene projected onto RGB
    x=x.float()/255
    a=x[:,:3].mean(1);m=x[:,4];b=x[:,3]*m
    a=a-a.mean((1,2),keepdim=True);b=b-m*(b.sum((1,2),keepdim=True)/m.sum((1,2),keepdim=True).clamp_min(1))
    return torch.stack((a,b),1)

def spectra(prev,now):
 n,m,h,w=prev.shape
 weight=(torch.hann_window(h,device=prev.device,periodic=False)[:,None]*torch.hann_window(w,device=prev.device,periodic=False)[None]).sqrt()
 a=torch.fft.rfft2(prev*weight);b=torch.fft.rfft2(now*weight)
 cs=b*a.conj(); power=cs.abs().clamp_min(torch.finfo(prev.dtype).eps)
 # Generalized phase correlation between whitening and energy weighting
 out=[]
 for p in (1.,.5,0.):
    v=cs/power.pow(p)
    # Response peak in units of average spectral amplitude.
    v=v/v.abs().mean((-2,-1),keepdim=True).clamp_min(1e-8)
    corr=torch.fft.irfft2(v,s=(h,w))
    flat=corr.flatten(2);mag,pos=flat.max(2)
    ref=torch.stack([pos%w,pos//w],-1)
    iy,ix=torch.meshgrid(torch.arange(-2,3,device=a.device),torch.arange(-2,3,device=a.device),indexing='ij')
    offsets=torch.stack((ix.flatten(),iy.flatten()),1)
    uv=ref[:,:,None,:]+offsets
    kernel=flat.gather(2,(uv[...,1]%h)*w+(uv[...,0]%w))
    # A sign-safe local centroid, bounded by its 5x5 support.
    positive=kernel.relu()
    loc=ref+(positive[...,None]*offsets).sum(2)/positive.sum(-1,keepdim=True).clamp_min(1e-7)
    shape=loc.new_tensor([w,h]);loc=(loc+shape/2)%shape-shape/2
    # peak sharpness vs the immediate lobe and the full response
    rms=flat.square().mean(-1).sqrt()
    stats=torch.stack((mag,positive.mean(-1),torch.log1p(mag/(rms+1e-8))),dim=-1)
    out.append(torch.cat((loc,stats),-1))
 return torch.stack(out,2)
