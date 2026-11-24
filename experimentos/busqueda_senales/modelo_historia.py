"""Transformer de historia multivariante con SSL temporal opcional."""
import torch
from torch import nn

class WaveHistoryModel(nn.Module):
    def __init__(self,cfg,means,architecture='transformer'):
        super().__init__()
        self.architecture,self.cfg = architecture,cfg
        d=cfg['dim']
        self.projection=nn.Linear(136,d)
        self.position=nn.Parameter(torch.randn(1,cfg['hours'],d)*.02)
        self.mask_embedding=nn.Parameter(torch.randn(d)*.02)
        self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(d,cfg['heads'],cfg['feedforward'],
            cfg['dropout'],activation='gelu',batch_first=True,norm_first=True) for _ in range(cfg['layers'])]) if architecture=='transformer' else nn.ModuleList()
        self.norm=nn.LayerNorm(d)
        self.head=nn.Sequential(nn.Linear(2*d+64,32),nn.GELU(),nn.Dropout(cfg['dropout']),nn.Linear(32,3))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
        self.reconstruction=nn.Linear(d,134)
        means=torch.as_tensor(means,dtype=torch.float32)
        if len(means)!=3 or means[0]<=0 or not (means.diff()>=0).all():
            raise ValueError('Medias de entrenamiento invalidas')
        self.register_buffer('prior',torch.diff(means,prepend=means.new_zeros(1)).clamp_min(1e-5))

    def context(self,x,mask=None):
        z=self.projection(x)
        if mask is not None: z=torch.where(mask[...,None],self.mask_embedding,z)
        z=z+self.position
        for layer in self.blocks: z=layer(z)
        return self.norm(z)

    def forward(self,x,current,return_delta=False):
        z=self.context(x)
        raw=self.head(torch.cat([z.mean(1),z[:,-1],current],dim=-1))
        delta=2*torch.tanh(raw/2)
        prediction=(self.prior*delta.exp()).cumsum(-1)
        return (prediction,delta) if return_delta else prediction

    def ssl_loss(self,x,probability=.3,span=2):
        b,t,_=x.shape
        visible=(x[...,134]>0)|(x[...,135]>0)
        mask=torch.zeros((b,t),dtype=torch.bool,device=x.device)
        count=max(1,round(t*probability/max(1,span)))
        width=min(span,t-1)
        starts=torch.rand(b,t-width+1,device=x.device).argsort(1)[:,:count]
        positions=starts[...,None]+torch.arange(width,device=x.device)
        mask.scatter_(1,positions.flatten(1),True)
        mask &= visible
        last=torch.where(visible,torch.arange(t,device=x.device)[None],-1).max(1).values.clamp_min(0)
        mask.scatter_(1,last[:,None],False)
        first=visible.to(torch.int64).argmax(1)
        fallback=(visible.sum(1)>=2)&(~mask.any(1))
        mask.scatter_(1,first[:,None],mask.gather(1,first[:,None])|fallback[:,None])
        mask &= (visible.sum(1)>=2)[:,None]
        if not mask.any(): raise ValueError('SSL necesita al menos dos tokens observados')
        restored=self.reconstruction(self.context(x,mask))
        loss=(restored[mask]-x[mask][...,:134]).square().mean()
        return loss,float(mask.float().mean().detach())

def estimate_dispersion(y):
    mean=y.mean(0).clamp_min(.1)
    return ((y.var(0,unbiased=False)-mean)/mean.square()).clamp(.01,10.)

def count_loss(mu,y,means,kind='poisson',alpha=None):
    mu=mu.clamp_min(1e-8)
    if kind=='poisson': loss=mu-y*mu.log()
    elif kind=='negative_binomial':
        r=alpha.reciprocal()
        loss=(torch.lgamma(r)+torch.lgamma(y+1)-torch.lgamma(y+r)
            +r*torch.log1p(mu/r)+y*(torch.log(r+mu)-mu.log()))
    else: raise ValueError('Perdida desconocida')
    return (loss/means.clamp_min(.1)).mean()
