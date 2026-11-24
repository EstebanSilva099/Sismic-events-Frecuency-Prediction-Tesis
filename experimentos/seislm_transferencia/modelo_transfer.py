"""Adaptador temporal supervisado de representaciones congeladas de SeisLM."""
import torch
from torch import nn


class TransferCountModel(nn.Module):
    def __init__(self,cfg,means):
        super().__init__()
        d=cfg['dim'];length=max(1,cfg['history_minutes']//5)
        self.projection=nn.Linear(481,d)
        self.position=nn.Parameter(torch.randn(1,length,d)*.02)
        self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(d,cfg['heads'],cfg['feedforward'],cfg['dropout'],
            activation='gelu',batch_first=True,norm_first=True) for _ in range(cfg['layers'])])
        self.norm=nn.LayerNorm(d)
        self.head=nn.Sequential(nn.Linear(2*d+480,32),nn.GELU(),nn.Dropout(cfg['dropout']),nn.Linear(32,3))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
        means=torch.as_tensor(means,dtype=torch.float32)
        if len(means)!=3 or means[0]<=0 or not (means.diff()>=0).all(): raise ValueError('Medias invalidas')
        self.register_buffer('prior',torch.diff(means,prepend=means.new_zeros(1)).clamp_min(1e-5))

    def forward(self,x,return_delta=False):
        visible=x[...,480]>0
        z=self.projection(x)+self.position
        for layer in self.blocks:
            z=layer(z,src_key_padding_mask=~visible)
        z=self.norm(z)
        pooled=(z*visible[...,None]).sum(1)/visible.sum(1).clamp_min(1)[:,None]
        delta=.5*torch.tanh(self.head(torch.cat([pooled,z[:,-1],x[:,-1,:480]],dim=-1)))
        mu=(self.prior*delta.exp()).cumsum(-1)
        return (mu,delta) if return_delta else mu


def poisson_loss(mu,y,means):
    return ((mu-y*mu.clamp_min(1e-8).log())/means.clamp_min(.1)).mean()
