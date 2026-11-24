"""Correccion acotada de incrementos; el pronostico base permanece congelado."""
import math
import torch
from torch import nn

class ResidualCountModel(nn.Module):
    def __init__(self, kind, hidden=32, dropout=.2):
        super().__init__()
        if kind not in ['residual_catalog','residual_amplitude','residual_random','residual_ssl']:
            raise ValueError('Control residual desconocido')
        self.kind = kind
        self.network = nn.Sequential(nn.Linear(3+24*7+64,hidden),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden,3))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)
        self.gate = nn.Parameter(torch.full((3,),-1.))

    def forward(self, context, embedding, base):
        amplitude = context[...,1:].flatten(1)
        if self.kind=='residual_catalog': amplitude = torch.zeros_like(amplitude)
        if self.kind in ['residual_catalog','residual_amplitude']: embedding = torch.zeros_like(embedding)
        x = torch.cat([torch.log1p(base),amplitude,embedding],dim=-1).clamp(-5,5)
        delta = math.log(2)*self.gate.sigmoid()*self.network(x).tanh()
        increments = torch.diff(base,dim=-1,prepend=base.new_zeros((len(base),1)))
        return torch.cumsum(increments*delta.exp(),dim=-1),delta
