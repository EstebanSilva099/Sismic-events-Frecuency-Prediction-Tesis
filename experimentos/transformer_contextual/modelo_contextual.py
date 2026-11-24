"""Adaptacion experimental con contexto horario; no es SeisLM oficial ni TFT."""
from __future__ import annotations
import torch
from torch import nn

class ContextCountModel(nn.Module):
    def __init__(self, config, kind, training_means):
        super().__init__()
        self.kind = kind
        self.use_waveform = kind in ['waveform_ssl', 'fusion_random', 'fusion_ssl']
        self.use_catalog = kind != 'waveform_ssl'
        if kind not in ['catalog_mlp','catalog_transformer','waveform_ssl','fusion_random','fusion_ssl']:
            raise ValueError('Variante desconocida')
        d = config['dim']
        channels = (7 if self.use_waveform else 0) + int(self.use_catalog)
        if kind == 'catalog_mlp':
            self.temporal = nn.Sequential(nn.Flatten(1), nn.Linear(config['history_hours'], d*2),
                                          nn.GELU(), nn.Dropout(config['dropout']), nn.Linear(d*2, d))
        else:
            self.projection = nn.Linear(channels, d)
            self.position = nn.Parameter(torch.empty(1, config['history_hours'], d))
            nn.init.normal_(self.position, std=.02)
            self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(d, config['heads'],
                config['feedforward'], config['dropout'], activation='gelu', batch_first=True,
                norm_first=True) for _ in range(config['layers'])])
            self.norm = nn.LayerNorm(d)
        input_dim = d + (d if kind != 'catalog_mlp' else 0) + (64 if self.use_waveform else 0)
        self.head = nn.Sequential(nn.Linear(input_dim, 64), nn.GELU(), nn.Dropout(config['dropout']),
                                  nn.Linear(64, 3))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        means = torch.as_tensor(training_means, dtype=torch.float32)
        if len(means) != 3 or not torch.all(means[1:] >= means[:-1]) or means[0] <= 0:
            raise ValueError('Medias de entrenamiento incompatibles con horizontes anidados')
        self.register_buffer('prior_increments', torch.diff(means, prepend=means.new_zeros(1)).clamp_min(1e-5))

    def forward(self, context, embedding):
        if self.use_waveform and self.use_catalog:
            x = context
        elif self.use_waveform:
            x = context[..., 1:]
        else:
            x = context[..., :1]
        if self.kind == 'catalog_mlp':
            parts = [self.temporal(x)]
        else:
            z = self.projection(x) + self.position
            for block in self.blocks:
                z = block(z)
            z = self.norm(z)
            parts = [z.mean(1), z[:, -1]]
        if self.use_waveform:
            parts.append(embedding)
        log_correction = self.head(torch.cat(parts, dim=-1)).clamp(-5, 5)
        increments = self.prior_increments * torch.exp(log_correction)
        return torch.cumsum(increments, dim=-1)

def balanced_poisson(prediction, targets, training_means):
    """Misma perdida Poisson, equilibrada por escalas estimadas solo en train."""
    per_horizon = prediction-targets*prediction.clamp_min(1e-8).log()
    return (per_horizon / training_means.clamp_min(.1)).mean()
