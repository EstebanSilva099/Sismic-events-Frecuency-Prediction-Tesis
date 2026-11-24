"""Prototipo compacto inspirado en SeisLM; no carga pesos del modelo original."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    channels: int = 3
    dim: int = 64
    heads: int = 4
    layers: int = 2
    feedforward: int = 128
    dropout: float = 0.1
    conv_kernels: tuple = (10, 5, 2)
    conv_strides: tuple = (10, 5, 2)
    position_kernel: int = 7
    codebook_groups: int = 2
    codebook_entries: int = 32
    gumbel_temperature: float = 1.0

    def __post_init__(self):
        if min(self.channels, self.dim, self.heads, self.layers, self.feedforward) < 1:
            raise ValueError("Dimensiones del modelo deben ser positivas")
        if self.dim < 2 or self.codebook_groups < 1:
            raise ValueError("dim debe ser >= 2 y codebook_groups positivo")
        if self.dim % self.heads or self.dim % self.codebook_groups:
            raise ValueError("dim debe ser divisible por heads y codebook_groups")
        if not self.conv_kernels or len(self.conv_kernels) != len(self.conv_strides):
            raise ValueError("Convoluciones incompatibles")
        if any(k < 1 or s < 1 for k, s in zip(self.conv_kernels, self.conv_strides)):
            raise ValueError("Kernels y strides deben ser positivos")
        if self.position_kernel < 1 or self.position_kernel % 2 == 0:
            raise ValueError("position_kernel debe ser impar positivo")
        if self.codebook_entries < 2 or self.gumbel_temperature <= 0 or not 0 <= self.dropout < 1:
            raise ValueError("Cuantizador o dropout inválidos")

    def to_dict(self):
        return asdict(self)


class GroupedQuantizer(nn.Module):
    """Codebooks aprendibles, selección Gumbel y regularización de diversidad."""

    def __init__(self, cfg):
        super().__init__()
        self.groups, self.entries = cfg.codebook_groups, cfg.codebook_entries
        self.temperature = cfg.gumbel_temperature
        self.assignment = nn.Linear(cfg.dim, self.groups * self.entries)
        nn.init.normal_(self.assignment.weight, std=0.01)
        nn.init.zeros_(self.assignment.bias)
        self.codebooks = nn.Parameter(torch.empty(self.groups, self.entries, cfg.dim // self.groups))
        nn.init.uniform_(self.codebooks, -0.1, 0.1)

    def forward(self, features):
        logits = self.assignment(features).reshape(*features.shape[:2], self.groups, self.entries)
        probabilities = logits.softmax(dim=-1)
        if self.training:
            choices = F.gumbel_softmax(logits, tau=self.temperature, hard=True, dim=-1)
        else:
            choices = F.one_hot(logits.argmax(-1), self.entries).to(features.dtype)
        quantized = torch.einsum("btgv,gvd->btgd", choices, self.codebooks).flatten(-2)
        average = probabilities.mean(dim=(0, 1))
        perplexity = torch.exp(-(average * average.clamp_min(1e-8).log()).sum(-1))
        diversity = (self.entries - perplexity).mean() / self.entries
        return quantized, choices.argmax(-1), diversity, perplexity.mean()


def span_mask(batch, length, probability, span, device):
    """Enmascara spans latentes; garantiza al menos uno por señal."""
    if length < 2 or not 0 < probability < 1 or span < 1:
        raise ValueError("Máscara necesita al menos dos tokens, probabilidad (0,1) y span positivo")
    width = min(span, length - 1)
    count = max(1, round(length * probability / width))
    starts = torch.stack([torch.randperm(length - width + 1, device=device)[:count]
                          for _ in range(batch)])
    positions = starts.unsqueeze(-1) + torch.arange(width, device=device)
    mask = torch.zeros(batch, length, dtype=torch.bool, device=device)
    mask.scatter_(1, positions.flatten(1), True)
    # Mantener contexto visible incluso para secuencias muy cortas.
    mask[:, -1] = False
    mask[:, 0] |= ~mask.any(dim=1)
    return mask


def negative_indices(batch, length, count, device):
    """Otros timesteps de la MISMA señal; nunca el positivo."""
    if length < 2 or count < 1:
        raise ValueError("Se requieren al menos dos tokens y un negativo")
    offsets = torch.randint(1, length, (batch, length, count), device=device)
    return (torch.arange(length, device=device)[None, :, None] + offsets) % length


class SeismicCountTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        conv = []
        channels = cfg.channels
        for kernel, stride in zip(cfg.conv_kernels, cfg.conv_strides):
            conv.extend([nn.Conv1d(channels, cfg.dim, kernel, stride=stride), nn.GELU()])
            channels = cfg.dim
        self.frontend = nn.Sequential(*conv)
        self.feature_norm = nn.LayerNorm(cfg.dim)
        self.mask_embedding = nn.Parameter(torch.empty(cfg.dim))
        nn.init.normal_(self.mask_embedding, std=0.02)
        self.position = nn.Conv1d(cfg.dim, cfg.dim, cfg.position_kernel,
                                  padding=cfg.position_kernel // 2, groups=cfg.heads)
        # Cada bloque se construye por separado: inicializaciones distintas.
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(cfg.dim, cfg.heads, cfg.feedforward, cfg.dropout,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(cfg.layers)
        ])
        self.output_norm = nn.LayerNorm(cfg.dim)
        self.quantizer = GroupedQuantizer(cfg)
        self.contrastive_projection = nn.Linear(cfg.dim, cfg.dim)
        self.count_head = nn.Sequential(nn.Linear(cfg.dim, cfg.dim // 2), nn.GELU(),
                                        nn.Linear(cfg.dim // 2, 1))

    def token_count(self, length):
        for kernel, stride in zip(self.cfg.conv_kernels, self.cfg.conv_strides):
            length = (length - kernel) // stride + 1
            if length < 1:
                raise ValueError("Ventana demasiado corta para las convoluciones")
        return length

    def features(self, x):
        if x.ndim != 3 or x.shape[1] != self.cfg.channels:
            raise ValueError("Entrada requerida: [lote, tres canales, muestras]")
        self.token_count(x.shape[-1])
        return self.feature_norm(self.frontend(x).transpose(1, 2))

    def contextualize(self, features, mask=None):
        if mask is not None:
            features = torch.where(mask.unsqueeze(-1), self.mask_embedding, features)
        x = features + F.gelu(self.position(features.transpose(1, 2)).transpose(1, 2))
        # Atención bidireccional dentro de la ventana ya observada; sin ventanas futuras.
        for block in self.blocks:
            x = block(x)
        return self.output_norm(x)

    def forward(self, x):
        context = self.contextualize(self.features(x))
        return F.softplus(self.count_head(context.mean(1))).squeeze(-1) + 1e-8

    def ssl_loss(self, x, mask_probability=0.5, mask_span=3, negatives=20,
                 temperature=0.1, diversity_weight=0.1):
        if temperature <= 0 or diversity_weight < 0:
            raise ValueError("Temperatura y peso de diversidad inválidos")
        features = self.features(x)
        batch, length, _ = features.shape
        mask = span_mask(batch, length, mask_probability, mask_span, x.device)
        targets, codes, diversity, perplexity = self.quantizer(features)
        prediction = self.contrastive_projection(self.contextualize(features, mask))
        indices = negative_indices(batch, length, negatives, x.device)
        batch_ids = torch.arange(batch, device=x.device)[:, None, None]
        negative = targets[batch_ids, indices]
        same_code = (codes[batch_ids, indices] == codes[:, :, None, :]).all(-1)
        positive_logits = F.cosine_similarity(prediction, targets, dim=-1).unsqueeze(-1)
        negative_logits = F.cosine_similarity(prediction.unsqueeze(2), negative, dim=-1)
        # Códigos idénticos al positivo no constituyen ejemplos negativos.
        negative_logits = negative_logits.masked_fill(same_code, -torch.inf)
        logits = torch.cat([positive_logits, negative_logits], dim=-1)[mask] / temperature
        contrastive = F.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long, device=x.device))
        loss = contrastive + diversity_weight * diversity
        return loss, {"contrastive_loss": float(contrastive.detach()),
                      "diversity_loss": float(diversity.detach()),
                      "codebook_perplexity": float(perplexity.detach()),
                      "masked_fraction": float(mask.float().mean()),
                      "valid_negative_fraction": float((~same_code[mask]).float().mean())}
