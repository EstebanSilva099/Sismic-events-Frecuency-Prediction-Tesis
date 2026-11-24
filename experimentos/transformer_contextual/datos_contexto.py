"""Contexto observado: nunca usa etiquetas futuras para construir predictores."""
from __future__ import annotations
import numpy as np
import pandas as pd

HOUR = 3600 * 10**9

def ns(values):
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True)).as_unit('ns').asi8

def causal_context(windows, events, origins, hours=24):
    """24 tokens horarios, del mas antiguo al reciente.

    Catalogo: origenes en [t-k h,t-(k-1)h), sin incluir t.
    Senales: ventanas cuyo fin nominal pertenece a (a,b], incluyendo la
    ventana que acaba de observarse en t. Los huecos se indican con cobertura.
    Devuelve [log1p(count), medias log1p(std/peak) x6, fraccion cubierta].
    No consulta ni recibe columnas n_1h/n_6h/n_24h.
    """
    origins = np.asarray(origins, dtype=np.int64)
    ends = ns(windows.end_exclusive_utc)
    order = np.argsort(ends)
    ends = ends[order]
    columns = [f'{metric}_{channel}' for metric in ['std', 'peak_abs']
               for channel in ['BHE', 'BHN', 'BHZ']]
    values = np.log1p(windows[columns].to_numpy(dtype=np.float64)[order])
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Resumenes de amplitud invalidos')
    prefix = np.vstack([np.zeros((1, 6)), np.cumsum(values, axis=0)])
    ev = np.sort(ns(events.origin_utc))
    result = np.empty((len(origins), hours, 8), dtype=np.float32)
    for j in range(hours):
        a = origins - (hours-j) * HOUR
        b = a + HOUR
        lo, hi = np.searchsorted(ends, a, side='right'), np.searchsorted(ends, b, side='right')
        n = hi-lo
        result[:, j, 0] = np.log1p(np.searchsorted(ev, b, side='left') - np.searchsorted(ev, a, side='left'))
        result[:, j, 1:7] = (prefix[hi]-prefix[lo]) / np.maximum(n, 1)[:, None]
        result[:, j, 7] = n/60.0
    if (result[..., 7] > 1.00001).any():
        raise ValueError('Ventanas duplicadas o cadencia incompatible')
    return result

class TrainScaler:
    """Ajusta exclusivamente train; conserva explicita la cobertura."""
    def fit(self, context, embeddings):
        self.mean = context.mean(axis=(0, 1))
        self.scale = np.maximum(context.std(axis=(0, 1)), 1e-4)
        # Estadisticas de amplitud: solo tokens con al menos una ventana real.
        visible = context[..., 7] > 0
        if visible.any():
            self.mean[1:7] = context[..., 1:7][visible].mean(axis=0)
            self.scale[1:7] = np.maximum(context[..., 1:7][visible].std(axis=0), 1e-4)
        self.mean[7], self.scale[7] = 0., 1.
        self.embedding_mean = embeddings.mean(axis=0)
        self.embedding_scale = np.maximum(embeddings.std(axis=0), 1e-3)
        return self

    def transform(self, context, embeddings):
        x = (context-self.mean)/self.scale
        x[..., 1:7] = np.where((context[..., 7] > 0)[..., None], x[..., 1:7], 0.)
        e = (embeddings-self.embedding_mean)/self.embedding_scale
        return x.astype(np.float32), e.astype(np.float32)

    def to_dict(self):
        return {k: v.tolist() for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, values):
        instance = cls()
        instance.__dict__.update({k: np.asarray(v, dtype=np.float32) for k, v in values.items()})
        return instance
