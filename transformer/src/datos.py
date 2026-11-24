"""Transformaciones locales a cada ventana, sin ajustar estadísticas en test."""
from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly


def prepare_waveforms(samples, source_rate_hz, target_rate_hz=100):
    x = np.array(samples, dtype=np.float64, copy=True)
    if x.ndim != 3 or x.shape[1] != 3 or x.shape[-1] < 2:
        raise ValueError("Se espera [N, 3, L] con L >= 2")
    if not np.isfinite(x).all() or min(source_rate_hz, target_rate_hz) <= 0:
        raise ValueError("Muestras o frecuencias inválidas")
    ratio = Fraction(str(target_rate_hz)) / Fraction(str(source_rate_hz))
    if ratio != 1:
        # Se procesa exclusivamente esta ventana; el exterior se extiende con ceros.
        # El FIR puede usar ambos lados de un punto dentro de la ventana observada.
        x = resample_poly(x, ratio.numerator, ratio.denominator, axis=-1,
                          window=("kaiser", 5.0), padtype="constant", cval=0)
    x -= x.mean(axis=-1, keepdims=True)
    scale = x.std(axis=-1, keepdims=True)
    x /= np.maximum(scale, 1e-8)
    if not np.isfinite(x).all():
        raise ValueError("Transformación produjo valores no finitos")
    return np.asarray(x, dtype=np.float32)


def validate_indices(train, validation, total):
    groups = [np.asarray(ids, dtype=np.int64) for ids in [train, validation]]
    for ids in groups:
        if ids.ndim != 1 or len(ids) < 1 or np.any(ids < 0) or np.any(ids >= total):
            raise ValueError("Partición vacía o índice fuera de rango")
        if np.any(np.diff(ids) <= 0):
            raise ValueError("Los índices deben ser únicos y cronológicos")
    if groups[0][-1] >= groups[1][0]:
        raise ValueError("Entrenamiento debe preceder a validación sin solaparse")
    return groups
