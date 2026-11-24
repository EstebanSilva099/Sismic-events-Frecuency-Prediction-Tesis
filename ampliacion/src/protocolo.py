"""Particiones cronologicas fijadas; purga comun y muestreo sin usar etiquetas."""
from __future__ import annotations
import numpy as np
import pandas as pd
from comun import require

SECOND = 1_000_000_000

def time_ns(values):
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True)).as_unit('ns').asi8

def boundary(value):
    return int(pd.Timestamp(value).as_unit('ns').value)

def validate_protocol(cfg):
    a, b = boundary(cfg['signal_start_utc']), boundary(cfg['signal_end_exclusive_utc'])
    test_a, test_b = boundary(cfg['final_test']['start']), boundary(cfg['final_test']['end'])
    require(a < test_a < test_b <= b, 'Test fuera del periodo observado')
    seen = set()
    for fold in cfg['development_folds']:
        require(fold['id'] not in seen, 'ID de fold repetido')
        seen.add(fold['id'])
        ta, tb, va, vb = [boundary(fold[k]) for k in ['train_start','train_end','validation_start','validation_end']]
        require(a <= ta < tb <= va < vb <= test_a, 'Desarrollo se solapa con test o viola orden temporal')
    for day in cfg.get('previously_inspected_dates', []):
        d = boundary(day + 'T00:00:00Z')
        require(d + 86400 * SECOND <= test_a or d >= test_b, 'El test incluye un dia previamente explorado')

def select_block(windows, start, end, purge_hours, stride_minutes, exclude_flat=True):
    require(stride_minutes >= 1 and int(stride_minutes) == stride_minutes, 'Stride debe ser entero positivo')
    starts, ends = time_ns(windows.start_utc), time_ns(windows.end_exclusive_utc)
    eligible = (starts >= boundary(start)) & (ends + int(purge_hours * 3600 * SECOND) <= boundary(end))
    eligible &= (starts % (int(stride_minutes) * 60 * SECOND)) == 0
    if exclude_flat and 'quality_flat' in windows:
        require(windows.quality_flat.isin([True, False]).all(), 'Calidad plana no booleana')
        eligible &= ~windows.quality_flat.to_numpy(bool)
    return np.flatnonzero(eligible)

def select_fold(windows, data_cfg, training_cfg, fold):
    validate_protocol(data_cfg)
    purge = max(training_cfg['horizons_hours'])
    train = select_block(windows, fold['train_start'], fold['train_end'], purge,
                         training_cfg['train_stride_minutes'], training_cfg.get('exclude_flat_windows', True))
    val = select_block(windows, fold['validation_start'], fold['validation_end'], purge,
                       training_cfg['evaluation_stride_minutes'], training_cfg.get('exclude_flat_windows', True))
    require(len(train) > 0 and len(val) > 0, 'Particion sin ejemplos despues de purga')
    require(train[-1] < val[0], 'Particiones fuera de orden')
    for h in training_cfg['horizons_hours']:
        require(windows.iloc[np.r_[train,val]][f'valid_{h}h'].eq(True).all(), 'Etiquetas sin cobertura')
    return train, val

def nonoverlap_positions(times, hours):
    positions, next_time = [], -1
    for i, t in enumerate(np.asarray(times, dtype=np.int64)):
        if t >= next_time:
            positions.append(i)
            next_time = t + int(hours * 3600 * SECOND)
    return np.asarray(positions, dtype=int)

def spread_subset(indices, maximum):
    """Solo para integracion: cubre todo el calendario, sin mirar objetivos."""
    if maximum is None or len(indices) <= maximum:
        return np.asarray(indices)
    return np.asarray(indices)[np.unique(np.linspace(0, len(indices) - 1, maximum, dtype=int))]
