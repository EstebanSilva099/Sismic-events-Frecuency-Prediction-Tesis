"""Recalcula las tablas del manuscrito a partir de la evidencia congelada."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'evidencia'
CONFIG = ROOT / 'ampliacion/configuracion'
sys.path.insert(0, str(ROOT / 'ampliacion/src'))
from comun import read_json, require, sha256
from evaluacion import metrics
from protocolo import SECOND, boundary, time_ns

MODELS = ('lstm_matched', 'ssl_transformer')
HORIZONS = (1, 6, 24)
SEEDS = (20261109, 20261110, 20261111)
FOLDS = ('febrero_inicial', 'febrero_final', 'marzo_inicial')
EXPECTED_WINDOWS = 4166
METRICS = ('mae', 'rmse', 'bias', 'poisson_deviance', 'r2')


def load(name):
    with np.load(EVIDENCE / name, allow_pickle=False) as archive:
        values = dict(archive)
    for key, expected in [('models', MODELS), ('horizons', HORIZONS), ('seeds', SEEDS)]:
        require(tuple(values[key]) == expected, f'Orden incompatible de {key}')
    predictions = values['predicted']
    require(np.isfinite(predictions).all() and (predictions > 0).all(), 'Pronósticos inválidos')
    observed = values['observed']
    require(observed.dtype.kind in 'iu' and (observed >= 0).all(), 'Conteos observados inválidos')
    return values


def read_test():
    test = load('predicciones_test.npz')
    observed, predicted = test['observed'], test['predicted']
    require(observed.shape == (EXPECTED_WINDOWS, 3), 'Forma de las etiquetas de test')
    require(predicted.shape == (2, 3, 3, EXPECTED_WINDOWS), 'Forma de los pronósticos de test')
    require(len(np.unique(test['window_id'])) == EXPECTED_WINDOWS, 'Origen duplicado')
    ends = time_ns(test['end_utc'])
    validate_origins(ends - 60 * SECOND, '2025-01-01T00:00:00Z', '2025-02-01T00:00:00Z', 10)
    return test


def validate_origins(starts, start, end, stride):
    require(np.all(np.diff(starts) > 0), 'Los orígenes deben ser únicos y estar en orden')
    require(starts[0] >= boundary(start) and starts[-1] + (24 * 3600 + 60) * SECOND <= boundary(end),
            'Una observación o etiqueta cruza la frontera del bloque')
    require((starts % (stride * 60 * SECOND) == 0).all(), 'Orígenes fuera de la malla UTC')


def test_metrics(test):
    rows = []
    for i, model in enumerate(MODELS):
        for k, h in enumerate(HORIZONS):
            y = test['observed'][:, k].astype(float)
            variance = np.square(y - y.mean()).sum()
            require(variance > 0, 'R² indefinido: varianza nula')
            for j, seed in enumerate(SEEDS):
                forecast = test['predicted'][i, j, k]
                values = metrics(y, forecast)
                values['r2'] = 1 - np.square(forecast - y).sum() / variance
                rows.append(dict(model=model, horizon_hours=h, seed=seed,
                                 **{key: values[key] for key in METRICS}))
    return pd.DataFrame(rows).groupby(['model','horizon_hours'])[list(METRICS)].mean()


def circular_mae(test):
    days = pd.to_datetime(test['end_utc'], utc=True).floor('D')
    calendar = pd.date_range('2025-01-01', periods=30, freq='D', tz='UTC')
    encoded = calendar.get_indexer(days)
    require((encoded >= 0).all(), 'Día fuera de la rejilla')
    rows = []
    for k, h in enumerate(HORIZONS):
        errors = np.abs(test['predicted'][:, :, k] - test['observed'][:, k]).mean(axis=1)
        daily = np.stack([np.bincount(encoded, weights=v, minlength=30) for v in errors], axis=1)
        lstm, compact = daily.sum(axis=0)
        point = 100 * (lstm - compact) / lstm
        for block_size in (2, 3):
            rng = np.random.default_rng(20261119)
            starts = rng.integers(0, 30, size=(5000, 30 // block_size))
            indices = (starts[..., None] + np.arange(block_size)) % 30
            pairs = daily[indices.reshape(5000, 30)].sum(axis=1)
            changes = 100 * (pairs[:, 0] - pairs[:, 1]) / pairs[:, 0]
            low, high = np.quantile(changes, [0.025, 0.975])
            rows.append(dict(horizon=h, block_days=block_size, point=point, low=low, high=high))
    return pd.DataFrame(rows)


def dev_metrics(reference):
    dev = load('predicciones_desarrollo.npz')
    require(tuple(dev['folds']) == FOLDS, 'Folds incompatibles')
    require(dev['observed'].shape == (3,1872,3), 'Forma de etiquetas de validación')
    require(dev['predicted'].shape == (3,2,3,3,1872), 'Forma de pronósticos de validación')
    data = read_json(CONFIG / 'datos_2019q1.json')
    for i, fold in enumerate(data['development_folds']):
        require(fold['id'] == FOLDS[i], 'Identificador de fold incompatible')
        for j, (split, stride) in enumerate([('train',5),('validation',10)]):
            starts = dev[f'{fold["id"]}_{split}_start']
            require(len(starts) == reference['partitions'][i][j], 'Recuento de orígenes incorrecto')
            validate_origins(starts, fold[f'{split}_start'], fold[f'{split}_end'], stride)
    absolute = np.abs(dev['predicted'] - dev['observed'].transpose(0, 2, 1)[:, None, None])
    mae = absolute.mean(axis=(2, 4))
    rows = []
    for k, h in enumerate(HORIZONS):
        for j, model in enumerate(MODELS):
            values = mae[:, j, k]
            rows.append(dict(horizon_hours=h, model=model, D1=values[0], D2=values[1],
                             D3=values[2], mean=values.mean()))
    return pd.DataFrame(rows)


def validate_registry():
    registry = read_json(EVIDENCE / 'registro_test.json')
    require(pd.Timestamp(registry['registered_utc']) < pd.Timestamp(registry['first_access_utc']),
            'El registro debe preceder al primer acceso')
    expected = {(m, h, s) for m in MODELS for h in HORIZONS for s in SEEDS}
    jobs = registry['checkpoints']
    require(len(jobs) == 18 and {(j['model'],j['horizon_hours'],j['seed']) for j in jobs} == expected,
            'Selección de checkpoints incompleta')
    for job in jobs:
        path = (ROOT / job['checkpoint']).resolve()
        require(path.is_relative_to(EVIDENCE / 'checkpoints'), 'Ruta de pesos inválida')
        require(job['fold'] == FOLDS[-1] and job['selection_metric'] == 'mae', 'Selección incompatible')
        require(sha256(path) == job['checkpoint_sha256'], f'Checkpoint alterado: {path.name}')
    return registry


def validate_benchmark(reference, registry, records):
    benchmark = records['benchmark']
    jobs = {j['model']:j for j in registry['checkpoints'] if j['seed']==SEEDS[0] and j['horizon_hours']==24}
    archive_models = ('lstm_matched', 'compact_ssl')
    rows = []
    for model, archived in zip(MODELS, archive_models):
        source = 'lstm_checkpoint_sha256' if model == MODELS[0] else 'compact_checkpoint_sha256'
        require(benchmark[source] == jobs[model]['checkpoint_sha256'], 'Pesos de benchmark incompatibles')
        data = benchmark['latency'][archived]
        samples = data['individual_ms']
        require(len(samples) == data['repetitions'] == 50 and data['warmup'] == 10, 'Protocolo de latencia incorrecto')
        name = 'compact_forecast_active_parameters' if archived=='compact_ssl' else archived
        n = benchmark['parameters'][name]
        rows.append([f'{n:,}',f'{np.median(samples):.2f}',f'{np.quantile(samples,.95):.2f}'])
    require(rows == reference['cost'], 'Tabla de latencias diferente del paper')
    perplexity = []
    for seed in SEEDS:
        history = records['training'][str(seed)]['pretraining']
        require(len(history) == 10, 'El preentrenamiento no tiene diez épocas')
        perplexity.append(history[-1]['codebook_perplexity'])
        for h in HORIZONS:
            history = records['training'][str(seed)]['counts'][str(h)]
            best = min(history, key=lambda row: row['validation_mae'])
            match = next(j for j in registry['checkpoints'] if j['model'] == MODELS[1]
                         and j['seed'] == seed and j['horizon_hours'] == h)
            require(best['epoch'] == match['best_epoch'], 'Época de Transformer incompatible')
    require([round(min(perplexity),2),round(max(perplexity),2)] == [28.00,28.35], 'Perplejidad diferente del paper')


def verify(manuscript=None):
    integrity = read_json(EVIDENCE / 'integridad.json')
    for relative, digest in integrity.items():
        path = (EVIDENCE / relative).resolve()
        require(path.is_relative_to(EVIDENCE) and sha256(path) == digest,
                f'La evidencia archivada cambió: {relative}')
    reference = read_json(EVIDENCE / 'referencia_paper.json')
    if manuscript is not None:
        require(sha256(manuscript) == reference['paper_sha256'], 'El main.tex no coincide con esta versión del repositorio')
    test = read_test()
    model_metrics = test_metrics(test)
    rows = [model_metrics.loc[model,h] for h in HORIZONS for model in MODELS]
    require([[f'{value:.4f}' for value in row] for row in rows] == reference['test_results'], 'Difieren las métricas de test')
    development = dev_metrics(reference)
    require([[f'{value:.4f}' for value in row] for row in development[['D1','D2','D3','mean']].to_numpy()]
            == reference['development'], 'Difiere el MAE de validación del paper')
    intervals = circular_mae(test)
    np.testing.assert_allclose(intervals.to_numpy(), reference['paired_mae'], atol=1e-8, rtol=0)
    registry = validate_registry()
    records = read_json(EVIDENCE / 'historias_y_benchmark.json')
    validate_benchmark(reference, registry, records)
    audit = read_json(EVIDENCE / 'auditoria_datos.json')
    for i, name in enumerate(('CI_GSC_2019Q1','CI_GSC_TEST_202501')):
        data = audit[name]
        for field, table_label in [('expected_windows','Expected windows'),('accepted_windows','Accepted windows'),
                                   ('discarded_windows','Rejected windows')]:
            require(data[field] == reference['databases'][table_label][i], f'Recuento incorrecto: {name} {field}')
        require(data['samples_verified']==data['accepted_windows']*3*2400, 'Auditoría de muestras incompleta')
        require(data['labels_independently_recounted']==data['accepted_windows']*3, 'Recuento de etiquetas incompleto')
    return test, model_metrics, development, intervals, records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manuscrito', type=Path, help='Compara además el SHA-256 del main.tex local')
    args = parser.parse_args()
    _, table, development, comparison, _ = verify(args.manuscrito)
    print(development.to_string(index=False, float_format=lambda n: f'{n:.4f}'))
    print(table.to_string(float_format=lambda n: f'{n:.4f}'))
    print(comparison.to_string(index=False, float_format=lambda n: f'{n:.4f}'))
    print('Verificados los datos registrados, folds, checkpoints, métricas e intervalos del paper.')
