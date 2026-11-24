"""Auditoria aritmetica y de fronteras sobre la evaluacion final ya terminada."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def checksum(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dt(value):
    return datetime.fromisoformat(value.replace('Z', '+00:00'))


def contained(value):
    path = (ROOT/value).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('Ruta fuera del proyecto')
    return path


def audit(name):
    folder = contained('transformer/resultados/finales/'+name)
    frozen = read(folder/'congelado.json')
    state = read(folder/'estado.json')
    assert state['status'] == 'completado' and not state['selection_on_test']
    cfg = frozen['snapshot']['config']
    marker = read(contained(cfg['dataset_dir'])/'test_utilizado.json')
    assert marker['status'] == 'completado'
    assert marker['freeze_sha256'] == checksum(folder/'congelado.json') == state['freeze_sha256']
    assert dt(frozen['created_utc']) < dt(marker['first_access_utc']) <= dt(state['finished_utc'])
    assert checksum(folder/'preflight.json') == frozen['preflight_sha256']
    for path, expected in frozen['snapshot']['artifacts'].items():
        assert checksum(contained(path)) == expected, path
    interval = frozen['snapshot']['final_test']
    a, b = dt(interval['start']), dt(interval['end'])
    purge = timedelta(hours=cfg['purge_hours'])
    source = rows(contained(cfg['dataset_dir'])/'ventanas.csv')
    eligible = {}
    for r in source:
        start, end = dt(r['start_utc']), dt(r['end_exclusive_utc'])
        if start >= a and end+purge <= b and start.minute % cfg['evaluation_stride_minutes'] == 0:
            if cfg['exclude_flat_windows'] and r['quality_flat'].lower() == 'true':
                continue
            eligible[r['window_id']] = r
    partition = rows(folder/'particion_test.csv')
    assert len(partition) == len(eligible) == state['origins']
    assert {r['window_id'] for r in partition} == set(eligible)
    cases = read(folder/'trabajos.json')
    assert {(r['seed'], r['model']) for r in cases} == {(s, m) for s in cfg['seeds'] for m in cfg['models']}
    assert len(cases) == len(cfg['seeds'])*len(cfg['models'])
    aggregate = defaultdict(list)
    checked_rows = 0
    for case in cases:
        path = contained(case['file'])
        assert checksum(path) == case['sha256']
        forecasts = rows(path)
        assert len(forecasts) == len(eligible)*len(cfg['horizons_hours'])
        assert len({(r['window_id'], r['horizon_hours']) for r in forecasts}) == len(forecasts)
        for h in cfg['horizons_hours']:
            selected = [r for r in forecasts if int(r['horizon_hours']) == h]
            assert {r['window_id'] for r in selected} == set(eligible)
            errors = []
            for r in selected:
                src = eligible[r['window_id']]
                assert int(r['seed']) == case['seed'] and r['model'] == case['model'] and r['split'] == 'test'
                assert r['end_exclusive_utc'] == src['end_exclusive_utc']
                assert float(r['observed']) == float(src[f'n_{h}h'])
                assert math.isfinite(float(r['predicted'])) and float(r['predicted']) >= 0
                errors.append(float(r['predicted'])-float(r['observed']))
            values = (math.fsum(abs(e) for e in errors)/len(errors),
                      math.sqrt(math.fsum(e*e for e in errors)/len(errors)), math.fsum(errors)/len(errors))
            aggregate[(case['model'], h)].append(values)
        checked_rows += len(forecasts)
    summary = rows(folder/'resumen_modelos.csv')
    assert len(summary) == len(cfg['models'])*len(cfg['horizons_hours'])
    for r in summary:
        values = aggregate[(r['model'], int(r['horizon_hours']))]
        assert len(values) == int(r['runs']) == len(cfg['seeds'])
        for i, field in enumerate(['mae', 'rmse', 'bias']):
            expected = math.fsum(v[i] for v in values)/len(values)
            assert math.isclose(float(r[field]), expected, rel_tol=1e-10, abs_tol=1e-10), (r['model'], field)
    result = {'passed': True, 'models': len(cfg['models']), 'seeds': len(cfg['seeds']),
        'forecast_files_hash_checked': len(cases), 'prediction_rows_checked': checked_rows,
        'origins_per_seed_model': len(eligible), 'freeze_precedes_first_test_access': True,
        'frozen_artifact_hashes_checked': len(frozen['snapshot']['artifacts']),
        'aggregate_metrics_independently_recomputed': len(summary)*3,
        'test_consumed_no_further_selection_allowed': True,
        'artifact_hashes': {p.name: checksum(p) for p in [folder/'RESULTADOS_FINALES.md', folder/'resumen_modelos.csv',
            folder/'comparaciones_pareadas.csv', folder/'graficas/comparacion_test.png']}}
    (folder/'auditoria_entrega.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='fusion_residual_v1')
    audit(parser.parse_args().run)
