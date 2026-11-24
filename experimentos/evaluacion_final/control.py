"""Congelacion, acceso exclusivo y reanudacion de una sola evaluacion final."""
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from inferencia import (HERE, ROOT, Inference, prediction_frame, verify_future_targets,
                        project_path, read_json, require, sha256, relative)
from comun import write_json, now
from experimento import digest, environment
from almacen import WaveformStore
from protocolo import select_block, boundary, time_ns, validate_protocol
from ajuste import seed_all


def same_snapshot(expected, actual):
    require(expected == actual, 'Codigo, configuracion, datos, modelos o entorno distintos de la version verificada/congelada')


def claim_test(marker, claim):
    """El primer acceso se crea de forma exclusiva, incluso entre procesos."""
    value = {**claim, 'first_access_utc': now(), 'status': 'en_evaluacion'}
    try:
        with Path(marker).open('x', encoding='utf-8') as f:
            json.dump(value, f, indent=2, allow_nan=False)
            f.write('\n')
    except FileExistsError:
        old = read_json(marker)
        require(all(old.get(k) == v for k, v in claim.items()),
                'El test ya fue abierto por otra congelacion; no reutilizarlo para seleccionar modelos')


def inventory(cfg):
    artifacts = {}
    def add(p, expected=None):
        p = Path(p)
        actual = sha256(p)
        require(expected is None or actual == expected, f'Artefacto alterado: {relative(p)}')
        key = relative(p)
        require(key not in artifacts or artifacts[key] == actual, 'Fuentes incompatibles')
        artifacts[key] = actual
    for p in HERE.glob('*.py'):
        add(p)
    add(HERE/'configuracion.json')
    add(HERE/'PROTOCOLO_FINAL.md')
    for source in ['reference', 'context', 'residual']:
        folder = project_path(cfg[source+'_run'])
        state = read_json(folder/'estado.json')
        params = read_json(folder/'configuracion_utilizada.json')
        require(state['status'] == 'completado' and not params.get('smoke'), 'Fuente incompleta o prueba tecnica')
        require(not state.get('test_evaluated', False), 'Fuente ya seleccionada con test')
        require(params['seeds'] == cfg['seeds'] and cfg['fold'] in params['folds'], 'Semillas/fold de fuentes distintos')
        verification = 'verificacion_resultados.json' if source == 'reference' else 'verificacion.json'
        require(read_json(folder/verification)['passed'], 'Verificacion de fuente no aprobada')
        for file in ['configuracion_utilizada.json', 'procedencia.json', 'protocolo_datos.json', 'trabajos.json', verification]:
            add(folder/file)
        for p, checksum in read_json(folder/'procedencia.json')['code'].items():
            add(project_path(p), checksum)
        for job in read_json(folder/'trabajos.json'):
            if job['fold'] != cfg['fold'] or job['seed'] not in cfg['seeds'] or job['model'] not in cfg['models']:
                continue
            key = 'checkpoint' if 'checkpoint' in job else 'baseline'
            add(project_path(job[key]), job[key+'_sha256'])
            if source != 'reference':
                add(folder/'pronosticos'/f'{job["fold"]}_{job["seed"]}_{job["model"]}.csv', job['predictions_sha256'])
            else:
                add(folder/'pronosticos'/f'{job["fold"]}_seed_{job["seed"]}_h{job["horizon_hours"]}_{job["model"]}.csv')
        if source == 'context':
            for seed in cfg['seeds']:
                add(folder/'pronosticos'/f'{cfg["fold"]}_{seed}_training_median.csv')
        if source == 'reference':
            for seed in cfg['seeds']:
                add(folder/'trabajos'/cfg['fold']/f'seed_{seed}_ssl/mejor.pt')
    data = project_path(cfg['dataset_dir'])
    meta = read_json(data/'dataset.json')
    add(data/'dataset.json')
    add(data/'ventanas.csv', meta['window_table_sha256'])
    add(data/'terremotos_filtrados.csv', meta['events_sha256'])
    add(project_path(cfg['data_config']))
    for day in meta['days']:
        if day['accepted_windows']:
            add(data/'dias'/day['day']/'muestras.npy', day['npy_sha256'])
    require(str(torch.__version__) == cfg['torch_version'], 'Version de PyTorch distinta de la fijada')
    require(cfg['waveform_device'] == 'cuda' and torch.cuda.is_available(), 'GPU fijada no disponible')
    require(cfg['context_device'] == 'cpu' and not cfg['retrain'], 'Este evaluador no reentrena ni cambia dispositivo de contexto')
    protocol = read_json(project_path(cfg['data_config']))
    validate_protocol(protocol)
    require(protocol['development_folds'][-1]['id'] == cfg['fold'], 'Debe usarse el ultimo fold')
    return {'config': cfg, 'artifacts': artifacts, 'environment': environment(torch.device('cuda')),
            'final_test': protocol['final_test']}


def preflight(cfg, output):
    require(not (project_path(cfg['dataset_dir'])/'test_utilizado.json').exists(), 'Preflight solo antes de abrir test')
    require(not (output/'congelado.json').exists(), 'La corrida ya esta congelada')
    manifest = inventory(cfg)
    seed_all(cfg['seeds'][0], cfg['threads'])
    store = WaveformStore(project_path(cfg['dataset_dir']))
    protocol = read_json(project_path(cfg['data_config']))
    fold = next(f for f in protocol['development_folds'] if f['id'] == cfg['fold'])
    ids = select_block(store.windows, fold['validation_start'], fold['validation_end'], cfg['purge_hours'],
                       cfg['evaluation_stride_minutes'], cfg['exclude_flat_windows'])
    require(len(ids) > 0 and time_ns(store.windows.iloc[ids].end_exclusive_utc).max() < boundary(protocol['final_test']['start']),
            'Preflight fuera de validacion')
    engine = Inference(cfg, store)
    rows = []
    for seed in cfg['seeds']:
        for name, prediction in engine.predict_seed(ids, seed):
            saved = engine.development_predictions(seed, name)
            for j, h in enumerate(cfg['horizons_hours']):
                reference = saved[saved.horizon_hours == h].set_index('window_id')
                require(len(reference) == len(ids), 'Cadencia/origenes de validacion distintos')
                values = reference.loc[store.windows.iloc[ids].window_id, 'predicted'].to_numpy(float)
                np.testing.assert_allclose(prediction[:, j], values, rtol=cfg['parity_rtol'], atol=cfg['parity_atol'],
                                           err_msg=f'Paridad {name}/{seed}/{h}')
                rows.append({'model': name, 'seed': seed, 'horizon_hours': h,
                             'max_absolute_difference': float(np.max(np.abs(prediction[:, j]-values)))})
    require(len(rows) == len(cfg['models'])*len(cfg['seeds'])*3, 'Preflight incompleto')
    same_snapshot(manifest, inventory(cfg))
    write_json(output/'preflight.json', {'passed': True, 'finished_utc': now(), 'snapshot': manifest,
        'origins': len(ids), 'comparisons': rows, 'test_accessed': False})
    print(f'Preflight aprobado: {len(rows)} comparaciones, {len(ids)} origenes de validacion; test cerrado.', flush=True)


def freeze(cfg, output):
    marker = project_path(cfg['dataset_dir'])/'test_utilizado.json'
    require(not marker.exists(), 'El test ya fue abierto')
    check = read_json(output/'preflight.json')
    require(check['passed'] and not check['test_accessed'], 'Falta preflight aprobado')
    snapshot = inventory(cfg)
    same_snapshot(check['snapshot'], snapshot)
    value = {'created_utc': now(), 'snapshot': snapshot, 'preflight_sha256': sha256(output/'preflight.json'),
             'selection_on_test': False, 'primary_model': cfg['primary_model']}
    lock = output/'congelado.json'
    if lock.exists():
        old = read_json(lock)
        same_snapshot(old['snapshot'], snapshot)
        require(old['preflight_sha256'] == value['preflight_sha256'], 'Preflight cambiado despues de congelar')
        return
    with lock.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')
    print('Congelacion guardada. Configuracion, modelos y comparaciones fijados antes de abrir test.', flush=True)


def evaluate(cfg, output):
    frozen = read_json(output/'congelado.json')
    same_snapshot(frozen['snapshot'], inventory(cfg))
    require(sha256(output/'preflight.json') == frozen['preflight_sha256'], 'Preflight modificado')
    seed_all(cfg['seeds'][0], cfg['threads'])
    marker = project_path(cfg['dataset_dir'])/'test_utilizado.json'
    claim = {'run': relative(output), 'freeze_sha256': sha256(output/'congelado.json'), 'test': frozen['snapshot']['final_test']}
    claim_test(marker, claim)
    # No se permite una segunda instancia sobre la misma corrida.
    running = output/'evaluando.lock'
    with running.open('x', encoding='utf-8') as f:
        f.write(now())
    try:
        if (output/'estado.json').exists() and read_json(output/'estado.json')['status'] == 'completado':
            verify_saved_jobs(output, cfg)
            print(f'Evaluacion ya terminada, sin recalcular ni seleccionar: {output}', flush=True)
            return
        store = WaveformStore(project_path(cfg['dataset_dir']))
        interval = claim['test']
        ids = select_block(store.windows, interval['start'], interval['end'], cfg['purge_hours'],
                           cfg['evaluation_stride_minutes'], cfg['exclude_flat_windows'])
        require(len(ids) > 0, 'Test sin origenes elegibles')
        labels = verify_future_targets(store, ids)
        part = store.windows.iloc[ids][['window_id', 'start_utc', 'end_exclusive_utc']].copy()
        part.to_csv(output/'particion_test.csv', index=False)
        engine = Inference(cfg, store)
        (output/'pronosticos').mkdir(exist_ok=True)
        jobs = read_json(output/'trabajos.json') if (output/'trabajos.json').exists() else []
        completed = {(j['seed'], j['model']): j for j in jobs}
        for seed in cfg['seeds']:
            # predict_seed no accede a etiquetas; las etiquetas solo se agregan al CSV despues de inferir.
            for name, values in engine.predict_seed(ids, seed):
                path = output/'pronosticos'/f'{seed}_{name}.csv'
                if (seed, name) in completed:
                    require(sha256(path) == completed[(seed, name)]['sha256'], 'Pronosticos guardados alterados')
                    continue
                frame = prediction_frame(store, ids, seed, name, values, 'test')
                frame.to_csv(path, index=False)
                job = {'model': name, 'seed': seed, 'file': relative(path), 'sha256': sha256(path),
                       'origins': len(ids), 'freeze_sha256': claim['freeze_sha256']}
                jobs.append(job)
                write_json(output/'trabajos.json', jobs)
        verify_saved_jobs(output, cfg)
        same_snapshot(frozen['snapshot'], inventory(cfg))
        from informes_finales import reports
        results = reports(output, cfg)
        write_json(output/'verificacion.json', {'passed': True, 'future_counts_independently_recounted': labels,
            'jobs': len(jobs), 'origins_per_seed_model': len(ids), 'model_selection_on_test': False,
            'retrained': False, 'freeze_sha256': claim['freeze_sha256'], **results})
        write_json(output/'estado.json', {'status': 'completado', 'finished_utc': now(), 'test_evaluated': True,
            'freeze_sha256': claim['freeze_sha256'], 'models': len(cfg['models']), 'seeds': cfg['seeds'],
            'origins': len(ids), 'selection_on_test': False})
        previous = read_json(marker)
        write_json(marker, {**previous, 'status': 'completado', 'finished_utc': now()})
        print(f'Evaluacion final completada: {output}', flush=True)
    except BaseException as exc:
        write_json(output/'estado.json', {'status': 'interrumpido', 'updated_utc': now(),
            'error': type(exc).__name__+': '+str(exc), 'test_evaluated': True, 'selection_on_test': False})
        raise
    finally:
        running.unlink(missing_ok=True)


def verify_saved_jobs(output, cfg):
    jobs = read_json(output/'trabajos.json')
    expected = {(seed, name) for seed in cfg['seeds'] for name in cfg['models']}
    require(len(jobs) == len(expected) and {(j['seed'], j['model']) for j in jobs} == expected, 'Evaluacion incompleta')
    for job in jobs:
        require(sha256(project_path(job['file'])) == job['sha256'], 'Pronostico alterado')
        require(job['freeze_sha256'] == sha256(output/'congelado.json'), 'Trabajo de otra congelacion')

