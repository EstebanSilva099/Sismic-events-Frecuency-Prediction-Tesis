"""Reproduce la inferencia de enero de 2025 con checkpoints ya congelados."""
import argparse
from pathlib import Path

import numpy as np
import torch

from verificar import CONFIG, FOLDS, HORIZONS, MODELS, ROOT, SEEDS, read_test, test_metrics, validate_registry
from ajuste import choose_device, model_for, predict, seed_all
from almacen import WaveformStore
from comun import now, project_path, read_json, require, sha256, write_json
from protocolo import boundary, select_block, time_ns, validate_protocol


def load_checkpoint(job, device):
    path = project_path(job['checkpoint'])
    require(sha256(path) == job['checkpoint_sha256'], f'Checkpoint alterado: {path.name}')
    state = torch.load(path, map_location='cpu', weights_only=True)
    require(state['format_version'] == 2 and state['channels'] == ['BHE','BHN','BHZ'], 'Formato incompatible')
    for k, v in {'kind':'model','seed':'seed','fold':'fold','horizon_hours':'horizon_hours','best_epoch':'best_epoch'}.items():
        require(state[k] == job[v], f'Identidad de checkpoint incompatible: {k}')
    prep = state['preprocessing']
    require(prep == {'normalization':'per_window_per_channel','source_rate_hz':40,'target_rate_hz':100},
            'Preprocesamiento incompatible con la comparación')
    cfg = dict(model=state['model_config'], target_rate_hz=state['target_rate_hz'],
               lstm_hidden_size=state['lstm_hidden_size'])
    model = model_for(job['model'], cfg).to(device).eval()
    model.load_state_dict(state['state_dict'], strict=True)
    return model, prep


def frozen_jobs(run):
    if run is None:
        return validate_registry()['checkpoints']
    run = run.resolve()
    require(run.is_relative_to(ROOT / 'transformer/resultados/ampliados'), 'Corrida fuera del repositorio')
    lock = read_json(run / 'congelado.json')
    test_config = CONFIG / 'datos_test_202501.json'
    require(lock['independent_test_config_sha256'] == sha256(test_config) and
            lock['independent_test'] == read_json(test_config)['final_test'],
            'La configuración de enero 2025 cambió después de la congelación')
    provenance = read_json(run / 'procedencia.json')
    require(lock['run_signature'] == provenance['signature'], 'La congelación y la corrida difieren')
    for source, digest in provenance['code'].items():
        require(sha256(project_path(source)) == digest, f'Código cambiado desde el desarrollo: {source}')
    for filename, field in (('configuracion_utilizada.json','config_sha256'),('protocolo_datos.json','protocol_sha256')):
        require(sha256(run / filename) == lock[field], f'Archivo alterado después de congelar: {filename}')
    config = read_json(run / 'configuracion_utilizada.json')
    require(set(config['models']) == set(MODELS) and tuple(config['seeds']) == SEEDS and
            tuple(config['horizons_hours']) == HORIZONS and tuple(config['folds']) == FOLDS and
            not config.get('smoke'), 'Se requiere la configuración completa del paper')
    jobs = lock['jobs']
    require(len(jobs) == 18 and {(j['model'],j['horizon_hours'],j['seed']) for j in jobs}
            == {(m,h,s) for m in MODELS for h in HORIZONS for s in SEEDS}, 'Congelación incompleta')
    require(all(j['fold'] == 'marzo_inicial' and j['selection_metric'] == 'mae' for j in jobs),
            'Solo se admiten checkpoints del fold D3 elegidos por MAE de validación')
    return jobs


def run_test(output, dataset=None, run=None, device_name='auto', sample=False):
    output = output.resolve()
    require(output.is_relative_to(ROOT / 'resultados') and not output.exists(),
            'Use un destino nuevo dentro de resultados/')
    config = read_json(CONFIG / 'datos_test_202501.json')
    validate_protocol(config)
    jobs = frozen_jobs(run)
    original = read_test() if run is None else None
    require(not sample or original is not None, 'La muestra técnica usa los checkpoints archivados')
    folder = project_path(config['dataset_dir']) if dataset is None else dataset
    store = WaveformStore(folder, verify_shards=True, relocated=dataset is not None)
    require(store.metadata['config']==config, 'La adquisición no coincide con datos_test_202501.json')
    start, end = config['final_test']['start'], config['final_test']['end']
    ids = select_block(store.windows,start,end,24,10,True)
    expected = (boundary(end) - boundary(start)) // (600 * 10**9) - 144
    require(len(ids) >= 0.9 * expected, 'Cobertura insuficiente en el mes fijado')
    origins = store.windows.iloc[ids]
    require(all(origins[f'valid_{h}h'].eq(True).all() for h in HORIZONS), 'Etiquetas de test sin cobertura')
    observed = origins[[f'n_{h}h' for h in HORIZONS]].to_numpy(dtype='int64')
    if original is not None:
        np.testing.assert_array_equal(origins.window_id, original['window_id'])
        np.testing.assert_array_equal(time_ns(origins.end_exclusive_utc), time_ns(original['end_utc']))
        np.testing.assert_array_equal(observed, original['observed'])
    if sample:
        ids, origins, observed = ids[:32], origins.iloc[:32], observed[:32]
    device = choose_device(device_name)
    forecasts = np.empty((2,3,3,len(ids)), dtype=np.float64)
    for job in jobs:
        model, h, seed = job['model'], job['horizon_hours'], job['seed']
        i, j, k = MODELS.index(model), SEEDS.index(seed), HORIZONS.index(h)
        seed_all(seed, 1)
        net, preprocessing = load_checkpoint(job, device)
        forecasts[i,j,k] = predict(net,store,ids,preprocessing,{'batch_size':32,'workers':0}, device)
        print(f'{model} · {h} h · {seed} · {len(ids)} orígenes', flush=True)
    delta = None
    tolerance = None
    if original is not None:
        frozen = original['predicted'][..., :len(ids)]
        delta = float(np.max(np.abs(forecasts - frozen)))
        # CUDA and CPU kernels need not accumulate in identical order.
        tolerance = dict(atol=1e-5, rtol=1e-5 if device.type == 'cuda' and
                         str(torch.__version__) == '2.11.0+cu128' else 1e-4)
        np.testing.assert_allclose(forecasts, frozen, **tolerance)
    output.mkdir(parents=True, exist_ok=False)
    values = dict(window_id=origins.window_id.to_numpy(dtype=str),end_utc=origins.end_exclusive_utc.to_numpy(dtype=str),
                  observed=observed,predicted=forecasts,models=MODELS,seeds=SEEDS,horizons=HORIZONS)
    np.savez_compressed(output / 'pronosticos.npz', **values)
    if not sample:
        test_metrics(values).to_csv(output / 'metricas.csv')
    write_json(output / 'procedencia.json', dict(timestamp_utc=now(), device=str(device), torch=str(torch.__version__),
        sample_only=sample, origins=len(ids), expected_origins=int(expected), max_difference_from_archive=delta,
        parity_tolerance=tolerance,
        source='historical_checkpoints' if run is None else 'retrained_frozen_checkpoints',
        fit_on_test=False, windows_sha256=store.metadata['window_table_sha256'],
        checkpoint_sha256=[j['checkpoint_sha256'] for j in jobs]))
    print(f'Reproducción guardada en {output}. Diferencia máxima frente al archivo: {delta}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--salida', type=Path, default=ROOT/'resultados/inferencia_2025')
    parser.add_argument('--dataset', type=Path, help='Base procesada compatible en otra ubicación')
    parser.add_argument('--run', type=Path, help='Ejecución completa previamente congelada')
    parser.add_argument('--device', choices=('auto','cpu','cuda'), default='auto')
    parser.add_argument('--muestra', action='store_true', help='Verificación técnica de los primeros 32 orígenes')
    args = parser.parse_args()
    run_test(args.salida,args.dataset,args.run,args.device,args.muestra)
