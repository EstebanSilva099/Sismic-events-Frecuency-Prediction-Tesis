"""Auditoria independiente de particiones, pronosticos y artefactos de una corrida."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'src'))
from comun import ROOT, project_path, read_json, write_json, sha256, require, relative

def verify(run):
    run = Path(run).resolve()
    cfg = read_json(run/'configuracion_utilizada.json')
    state = read_json(run/'estado.json')
    require(state['status']=='completado','La ejecucion todavia no termino')
    data = project_path(cfg['dataset_dir'])
    meta = read_json(data/'dataset.json')
    provenance = read_json(run/'procedencia.json')
    windows = pd.read_csv(data/'ventanas.csv').set_index('window_id',drop=False)
    require(sha256(data/'ventanas.csv')==meta['window_table_sha256']==provenance['windows_sha256'],'Tabla de ventanas alterada')
    require(len(windows)==meta['accepted_windows'],'Recuento global incorrecto')
    require(windows.index.is_unique,'IDs duplicados')
    require(meta['accepted_windows']+meta['discarded_windows']==meta['expected_windows'],'Faltan ventanas o descartes en el calendario')
    for name,expected in provenance['code'].items():
        require(sha256(project_path(name))==expected,f'El codigo cambio: {name}')
    for day in meta['days']:
        if day['accepted_windows']:
            array_path = data/'dias'/day['day']/'muestras.npy'
            require(sha256(array_path)==day['npy_sha256'],'Matriz diaria alterada')
            array = np.load(array_path,mmap_mode='r',allow_pickle=False)
            require(array.shape==(day['accepted_windows'],3,2400),'Forma de shard incorrecta')
    protocol = read_json(run/'protocolo_datos.json')
    folds = {f['id']:f for f in protocol['development_folds']}
    maximum_h = max(cfg['horizons_hours'])
    origins = {}
    for fold in cfg['folds']:
        partition = pd.read_csv(run/f'particiones_{fold}.csv')
        for role in ['train','validation']:
            selected = partition[partition.split==role]
            start = pd.Timestamp(folds[fold]['train_start' if role=='train' else 'validation_start'])
            end = pd.Timestamp(folds[fold]['train_end' if role=='train' else 'validation_end'])
            require((pd.to_datetime(selected.start_utc,utc=True)>=start).all(),'Entrada anterior a su bloque')
            require((pd.to_datetime(selected.end_exclusive_utc,utc=True)+pd.Timedelta(hours=maximum_h)<=end).all(),'Objetivo cruza una frontera')
        origins[fold] = set(partition[partition.split=='validation'].window_id)
    metrics = pd.read_csv(run/'metricas.csv')
    forecast_rows = 0
    jobs = read_json(run/'trabajos.json')
    require(len(jobs)==len(cfg['folds'])*len(cfg['seeds'])*len(cfg['horizons_hours'])*len(cfg['models']),'Faltan trabajos')
    require(len(list((run/'pronosticos').glob('*.csv')))==len(jobs),'Faltan tablas de pronosticos')
    checkpoints = 0
    for job in jobs:
        if 'checkpoint' in job:
            require(sha256(project_path(job['checkpoint']))==job['checkpoint_sha256'],'Checkpoint alterado')
            marker = read_json(project_path(job['checkpoint']).parent/'completado.json')
            require(marker['reload_verified'],'Recarga sin verificar')
            checkpoints += 1
    for p in (run/'pronosticos').glob('*.csv'):
        frame = pd.read_csv(p)
        fold,seed,horizon,model = [frame[c].iloc[0] for c in ['fold','seed','horizon_hours','model']]
        require(frame.window_id.is_unique and set(frame.window_id)==origins[fold],'Origenes de comparacion diferentes')
        require(frame.split.eq('validation').all(),'Se evaluo un periodo fuera del desarrollo')
        expected = windows.loc[frame.window_id,f'n_{horizon}h'].to_numpy(float)
        require(np.array_equal(expected,frame.observed),'Objetivos incompatibles con la base')
        error = frame.predicted.to_numpy()-expected
        row = metrics[(metrics.fold==fold)&(metrics.seed==seed)&(metrics.horizon_hours==horizon)&
                      (metrics.model==model)&(metrics.subset=='todas')].iloc[0]
        require(np.isclose(np.abs(error).mean(),row.mae),'MAE mal calculado')
        require(np.isclose(np.sqrt(np.mean(error**2)),row.rmse),'RMSE mal calculado')
        require(np.isclose(error.mean(),row.bias),'Sesgo mal calculado')
        forecast_rows += len(frame)
    require(not (data/'test_utilizado.json').exists() and not state['test_evaluated'],'La prueba real ya fue consultada')
    artifact_checks = {}
    for name in ['comparacion_mae.png','pronosticos_vs_catalogo.png','curvas_entrenamiento.png','distribucion_train_validacion.png']:
        p = run/'graficas'/name
        require(p.exists() and p.stat().st_size>1000,f'Falta grafica: {name}')
        artifact_checks[name] = sha256(p)
    raw_max = max(int(windows[c].max()) for c in ['peak_abs_BHE','peak_abs_BHN','peak_abs_BHZ'])
    result = {'passed':True,'dataset':relative(data),'accepted_windows':len(windows),
        'discarded_windows':meta['discarded_windows'],'samples_compared_to_originals':meta['samples_verified'],
        'labels_independently_recounted':meta['labels_independently_recounted'],
        'forecast_models':checkpoints,'forecast_rows':forecast_rows,'jobs':len(jobs),
        'metrics_independently_recomputed':3*len(jobs),'max_absolute_digital_count':raw_max,
        'raw_integer_to_float32_lossless_for_this_dataset':raw_max<=2**24,
        'core_code_hashes_match':True,'real_test_still_reserved':True,'graphics_sha256':artifact_checks,
        'scope':'Una corrida inicial de desarrollo. Esta auditoria no demuestra capacidad predictiva ni ausencia de sesgo.'}
    write_json(run/'verificacion_entrega.json',result)
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    verify(parser.parse_args().run)
