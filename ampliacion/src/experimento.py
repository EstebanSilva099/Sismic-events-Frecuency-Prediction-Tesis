"""Desarrollo, congelacion y evaluacion final con procedencia y test reservado."""
from __future__ import annotations
import copy
import hashlib
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from comun import ROOT, BASE, project_path, read_json, write_json, sha256, require, now, relative
from protocolo import select_fold, select_block, spread_subset, time_ns, boundary, validate_protocol
from almacen import WaveformStore, training_statistics
from ajuste import seed_all, cpu_state, model_for, choose_device, fit_stage, predict
from informes import generate_reports

MODELS = {'ssl_transformer','supervised_transformer','lstm_reference','lstm_matched','persistence','mean'}

def merge(base, update):
    result = copy.deepcopy(base)
    for k,v in update.items():
        result[k] = merge(result[k],v) if isinstance(v,dict) and isinstance(result.get(k),dict) else copy.deepcopy(v)
    return result

def training_config(path):
    cfg = read_json(path)
    parent = cfg.pop('extends',None)
    if parent:
        require(project_path(parent) != Path(path).resolve(), 'Herencia circular de configuracion')
        cfg = merge(training_config(project_path(parent)),cfg)
    require(set(cfg['models']).issubset(MODELS) and cfg['models'], 'Modelos invalidos')
    require(len(set(cfg['models']))==len(cfg['models']), 'Modelos repetidos')
    require(cfg['seeds'] and len(set(cfg['seeds']))==len(cfg['seeds']), 'Semillas invalidas')
    require(cfg['horizons_hours'] and all(h in [1,6,24] for h in cfg['horizons_hours']), 'Horizontes invalidos')
    require(int(cfg['target_rate_hz'])==cfg['target_rate_hz'] and cfg['target_rate_hz']>0, 'Tasa de entrada invalida')
    require(cfg['bootstrap']['block_days']>=1 and cfg['bootstrap']['repetitions']>=10, 'Bootstrap invalido')
    return cfg

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()

def code_hashes():
    paths = list((BASE / 'src').glob('*.py')) + list(BASE.glob('*.py'))
    paths += [ROOT / 'transformer/src/modelo.py',ROOT / 'transformer/src/datos.py',ROOT / 'modelos_base/src/recurrentes.py']
    return {relative(p):sha256(p) for p in sorted(paths)}

def preprocessing(config, reference_stats=None):
    if reference_stats is not None:
        return {'normalization':'training_channel','source_rate_hz':40,'target_rate_hz':40,
                'mean':reference_stats[0],'scale':reference_stats[1]}
    return {'normalization':'per_window_per_channel','source_rate_hz':40,'target_rate_hz':config['target_rate_hz']}

def prediction_frame(store, ids, y, p, fold, seed, horizon, model, split):
    require(len(ids)==len(p),'Cantidad de pronosticos incompatible')
    return pd.DataFrame({'window_id':store.windows.iloc[ids].window_id.to_numpy(),
        'end_exclusive_utc':store.windows.iloc[ids].end_exclusive_utc.to_numpy(),
        'fold':fold,'seed':seed,'horizon_hours':horizon,'model':model,'split':split,
        'observed':np.asarray(y)[ids],'predicted':p})

def persistence(store, ids, horizon):
    events = pd.read_csv(store.folder / 'terremotos_filtrados.csv')
    event_ns = np.sort(time_ns(events.origin_utc))
    ends = time_ns(store.windows.iloc[ids].end_exclusive_utc)
    starts = ends - int(horizon*3600*1e9)
    intervals = sorted((boundary(q['start_utc']),boundary(q['end_exclusive_utc']))
                       for q in store.metadata['catalog_query_coverage'] if q['complete'])
    cursor = intervals[0][0]
    for a,b in intervals:
        require(a<=cursor,'Hueco en la cobertura del catalogo')
        cursor = max(cursor,b)
    require(starts.min()>=intervals[0][0] and ends.max()<=cursor,'Historia de persistencia no cubierta')
    return np.searchsorted(event_ns,ends,side='left')-np.searchsorted(event_ns,starts,side='left')

def environment(device):
    return {'python':platform.python_version(),'torch':torch.__version__,'device':str(device),
        'gpu':torch.cuda.get_device_name(0) if str(device)=='cuda' else None,
        'packages':{p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','obspy','matplotlib']}}

def run_development(config_path, run_name=None, resume=False, smoke=False, device_override=None):
    cfg = training_config(config_path)
    if device_override:
        cfg['device'] = device_override
    if smoke:
        cfg['smoke'] = True
        cfg['folds'] = [cfg['folds'][-1]]
        cfg['seeds'] = [cfg['seeds'][0]]
        for key in ['pretraining','finetuning','lstm_reference']:
            cfg[key]['epochs'] = 1 if key=='pretraining' else 2
            cfg[key]['patience'] = 2
    cfg['smoke'] = cfg.get('smoke',False)
    data_cfg = read_json(project_path(cfg['data_config']))
    validate_protocol(data_cfg)
    store = WaveformStore(project_path(cfg['dataset_dir']),verify_shards=True)
    require(store.metadata['config']==data_cfg,'La base no corresponde al protocolo solicitado')
    require(store.metadata['coverage_fraction']>=cfg['minimum_coverage_fraction'],'Cobertura de señales insuficiente para este protocolo')
    require(set(cfg['horizons_hours']).issubset(data_cfg['future_hours']),'Horizontes no presentes en la base')
    available = {f['id']:f for f in data_cfg['development_folds']}
    require(set(cfg['folds']).issubset(available),'Fold desconocido')
    device = choose_device(cfg['device'])
    seed_all(cfg['seeds'][0],cfg['threads'])
    name = run_name or ('integracion_' if smoke else 'desarrollo_')+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = project_path('transformer/resultados/ampliados/'+name)
    require(output.parent==project_path('transformer/resultados/ampliados'),'Nombre de ejecucion debe ser una carpeta simple')
    identity = {'config':cfg,'source_fingerprint':store.metadata['source_fingerprint'],
        'windows_sha256':store.metadata['window_table_sha256'],'events_sha256':store.metadata['events_sha256'],
        'code':code_hashes(),'environment':environment(device)}
    signature = digest(identity)
    if output.exists():
        require(resume,'La carpeta ya existe: usar --reanudar con el mismo nombre o elegir otro')
        require(not (output / 'congelado.json').exists(),'La ejecucion esta congelada; crear otra para seguir ajustando')
        require(read_json(output / 'procedencia.json')['signature']==signature,'Cambios de datos, codigo, entorno o configuracion impiden mezclar esta ejecucion')
    else:
        output.mkdir(parents=True)
        write_json(output / 'procedencia.json',{'signature':signature,**identity})
        write_json(output / 'configuracion_utilizada.json',cfg)
        write_json(output / 'protocolo_datos.json',data_cfg)
    (output / 'pronosticos').mkdir(exist_ok=True)
    jobs,quality = [],[]
    write_json(output / 'estado.json',{'status':'en_ejecucion','created_utc':now(),'device':str(device),'smoke':cfg['smoke'],'test_evaluated':False})
    try:
        for fold_name in cfg['folds']:
            fold = available[fold_name]
            train,val = select_fold(store.windows,data_cfg,cfg,fold)
            if smoke:
                train,val = spread_subset(train,128),spread_subset(val,48)
            part = store.windows.iloc[np.r_[train,val]][['window_id','start_utc','end_exclusive_utc','sample_index']].copy()
            part['split'] = ['train']*len(train)+['validation']*len(val)
            part.to_csv(output / f'particiones_{fold_name}.csv',index=False)
            for h in cfg['horizons_hours']:
                for split,ids in [('train',train),('validation',val)]:
                    y = store.windows.iloc[ids][f'n_{h}h'].to_numpy(float)
                    quality.append({'fold':fold_name,'split':split,'horizon_hours':h,'n':len(ids),
                        'mean':float(y.mean()),'std':float(y.std()),'minimum':int(y.min()),'maximum':int(y.max()),
                        'zero_fraction':float((y==0).mean()),'days':int(pd.to_datetime(store.windows.iloc[ids].start_utc,utc=True).dt.date.nunique())})
            pd.DataFrame(quality).to_csv(output / 'distribucion_desarrollo.csv',index=False)
            reference_stats = training_statistics(store,train) if 'lstm_reference' in cfg['models'] else None
            baseprep = preprocessing(cfg)
            print(f'{fold_name}: train={len(train)}, validacion={len(val)}, dispositivo={device}',flush=True)
            for seed in cfg['seeds']:
                seed_all(seed,cfg['threads'])
                initial = model_for('ssl_transformer',cfg)
                initial_state = cpu_state(initial)
                pretrained = initial_state
                if 'ssl_transformer' in cfg['models']:
                    jobdir = output / 'trabajos' / fold_name / f'seed_{seed}_ssl'
                    settings = {**cfg['pretraining'],'threads':cfg['threads'],'workers':cfg['workers']}
                    fit_stage(initial,store,train,None,None,baseprep,settings,jobdir,seed,device,
                              signature+'-'+fold_name+f'-{seed}-ssl','ssl',resume)
                    pretrained = cpu_state(initial)
                del initial
                for h in cfg['horizons_hours']:
                    targets = store.windows[f'n_{h}h'].to_numpy(float)
                    baseline = {'horizon_hours':h,'training_mean':float(targets[train].mean()),
                        'history':'[t-h,t)','future':'[t,t+h)','catalog':'retrospective_origin_time'}
                    baseline_path = output / 'trabajos' / fold_name / f'baseline_h{h}.json'
                    write_json(baseline_path,baseline)
                    for name in cfg['models']:
                        job_id = f'seed_{seed}_h{h}_{name}'
                        jobdir = output / 'trabajos' / fold_name / job_id
                        prediction_path = output / 'pronosticos' / f'{fold_name}_{job_id}.csv'
                        if name in ['mean','persistence']:
                            p = np.full(len(val),baseline['training_mean']) if name=='mean' else persistence(store,val,h)
                            prediction_frame(store,val,targets,p,fold_name,seed,h,name,'validation').to_csv(prediction_path,index=False)
                            jobs.append({'fold':fold_name,'seed':seed,'horizon_hours':h,'model':name,
                                         'baseline':relative(baseline_path),'baseline_sha256':sha256(baseline_path)})
                            continue
                        jobdir.mkdir(parents=True,exist_ok=True)
                        done = jobdir / 'completado.json'
                        checkpoint_path = jobdir / 'pronostico.pt'
                        if resume and done.exists():
                            completed = read_json(done)
                            require(completed['signature']==signature and sha256(checkpoint_path)==completed['checkpoint_sha256'], 'Checkpoint completado alterado')
                            require(prediction_path.exists() and sha256(prediction_path)==completed['predictions_sha256'], 'Pronosticos completados alterados')
                            jobs.append(completed['job'])
                            print(f'  Reutilizado {job_id}',flush=True)
                            continue
                        seed_all(seed,cfg['threads'])
                        model = model_for(name,cfg)
                        if name in ['ssl_transformer','supervised_transformer']:
                            model.load_state_dict(pretrained if name=='ssl_transformer' else initial_state)
                        prep = preprocessing(cfg,reference_stats) if name=='lstm_reference' else baseprep
                        settings = {**cfg['lstm_reference' if name=='lstm_reference' else 'finetuning'],
                                    'threads':cfg['threads'],'workers':cfg['workers']}
                        print(f'  Entrenando {fold_name}/{job_id}',flush=True)
                        history,best = fit_stage(model,store,train,val,targets,prep,settings,jobdir,seed,device,
                                                signature+'-'+fold_name+'-'+job_id,'counts',resume)
                        p = predict(model,store,val,prep,settings,device)
                        checkpoint = {'format_version':2,'kind':name,'state_dict':cpu_state(model),'model_config':cfg['model'],
                            'lstm_hidden_size':cfg['lstm_hidden_size'],'target_rate_hz':cfg['target_rate_hz'],
                            'preprocessing':prep,'channels':data_cfg['channels'],'horizon_hours':h,
                            'fold':fold_name,'seed':seed,'best_epoch':best,'run_signature':signature}
                        torch.save(checkpoint,checkpoint_path)
                        loaded = torch.load(checkpoint_path,map_location='cpu',weights_only=True)
                        reload_model = model_for(name,cfg).to(device)
                        reload_model.load_state_dict(loaded['state_dict'])
                        # Misma forma de lote: cuDNN puede cambiar el orden de
                        # acumulacion si se comparan tres ejemplos con un lote de 32.
                        reload_n = min(settings['batch_size'],len(val))
                        np.testing.assert_allclose(predict(reload_model,store,val[:reload_n],prep,settings,device),
                                                   p[:reload_n],rtol=1e-5,atol=1e-6)
                        prediction_frame(store,val,targets,p,fold_name,seed,h,name,'validation').to_csv(prediction_path,index=False)
                        job = {'fold':fold_name,'seed':seed,'horizon_hours':h,'model':name,
                               'checkpoint':relative(checkpoint_path),'checkpoint_sha256':sha256(checkpoint_path),
                               'best_epoch':best,'selection_metric':settings['selection_metric']}
                        write_json(done,{'signature':signature,'checkpoint_sha256':job['checkpoint_sha256'],
                            'predictions_sha256':sha256(prediction_path),'reload_verified':True,'job':job})
                        jobs.append(job)
                        write_json(output / 'trabajos.json',jobs)
                        del model,reload_model
                write_json(output / 'trabajos.json',jobs)
        generate_reports(output,cfg)
        write_json(output / 'estado.json',{'status':'completado','finished_utc':now(),'device':str(device),
            'smoke':cfg['smoke'],'test_evaluated':False,'forecast_models':sum('checkpoint' in j for j in jobs)})
    except BaseException as exc:
        write_json(output / 'estado.json',{'status':'interrumpido' if isinstance(exc,KeyboardInterrupt) else 'fallido',
            'error':str(exc),'updated_utc':now(),'test_evaluated':False})
        raise
    print(f'Resultados de desarrollo: {output}',flush=True)
    return output

def freeze_run(output):
    output = Path(output).resolve()
    require(output.is_relative_to(project_path('transformer/resultados/ampliados')),'Ejecucion fuera del proyecto')
    state = read_json(output / 'estado.json')
    cfg = read_json(output / 'configuracion_utilizada.json')
    require(state['status']=='completado' and not cfg.get('smoke'),'Solo se congela una ejecucion completa, no una prueba tecnica')
    protocol = read_json(output / 'protocolo_datos.json')
    final_fold = protocol['development_folds'][-1]['id']
    require(final_fold in cfg['folds'],'La ejecucion debe contener el ultimo fold de desarrollo')
    jobs = [j for j in read_json(output / 'trabajos.json') if j['fold']==final_fold]
    require(len(jobs)==len(cfg['seeds'])*len(cfg['horizons_hours'])*len(cfg['models']),'Faltan trabajos del ultimo fold')
    for job in jobs:
        key = 'checkpoint' if 'checkpoint' in job else 'baseline'
        require(sha256(project_path(job[key]))==job[key+'_sha256'],'Artefacto de modelo alterado')
    value = {'created_utc':now(),'run_signature':read_json(output / 'procedencia.json')['signature'],
        'config_sha256':sha256(output / 'configuracion_utilizada.json'),
        'protocol_sha256':sha256(output / 'protocolo_datos.json'),'jobs':jobs,'final_test':protocol['final_test']}
    if set(cfg['models']) == {'ssl_transformer','lstm_matched'}:
        test_config = BASE / 'configuracion/datos_test_202501.json'
        value['independent_test'] = read_json(test_config)['final_test']
        value['independent_test_config_sha256'] = sha256(test_config)
    lock = output / 'congelado.json'
    require(not lock.exists(),'La ejecucion ya esta congelada')
    write_json(lock,value)
    print('Ejecucion congelada. Use paper/inferir_2025.py --run para evaluar los modelos fijados.',flush=True)

def evaluate_test(output, device_override=None):
    output = Path(output).resolve()
    require(output.is_relative_to(project_path('transformer/resultados/ampliados')),'Ejecucion fuera del proyecto')
    lock_path = output / 'congelado.json'
    frozen = read_json(lock_path)
    cfg = read_json(output / 'configuracion_utilizada.json')
    require(sha256(output / 'configuracion_utilizada.json')==frozen['config_sha256'],'Configuracion cambiada despues de congelar')
    require(sha256(output / 'protocolo_datos.json')==frozen['protocol_sha256'],'Protocolo cambiado despues de congelar')
    require(code_hashes()==read_json(output / 'procedencia.json')['code'],'Codigo cambiado despues del desarrollo')
    store = WaveformStore(project_path(cfg['dataset_dir']),verify_shards=True)
    require(store.metadata['source_fingerprint']==read_json(output / 'procedencia.json')['source_fingerprint'],'Base cambiada despues del desarrollo')
    require(store.metadata['window_table_sha256']==read_json(output / 'procedencia.json')['windows_sha256'],'Ventanas cambiadas')
    device = choose_device(device_override or cfg['device'])
    for job in frozen['jobs']:
        key = 'checkpoint' if 'checkpoint' in job else 'baseline'
        require(sha256(project_path(job[key]))==job[key+'_sha256'],'Modelo congelado alterado')
    used = store.folder / 'test_utilizado.json'
    claim = {'run':relative(output),'freeze_sha256':sha256(lock_path),'test':frozen['final_test']}
    if used.exists():
        previous = read_json(used)
        require(all(previous[k]==claim[k] for k in claim), 'Este test ya fue consultado por otra ejecucion; reservar nuevas fechas')
    else:
        write_json(used,{**claim,'first_access_utc':now(),'status':'en_evaluacion'})
    destination = output / 'test_final'
    if (destination / 'estado.json').exists() and read_json(destination / 'estado.json')['status']=='completado':
        print(f'Evaluacion ya existente, sin repetir seleccion: {destination}',flush=True)
        return destination
    (destination / 'pronosticos').mkdir(parents=True,exist_ok=True)
    ids = select_block(store.windows,frozen['final_test']['start'],frozen['final_test']['end'],
                       max(cfg['horizons_hours']),cfg['evaluation_stride_minutes'],cfg.get('exclude_flat_windows',True))
    require(len(ids)>0,'Test vacio despues de purga')
    for job in frozen['jobs']:
        h,name = job['horizon_hours'],job['model']
        targets = store.windows[f'n_{h}h'].to_numpy(float)
        if 'checkpoint' in job:
            checkpoint = torch.load(project_path(job['checkpoint']),map_location='cpu',weights_only=True)
            model = model_for(name,cfg).to(device)
            model.load_state_dict(checkpoint['state_dict'])
            p = predict(model,store,ids,checkpoint['preprocessing'],{**cfg['finetuning'],'workers':cfg['workers']},device)
        else:
            base = read_json(project_path(job['baseline']))
            p = persistence(store,ids,h) if name=='persistence' else np.full(len(ids),base['training_mean'])
        file = destination / 'pronosticos' / f"{job['fold']}_{job['seed']}_h{h}_{name}.csv"
        prediction_frame(store,ids,targets,p,job['fold'],job['seed'],h,name,'test').to_csv(file,index=False)
        print(f'Test: {name}, {h} h, semilla {job["seed"]}',flush=True)
    generate_reports(destination,cfg,final=True)
    write_json(destination / 'estado.json',{'status':'completado','finished_utc':now(),'n_test_origins':len(ids),
        'freeze_sha256':sha256(lock_path),'model_selection_on_test':False,'environment':environment(device)})
    write_json(used,{**claim,'status':'completado','finished_utc':now()})
    return destination
