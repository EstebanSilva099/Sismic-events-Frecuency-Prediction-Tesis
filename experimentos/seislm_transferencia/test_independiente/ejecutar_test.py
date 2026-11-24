"""Evalua una vez el nuevo mes, o verifica primero la inferencia en datos antiguos."""
import argparse
import hashlib
import sys
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import entorno
from entorno import ROOT,versions
import numpy as np
import pandas as pd
import torch
from comun import read_json,write_json,sha256,project_path,relative,require,now
from protocolo import select_block,time_ns,boundary
from almacen import WaveformStore
from extraccion import encoded_grid,seed_all,digest
from inferir_fijo import transfer,reference,frame
from registrar_test import OUT,register


def verify_on_development():
    register();record=read_json(OUT/'registro_previo.json')
    store=WaveformStore(ROOT/'datos/procesados/CI_GSC_2019Q1',verify_shards=True)
    source=ROOT/'transformer/resultados/transferencia_seislm/transferencia_v1'
    parts=pd.read_csv(source/'particiones_marzo_inicial.csv')
    names=parts[parts.split=='validation'].window_id.iloc[:32]
    ids=store.windows.set_index('window_id').loc[names].sample_index.to_numpy(int)
    maximum=0.;checked=0
    for job in record['checkpoints']:
        if job['model'].startswith('historia_1h__'):
            folder=source.parent/'.cache_encoder'/job['encoder_cache_key']
            meta=read_json(folder/'completado.json')
            require(sha256(folder/'embeddings.npy')==meta['sha256'],'Cache de desarrollo alterada')
            grid=np.asarray(meta['identity']['ids'],dtype=int)
            p=transfer(job,store,ids,np.load(folder/'embeddings.npy',allow_pickle=False),grid,'cuda')
            saved=pd.read_csv(source/'pronosticos'/f'marzo_inicial_{job["seed"]}_{job["model"]}.csv')
            expected=np.column_stack([saved[saved.horizon_hours==h].set_index('window_id').loc[names].predicted.to_numpy() for h in [1,6,24]])
        else:
            from ajuste import seed_all as reference_seed
            reference_seed(job['seed'],1)
            p=reference(job,store,ids,'cuda')
            h=job['horizon_hours']
            path=ROOT/'transformer/resultados/ampliados/comparacion_completa/pronosticos'/f'marzo_inicial_seed_{job["seed"]}_h{h}_{job["model"]}.csv'
            expected=pd.read_csv(path).set_index('window_id').loc[names].predicted.to_numpy()
        delta=float(np.max(np.abs(p-expected)));maximum=max(maximum,delta)
        np.testing.assert_allclose(p,expected,rtol=1e-5,atol=1e-5)
        checked+=int(p.size)
    write_json(OUT/'integracion_inferencia.json',{'passed':True,'old_development_predictions_checked':checked,
        'checkpoints':len(record['checkpoints']),'max_absolute_difference':maximum,
        'new_test_accessed':False,'new_model_fitting':False})
    print(f'Inferencia verificada en {checked} pronosticos antiguos; error maximo={maximum:.3g}. Test nuevo sin abrir.',flush=True)


def execution_sources():
    files=[HERE/'inferir_fijo.py',HERE/'ejecutar_test.py',HERE/'registrar_test.py']
    files+=list(HERE.parent.glob('*.py'))+list((HERE.parent/'.official/seisLM').rglob('*.py'))
    files+=list((ROOT/'ampliacion/src').glob('*.py'))
    files+=[ROOT/'transformer/src/modelo.py',ROOT/'transformer/src/datos.py',ROOT/'modelos_base/src/recurrentes.py']
    files += [HERE.parent/'configuracion.json',HERE.parent/'artefactos/seislm-base/config.json',
        HERE.parent/'artefactos/seislm-base/preprocessing.json',HERE.parent/'artefactos/seislm-base/model.safetensors',
        OUT/'auditoria_solapamiento.json']
    return {relative(p):sha256(p) for p in sorted(set(files))}


def run(resume):
    register();record=read_json(OUT/'registro_previo.json')
    require(read_json(OUT/'integracion_inferencia.json')['passed'],'Verificar antes la inferencia en desarrollo')
    overlap=read_json(OUT/'auditoria_solapamiento.json')
    require(overlap['new_test_temporal_overlap_excluded_by_documentary_chain'],
            'No se cerro la procedencia temporal del nuevo test')
    trained=read_json(ROOT/'transformer/resultados/transferencia_seislm/transferencia_v1/procedencia.json')
    for entry in trained['official']['bundle']:
        require(sha256(HERE.parent/'artefactos/seislm-base'/entry['file'])==entry['sha256'],
                'El bundle actual difiere del utilizado en desarrollo')
    require(read_json(OUT/'adquisicion_completada.json')['test_predictions_generated'] is False,'Adquisicion invalida')
    cfg=read_json(HERE/'datos_test_202501.json')
    store=WaveformStore(project_path(cfg['dataset_dir']),verify_shards=True)
    ids=select_block(store.windows,cfg['final_test']['start'],cfg['final_test']['end'],24,10,True)
    require(len(ids)>0,'Mes de test sin origenes utilizables')
    expected=(boundary(cfg['final_test']['end'])-boundary(cfg['final_test']['start']))//(600*10**9)-144
    coverage=len(ids)/int(expected)
    require(coverage>=.9,f'Cobertura insuficiente para test completo: {coverage:.3f}; no elegir otro mes segun resultados')
    ends=time_ns(store.windows.end_exclusive_utc);starts=time_ns(store.windows.start_utc)
    grid=np.flatnonzero((starts%(300*10**9)==0)&(ends>=ends[ids[0]]-3600*10**9)&
        (ends<=ends[ids[-1]])&(~store.windows.quality_flat.to_numpy(bool)))
    require(set(ids).issubset(set(grid)),'La malla no contiene todos los origenes actuales')
    require(ends[grid].max()<=ends[ids[-1]],'Extraccion posterior al ultimo origen')
    for h in [1,6,24]:require(store.windows.iloc[ids][f'valid_{h}h'].eq(True).all(),'Objetivos sin cobertura')
    identity={'registration_sha256':sha256(OUT/'registro_previo.json'),'sources':execution_sources(),
        'windows':store.metadata['window_table_sha256'],'events':store.metadata['events_sha256'],
        'dataset_sha256':sha256(store.folder/'dataset.json'),'versions':versions(),
        'ids':ids.tolist(),'grid_ids':grid.tolist(),'expected_origins':int(expected),'coverage_fraction':coverage,
        'old_test_marker':sha256(ROOT/'datos/procesados/CI_GSC_2019Q1/test_utilizado.json')}
    signature=digest(identity)
    lock=OUT/'congelacion_ejecucion.json'
    if lock.exists():require(resume and read_json(lock)['signature']==signature,'Ejecucion existente o fuentes distintas; no repetir seleccion')
    else:write_json(lock,{'signature':signature,**identity})
    marker=store.folder/'test_utilizado.json'
    claim={'evaluation':relative(OUT),'signature':signature,'period':cfg['final_test']}
    if marker.exists():
        previous=read_json(marker)
        require(all(previous[k]==v for k,v in claim.items()),'Este mes ya fue usado por otra seleccion')
    else:write_json(marker,{**claim,'status':'en_evaluacion','first_access_utc':now()})
    write_json(OUT/'estado.json',{'status':'en_evaluacion','updated_utc':now(),'origins':len(ids),
        'coverage_fraction':coverage,'new_training':False,'model_selection_on_test':False})
    store.windows.iloc[ids].to_csv(OUT/'origenes_test.csv',index=False)
    (OUT/'pronosticos').mkdir(exist_ok=True)
    jobs=read_json(OUT/'tareas.json') if (OUT/'tareas.json').exists() else []
    def save(name,seed,output):
        p=OUT/'pronosticos'/f'{name}_seed_{seed}.csv'
        existing=[j for j in jobs if j['name']==name and j['seed']==seed]
        if existing:
            require(sha256(p)==existing[0]['sha256'],'Pronostico existente alterado')
            return
        output.to_csv(p,index=False)
        jobs.append({'name':name,'seed':seed,'path':relative(p),'sha256':sha256(p),'rows':len(output)})
        write_json(OUT/'tareas.json',jobs)
    def exists(name,seed):return any(j['name']==name and j['seed']==seed for j in jobs)
    features={}
    devcfg=read_json(HERE.parent/'configuracion.json')
    try:
        for job in record['checkpoints']:
            if not job['model'].startswith('historia_1h__'):continue
            if exists(job['model'],job['seed']):continue
            key=(job['arm'],0 if job['arm']=='pretrained' else job['seed'])
            if key not in features:
                values,cache_key=encoded_grid(store,grid,job['arm'],job['seed'],devcfg,OUT.parent/'.cache_encoder')
                features[key]=values
                write_json(OUT/f'encoder_{key[0]}_{key[1]}.json',{'cache_key':cache_key,'arm':key[0],'seed':key[1]})
            p=transfer(job,store,ids,features[key],grid,'cuda')
            save(job['model'],job['seed'],frame(store,ids,p,job['seed'],job['model']))
            print(f'Test sin ajuste: {job["model"]}, semilla {job["seed"]}',flush=True)
        from ajuste import seed_all as reference_seed
        for job in record['checkpoints']:
            if job['model'].startswith('historia_1h__'):continue
            seed=job['seed']+10;name=job['model']+f'_h{job["horizon_hours"]}'
            if exists(name,seed):continue
            reference_seed(job['seed'],1)
            p=reference(job,store,ids,'cuda')
            save(name,seed,frame(store,ids,p,seed,job['model'],(job['horizon_hours'],),job['seed']))
            print(f'Test referencia: {job["model"]}, {job["horizon_hours"]}h, semilla {job["seed"]}',flush=True)
        from experimento import persistence
        for seed in [20261119,20261120,20261121]:
            for name,values in [('same_train_mean',record['training_means']),('same_train_median',record['training_medians']),('persistence',None)]:
                if exists(name,seed):continue
                p=np.column_stack([persistence(store,ids,h) for h in [1,6,24]]) if values is None else np.tile(values,(len(ids),1))
                save(name,seed,frame(store,ids,p,seed,name))
        require(len(jobs)==51,'Numero de tareas inesperado')
        require(identity['sources']==execution_sources(),'Codigo de inferencia cambio durante ejecucion')
        register()
        write_json(OUT/'estado.json',{'status':'pronosticos_completados','finished_utc':now(),'origins':len(ids),
            'prediction_rows':sum(j['rows'] for j in jobs),'coverage_fraction':coverage,
            'model_selection_on_test':False,'new_training':False,'signature':signature})
        write_json(marker,{**claim,'status':'pronosticos_completados','finished_utc':now()})
        print('Todos los pronosticos independientes guardados; falta auditoria de etiquetas y metricas.',flush=True)
    except BaseException as exc:
        write_json(OUT/'estado.json',{'status':'interrumpido','error':type(exc).__name__+': '+str(exc),
            'updated_utc':now(),'signature':signature,'model_selection_on_test':False})
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verificar',action='store_true');parser.add_argument('--reanudar',action='store_true')
    args=parser.parse_args()
    require(torch.cuda.is_available(),'Se requiere la misma GPU para preservar el contrato de inferencia')
    torch.cuda.set_per_process_memory_fraction(.55);seed_all(20261119,1)
    verify_on_development() if args.verificar else run(args.reanudar)
