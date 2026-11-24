"""Extraccion congelada, entrenamiento conjunto y comparaciones pareadas."""
from __future__ import annotations
import copy
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from comun import ROOT, read_json, write_json, require, project_path, relative, sha256, now
from protocolo import select_fold, time_ns, boundary, validate_protocol, spread_subset
from almacen import WaveformStore, make_loader
from ajuste import seed_all, cpu_state, choose_device
from experimento import code_hashes, prediction_frame, preprocessing, digest, environment
from evaluacion import metric_tables, paired_block_comparison
from datos_contexto import causal_context, TrainScaler, HOUR
from modelo_contextual import ContextCountModel, balanced_poisson
from modelo import ModelConfig, SeismicCountTransformer

HERE = Path(__file__).resolve().parent
KINDS = ['catalog_mlp','catalog_transformer','waveform_ssl','fusion_random','fusion_ssl']

def source_hashes():
    return {**code_hashes(), **{relative(p): sha256(p) for p in sorted(HERE.glob('*.py'))}}

def selected_ids(store, protocol, cfg, fold):
    train, val = select_fold(store.windows, protocol, cfg, fold)
    # Historia de señales de un dia completo, sin inventar valores antes del archivo.
    train = train[time_ns(store.windows.iloc[train].end_exclusive_utc) > boundary(fold['train_start'])+24*HOUR]
    require(len(train)>0 and len(val)>0, 'Particion contextual vacia')
    return train, val

def predict_arrays(model, context, embedding, batch_size):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(context[i:i+batch_size],embedding[i:i+batch_size])
                          for i in range(0,len(context),batch_size)]).cpu().numpy()

def frozen_embeddings(store, ids, ref, fold, seed, cfg, destination, device, random=False):
    """Solo waveform train/validation; el encoder nunca se ajusta con esas etiquetas."""
    refcfg = read_json(ref/'configuracion_utilizada.json')
    checkpoint = ref/'trabajos'/fold/f'seed_{seed}_ssl/mejor.pt'
    require(checkpoint.is_file(), 'Falta preentrenamiento del mismo fold y semilla')
    source = 'random_initialization' if random else sha256(checkpoint)
    signature = digest({'ids':ids.tolist(),'source':source,'seed':seed,'model':refcfg['model'],
                        'window_hash':store.metadata['window_table_sha256'],'device':str(device),
                        'torch':str(torch.__version__), 'code':source_hashes()})
    name = f'{fold}_{seed}_'+('random' if random else 'ssl')
    path = destination/(name+'.npy')
    meta = destination/(name+'.json')
    if path.exists():
        value = read_json(meta)
        require(value['signature']==signature and value['sha256']==sha256(path), 'Cache de representaciones alterada')
        result = np.load(path, allow_pickle=False)
        require(result.shape==(len(ids),64), 'Representaciones incompatibles')
        return result
    seed_all(seed,cfg['threads'])
    model = SeismicCountTransformer(ModelConfig(**refcfg['model']))
    if not random:
        model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['model'])
    model.to(device).eval().requires_grad_(False)
    loader = make_loader(store,ids,None,preprocessing(refcfg),cfg['extraction_batch_size'],device=device)
    arrays = []
    started = time.perf_counter()
    with torch.no_grad():
        for j,(x,_) in enumerate(loader):
            x = x.to(device)
            arrays.append(model.contextualize(model.features(x)).mean(1).cpu().numpy())
            if j%100==0:
                print(f'  Representaciones {name}: {j+1}/{len(loader)} lotes',flush=True)
    result = np.concatenate(arrays).astype(np.float32)
    require(result.shape==(len(ids),64) and np.isfinite(result).all(),'Representaciones invalidas')
    destination.mkdir(parents=True,exist_ok=True)
    np.save(path,result,allow_pickle=False)
    write_json(meta,{'signature':signature,'sha256':sha256(path),'seconds':time.perf_counter()-started,
        'encoder_frozen':True,'source':source,'source_checkpoint':relative(checkpoint) if not random else None})
    del model
    return result

def fit(kind, context, embedding, targets, ntrain, cfg, seed, device, folder, signature, resume):
    folder.mkdir(parents=True,exist_ok=True)
    scaler = TrainScaler().fit(context[:ntrain],embedding[:ntrain])
    cx, emb = scaler.transform(context,embedding)
    means = targets[:ntrain].mean(axis=0).astype(np.float32)
    seed_all(seed,cfg['threads'])
    model = ContextCountModel(cfg,kind,means).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    x,e,y = [torch.as_tensor(v,dtype=torch.float32,device=device) for v in [cx,emb,targets]]
    scale = torch.as_tensor(means,device=device)
    best, stale, start, history, best_epoch = float('inf'),0,1,[],None
    last = folder/'ultimo.pt'
    if resume and last.is_file():
        saved = torch.load(last,map_location=device,weights_only=True)
        require(saved['signature']==signature,'Checkpoint de otro experimento')
        model.load_state_dict(saved['state_dict'])
        optimizer.load_state_dict(saved['optimizer'])
        best,stale,start,history,best_epoch = saved['best'],saved['stale'],saved['epoch']+1,saved['history'],saved['best_epoch']
    for epoch in range(start,cfg['epochs']+1):
        if stale>=cfg['patience']:
            break
        seed_all(seed+epoch,cfg['threads'])
        order = torch.randperm(ntrain,device=device)
        model.train()
        total, started = 0.,time.perf_counter()
        for ids in order.split(cfg['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            p = model(x[ids],e[ids])
            loss = balanced_poisson(p,y[ids],scale)
            require(torch.isfinite(loss).item(),'Perdida contextual no finita')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'],error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach())*len(ids)
        p = predict_arrays(model,x[ntrain:],e[ntrain:],cfg['batch_size'])
        mae = np.abs(p-targets[ntrain:]).mean(axis=0)
        score = float((mae/np.maximum(means,.1)).mean())
        row = {'epoch':epoch,'train_loss':total/ntrain,'selection_score':score,
               'validation_mae':mae.tolist(),'seconds':time.perf_counter()-started}
        history.append(row)
        if score<best-cfg['min_delta']:
            best,stale,best_epoch = score,0,epoch
            torch.save({'state_dict':cpu_state(model),'epoch':epoch,'signature':signature},folder/'mejor.pt')
        else:
            stale += 1
        torch.save({'state_dict':cpu_state(model),'optimizer':optimizer.state_dict(),'epoch':epoch,
            'signature':signature,'history':history,'best':best,'stale':stale,'best_epoch':best_epoch},last)
        write_json(folder/'historia.json',history)
        write_json(folder/'progreso.json',{'kind':kind,'epoch':epoch,'best_epoch':best_epoch,'last':row,'updated_utc':now()})
        print(f'  {kind} {epoch}/{cfg["epochs"]}: MAE={np.round(mae,4)} score={score:.4f} ({row["seconds"]:.1f}s)',flush=True)
    model.load_state_dict(torch.load(folder/'mejor.pt',map_location=device,weights_only=True)['state_dict'])
    predicted = predict_arrays(model,x[ntrain:],e[ntrain:],cfg['batch_size'])
    checkpoint = {'format':'contextual_v1','kind':kind,'state_dict':cpu_state(model),'config':cfg,
        'training_means':means.tolist(),'scaler':scaler.to_dict(),'signature':signature,
        'best_epoch':best_epoch,'frozen_waveform_encoder':True}
    torch.save(checkpoint,folder/'pronostico.pt')
    reloaded = torch.load(folder/'pronostico.pt',map_location='cpu',weights_only=True)
    other = ContextCountModel(cfg,kind,reloaded['training_means']).to(device)
    other.load_state_dict(reloaded['state_dict'])
    np.testing.assert_allclose(predict_arrays(other,x[ntrain:],e[ntrain:],cfg['batch_size']),predicted,rtol=1e-5,atol=1e-6)
    require(np.isfinite(predicted).all() and (predicted>0).all() and (np.diff(predicted,axis=1)>=0).all(),
            'Conteos invalidos o no monotonos')
    return predicted, best_epoch, len(history)

def diagnose(ref, output):
    metrics = pd.read_csv(ref/'metricas.csv')
    metrics = metrics[metrics.subset=='todas'].copy()
    metrics['prediction_to_observed_std_ratio'] = metrics.predicted_std/metrics.observed_std
    metrics.to_csv(output/'diagnostico_referencia.csv',index=False)
    ratio = metrics.groupby(['model','horizon_hours']).prediction_to_observed_std_ratio.mean()
    lines = ['# Diagnostico anterior a la mejora', '',
        'Datos de validacion ya inspeccionados. No se consulta el test. Una baja dispersion de pronosticos ',
        'es compatible con predicciones cercanas a una constante; no demuestra por si sola un defecto de codigo.', '',
        '| Modelo | Horizonte | DE pronostico / DE observado, promedio de corridas |', '|---|---:|---:|']
    for (m,h),v in ratio.items():
        lines.append(f'| {m} | {h} h | {v:.4f} |')
    lines += ['', 'El diseno anterior elimina la escala de amplitud mediante normalizacion local y solo observa 60 s.',
        'La mejora propuesta conserva contexto horario y amplitud; no implica que tales variables anticipen terremotos.',
        'La perdida contrastiva del encoder anterior disminuye: su falta de ventaja en conteos no prueba que SSL no haya aprendido.',
        'No se corrigen ni sustituyen las metricas de la corrida original.']
    (output/'DIAGNOSTICO.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def reports(output, cfg):
    frames = [pd.read_csv(p) for p in sorted((output/'pronosticos').glob('*.csv'))]
    predictions = pd.concat(frames,ignore_index=True)
    metric,daily,activity = metric_tables(predictions)
    for name,table in [('metricas',metric),('metricas_por_dia',daily),('metricas_por_actividad',activity)]:
        table.to_csv(output/(name+'.csv'),index=False)
    summary = metric[metric.subset=='todas'].groupby(['horizon_hours','model']).agg(
        mae=('mae','mean'),mae_sd=('mae','std'),rmse=('rmse','mean'),bias=('bias','mean'),
        poisson_deviance=('poisson_deviance','mean'),runs=('mae','size')).reset_index()
    summary.to_csv(output/'resumen_modelos.csv',index=False)
    comparisons = []
    for candidate in ['waveform_ssl','fusion_ssl']:
        for reference in sorted(set(predictions.model)-{candidate}):
            pair = predictions[predictions.model.isin([candidate,reference])].copy()
            pair['model'] = pair.model.map({candidate:'ssl_transformer',reference:'supervised_transformer'})
            c = paired_block_comparison(pair,**cfg['bootstrap'])
            if len(c):
                c['candidate'],c['reference'] = candidate,reference
                comparisons.append(c)
    if comparisons:
        pd.concat(comparisons,ignore_index=True).to_csv(output/'comparaciones_pareadas.csv',index=False)
    lines = ['# Contexto temporal: resultados de desarrollo', '',
        '**Prueba tecnica: no usar para conclusiones.**' if cfg.get('smoke') else
        'Comparacion exploratoria sobre validacion conocida. El test final sigue reservado.', '',
        '| Horizonte | Modelo | MAE | DE entre corridas | RMSE | Sesgo | Corridas |', '|---|---|---:|---:|---:|---:|---:|']
    for _,r in summary.iterrows():
        lines.append(f'| {r.horizon_hours} h | {r.model} | {r.mae:.4f} | {r.mae_sd:.4f} | {r.rmse:.4f} | {r.bias:.4f} | {r.runs} |')
    lines += ['', '## Interpretacion que permite el diseno', '',
        '- waveform_ssl conserva el problema de entrada solo con senales: contexto de amplitud de 24 h y embedding SSL de 60 s.',
        '- fusion_ssl y fusion_random reciben ademas el catalogo pasado. No atribuir su mejora frente al modelo anterior exclusivamente a SSL.',
        '- fusion_random conserva congelado el encoder aleatorio; no es un Transformer completo entrenado sin SSL. supervised_transformer sigue siendo esa referencia original.',
        '- catalog_mlp y catalog_transformer permiten comprobar si basta con la historia del catalogo.',
        '- Las metricas originales se importan por sus origenes exactos, sin reentrenar ni cambiar baselines.',
        '- El MAE principal se acompana de RMSE, sesgo, desviancia, dias, actividad y objetivos no solapados.',
        '- La seleccion de epoca usa MAE medio relativo a medias de entrenamiento. No se escoge la mejor semilla.',
        '- Los intervalos pareados son descriptivos de bloques de tres dias y no prueban independencia.',
        '- Encoders SSL anteriores, congelados, preentrenados solo en el train de su fold. No se usan pesos SeisLM oficiales.',
        '- Una sola estacion y tres meses; catalogo retrospectivo sin latencias de reporte. No demuestra generalizacion ni ausencia de sesgo.', '',
        '## Siguiente decision', '',
        'Comparar fusion_ssl con catalog_transformer y fusion_random antes de atribuir valor a las senales o al SSL. ',
        'Si no supera esos controles, reportar esa limitacion. El test se mantiene cerrado mientras se decide la configuracion.',
        'Una diferencia de validacion despues de seleccionar configuraciones no equivale a una mejora confirmada fuera de muestra.']
    (output/'LEER_RESULTADOS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    draw(summary,predictions,output,cfg)
    return metric, predictions

def draw(summary,predictions,output,cfg):
    import os
    os.environ.setdefault('MPLCONFIGDIR',str(output/'.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = {'catalog_mlp':'Catalogo MLP','catalog_transformer':'Catalogo Transformer',
        'waveform_ssl':'Senales + contexto SSL','fusion_random':'Fusion encoder aleatorio',
        'fusion_ssl':'Fusion SSL','ssl_transformer':'SSL original','supervised_transformer':'Sin SSL original',
        'lstm_reference':'LSTM 40 Hz','lstm_matched':'LSTM 100 Hz','persistence':'Persistencia','mean':'Media',
        'training_median':'Mediana train'}
    graphs = output/'graficas'
    graphs.mkdir(exist_ok=True)
    names = ['mean','training_median','persistence','lstm_matched','ssl_transformer',*cfg['models']]
    fig, axes = plt.subplots(1,3,figsize=(19,6))
    for ax,h in zip(axes,[1,6,24]):
        d = summary[summary.horizon_hours==h].set_index('model').reindex(names).dropna(subset=['mae'])
        ax.bar(np.arange(len(d)),d.mae,color=['#247b87' if n in cfg['models'] else '#a9b5c1' for n in d.index])
        ax.errorbar(np.arange(len(d)),d.mae,yerr=d.mae_sd.fillna(0),fmt='none',color='#303d4a',capsize=2)
        ax.set_xticks(np.arange(len(d)),[labels.get(n,n) for n in d.index],rotation=55,ha='right',fontsize=8)
        ax.set(title=f'{h} h',ylabel='MAE (terremotos)',ylim=(0,None))
        ax.grid(axis='y',alpha=.2)
    fig.suptitle('Desarrollo: referencias originales y contexto temporal\nBarras de error: DE entre folds y semillas; no intervalos de confianza')
    fig.tight_layout()
    fig.savefig(graphs/'comparacion_contexto.png',dpi=170)
    fig.savefig(graphs/'comparacion_contexto.pdf')
    plt.close(fig)
    last = predictions[(predictions.fold==cfg['folds'][-1]) & (predictions.seed==cfg['seeds'][0])]
    fig,axes = plt.subplots(3,1,figsize=(13,9),sharex=True)
    for ax,h in zip(axes,[1,6,24]):
        f = last[last.horizon_hours==h]
        actual = f[f.model==f.model.iloc[0]].sort_values('end_exclusive_utc')
        ax.plot(pd.to_datetime(actual.end_exclusive_utc),actual.observed,label='Catalogo observado',color='black',lw=1)
        for name in ['ssl_transformer','waveform_ssl','catalog_transformer','fusion_ssl']:
            a = f[f.model==name].sort_values('end_exclusive_utc')
            if len(a): ax.plot(pd.to_datetime(a.end_exclusive_utc),a.predicted,label=labels[name],lw=.8)
        ax.set(title=f'{h} h: ultimo fold, primera semilla',ylabel='Conteo',ylim=(0,None))
        ax.legend(fontsize=8,ncol=3)
    fig.tight_layout()
    fig.savefig(graphs/'pronosticos_contexto.png',dpi=160)
    plt.close(fig)

def run(config_path, run_name, override=None, smoke=False, resume=False):
    cfg = read_json(config_path)
    require(cfg['horizons_hours']==[1,6,24] and cfg['history_hours']==24,'Contrato: 24 h de contexto, horizontes 1/6/24')
    require(set(cfg['models']).issubset(KINDS),'Variante contextual desconocida')
    if override: cfg['device'] = override
    cfg['smoke'] = smoke
    if smoke:
        cfg['folds'],cfg['seeds'],cfg['epochs'],cfg['patience'] = cfg['folds'][-1:],cfg['seeds'][:1],2,2
    device = choose_device(cfg['device'])
    seed_all(cfg['seeds'][0],cfg['threads'])
    output = project_path('transformer/resultados/contextuales/'+run_name)
    require(output.parent==project_path('transformer/resultados/contextuales'),'Nombre de corrida invalido')
    ref = project_path(cfg['reference_run'])
    require(read_json(ref/'estado.json')['status']=='completado','La referencia no esta completa')
    require(read_json(ref/'procedencia.json')['code']==code_hashes(),'Codigo de la referencia modificado')
    protocol = read_json(project_path(cfg['data_config']))
    validate_protocol(protocol)
    store = WaveformStore(project_path(cfg['dataset_dir']))
    used = store.folder/'test_utilizado.json'
    require(not used.exists(),'El test ya fue examinado; reservar otro antes de continuar desarrollo')
    identity = {'config':cfg,'code':source_hashes(),'windows':store.metadata['window_table_sha256'],
        'events':store.metadata['events_sha256'],'reference_signature':read_json(ref/'procedencia.json')['signature'],
        'environment':environment(device)}
    signature = digest(identity)
    if output.exists():
        require(resume,'La carpeta existe: usar --reanudar o un nombre nuevo')
        require(read_json(output/'procedencia.json')['signature']==signature,'Cambios de codigo/configuracion/entorno; crear otra corrida')
    else:
        output.mkdir(parents=True)
        write_json(output/'procedencia.json',{'signature':signature,**identity})
        write_json(output/'configuracion_utilizada.json',cfg)
        write_json(output/'protocolo_datos.json',protocol)
    (output/'pronosticos').mkdir(exist_ok=True)
    write_json(output/'estado.json',{'status':'en_ejecucion','test_evaluated':False,'started_utc':now(),'smoke':smoke})
    diagnose(ref,output)
    # Limita fisicamente las tablas utilizadas para contexto al periodo de desarrollo.
    cutoff = boundary(protocol['final_test']['start'])
    columns = ['end_exclusive_utc']+[f'{m}_{c}' for m in ['std','peak_abs'] for c in ['BHE','BHN','BHZ']]
    history_windows = store.windows.loc[time_ns(store.windows.end_exclusive_utc)<cutoff,columns].copy()
    events = pd.read_csv(store.folder/'terremotos_filtrados.csv',usecols=['origin_utc'])
    events = events.loc[time_ns(events.origin_utc)<cutoff].copy()
    jobs = []
    try:
        for fold_name in cfg['folds']:
            fold = next(f for f in protocol['development_folds'] if f['id']==fold_name)
            train,val = selected_ids(store,protocol,cfg,fold)
            if smoke: train,val = spread_subset(train,128),spread_subset(val,48)
            ids = np.r_[train,val]
            origins = time_ns(store.windows.iloc[ids].end_exclusive_utc)
            require((origins<cutoff).all(),'Origen fuera del desarrollo')
            context = causal_context(history_windows,events,origins,24)
            targets = store.windows.iloc[ids][['n_1h','n_6h','n_24h']].to_numpy(np.float32)
            part = store.windows.iloc[ids][['window_id','start_utc','end_exclusive_utc','sample_index']].copy()
            part['split'] = ['train']*len(train)+['validation']*len(val)
            part.to_csv(output/f'particiones_{fold_name}.csv',index=False)
            print(f'{fold_name}: train={len(train)}, validation={len(val)}, device={device}',flush=True)
            for seed in cfg['seeds']:
                embeddings = {}
                for kind in cfg['models']:
                    folder = output/'trabajos'/fold_name/f'seed_{seed}_{kind}'
                    predpath = output/'pronosticos'/f'{fold_name}_{seed}_{kind}.csv'
                    done = folder/'completado.json'
                    if resume and done.is_file():
                        d = read_json(done)
                        require(d['signature']==signature and d['checkpoint_sha256']==sha256(folder/'pronostico.pt')
                            and d['predictions_sha256']==sha256(predpath),'Trabajo completado alterado')
                        jobs.append(d)
                        print(f'  Reutilizado {fold_name}/{seed}/{kind}',flush=True)
                        continue
                    if kind in ['waveform_ssl','fusion_random','fusion_ssl']:
                        key = 'random' if kind=='fusion_random' else 'ssl'
                        if key not in embeddings:
                            embeddings[key] = frozen_embeddings(store,ids,ref,fold_name,seed,cfg,output/'cache',device,key=='random')
                        emb = embeddings[key]
                    else:
                        emb = np.zeros((len(ids),64),dtype=np.float32)
                    p,best,epochs = fit(kind,context,emb,targets,len(train),cfg,seed,device,folder,
                                       signature+f'-{fold_name}-{seed}-{kind}',resume)
                    frames = [prediction_frame(store,val,store.windows[f'n_{h}h'].to_numpy(float),p[:,j],
                        fold_name,seed,h,kind,'validation') for j,h in enumerate([1,6,24])]
                    pd.concat(frames,ignore_index=True).to_csv(predpath,index=False)
                    d = {'fold':fold_name,'seed':seed,'model':kind,'best_epoch':best,'epochs':epochs,
                        'signature':signature,'checkpoint':relative(folder/'pronostico.pt'),
                        'checkpoint_sha256':sha256(folder/'pronostico.pt'),'predictions_sha256':sha256(predpath),
                        'reload_verified':True,'validation_origins':len(val)}
                    write_json(done,d)
                    jobs.append(d)
                    write_json(output/'trabajos.json',jobs)
            # Referencia adecuada al MAE, estimada sin consultar validacion.
            medians = np.median(targets[:len(train)],axis=0)
            write_json(output/f'mediana_entrenamiento_{fold_name}.json',{'medians':medians.tolist(),
                'horizons':[1,6,24],'n_training_windows':len(train)})
            for seed in cfg['seeds']:
                frames = [prediction_frame(store,val,store.windows[f'n_{h}h'].to_numpy(float),
                    np.full(len(val),medians[j]),fold_name,seed,h,'training_median','validation')
                    for j,h in enumerate([1,6,24])]
                pd.concat(frames,ignore_index=True).to_csv(output/'pronosticos'/f'{fold_name}_{seed}_training_median.csv',index=False)
            # Importa resultados anteriores solo cuando coinciden todos los origenes y etiquetas.
            for file in sorted((ref/'pronosticos').glob(f'{fold_name}_*.csv')):
                p = pd.read_csv(file)
                if p.seed.iloc[0] not in cfg['seeds']: continue
                p = p[p.window_id.isin(store.windows.iloc[val].window_id)]
                for h,frame in p.groupby('horizon_hours'):
                    expected = store.windows.iloc[val].set_index('window_id')[f'n_{h}h']
                    require(len(frame)==len(val) and frame.window_id.is_unique,'Origenes distintos de la referencia')
                    np.testing.assert_array_equal(frame.observed.to_numpy(),expected.loc[frame.window_id].to_numpy())
                p.to_csv(output/'pronosticos'/('original_'+file.name),index=False)
        metric,predictions = reports(output,cfg)
        # Recalculo independiente de MAE, RMSE y sesgo para cada grupo exacto.
        checked = 0
        for key,frame in predictions.groupby(['fold','seed','horizon_hours','model','split']):
            r = metric[(metric.fold==key[0]) & (metric.seed==key[1]) & (metric.horizon_hours==key[2]) &
                       (metric.model==key[3]) & (metric.split==key[4]) & (metric.subset=='todas')].iloc[0]
            errors = [float(a)-float(b) for a,b in zip(frame.predicted,frame.observed)]
            np.testing.assert_allclose([r.mae,r.rmse,r.bias],[sum(abs(v) for v in errors)/len(errors),
                (sum(v*v for v in errors)/len(errors))**.5,sum(errors)/len(errors)],rtol=1e-10,atol=1e-10)
            checked += 3
        require(not used.exists(),'El test fue abierto durante el desarrollo')
        write_json(output/'verificacion.json',{'passed':True,'metrics_independently_recomputed':checked,
            'test_still_reserved':True,'models':len(jobs),'prediction_rows':len(predictions),
            'monotonic_outputs':True,'reload_verified':True,'smoke':smoke})
        write_json(output/'estado.json',{'status':'completado','finished_utc':now(),'models':len(jobs),
            'test_evaluated':False,'smoke':smoke})
    except BaseException as exc:
        write_json(output/'estado.json',{'status':'interrumpido' if isinstance(exc,KeyboardInterrupt) else 'fallido',
            'error':str(exc),'updated_utc':now(),'test_evaluated':False})
        raise
    print(f'Resultados contextuales: {output}',flush=True)
    return output
