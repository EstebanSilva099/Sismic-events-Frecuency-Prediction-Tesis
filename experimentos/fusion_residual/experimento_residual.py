"""Ronda residual con controles, fallback declarado y referencias intactas."""
from __future__ import annotations
import copy
import shutil
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from comun import ROOT,project_path,read_json,write_json,require,relative,sha256,now
from ajuste import seed_all,cpu_state
from experimento import digest,prediction_frame,environment
from experimento_contextual import source_hashes,selected_ids,predict_arrays,frozen_embeddings
from datos_contexto import causal_context,TrainScaler
from almacen import WaveformStore
from protocolo import boundary,time_ns
from modelo_contextual import ContextCountModel,balanced_poisson
from modelo_residual import ResidualCountModel
from evaluacion import metric_tables,paired_block_comparison

HERE = Path(__file__).resolve().parent

def code():
    return {**source_hashes(),**{relative(p):sha256(p) for p in HERE.glob('*.py')}}

def load_producer_cache(path,ids,seed,encoder_source,encoder_config,producer,window_hash):
    """La identidad pertenece al PRODUCTOR; consumir .npy no regenera embeddings."""
    path = Path(path)
    metadata = read_json(path.with_suffix('.json'))
    expected = digest({'ids':np.asarray(ids).tolist(),'source':encoder_source,'seed':seed,
        'model':encoder_config,'window_hash':window_hash,
        'device':producer['environment']['device'],'torch':producer['environment']['torch'],
        'code':producer['code']})
    require(metadata['signature']==expected,'Identidad del productor incompatible con cache solicitada')
    require(metadata['sha256']==sha256(path),'Contenido de representaciones alterado')
    values = np.load(path,allow_pickle=False)
    require(values.shape==(len(ids),64) and np.isfinite(values).all(),'Representaciones invalidas')
    return values

def predict(model,x,e,base,batch):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x[i:i+batch],e[i:i+batch],base[i:i+batch])[0]
                          for i in range(0,len(x),batch)]).cpu().numpy()

def fit(kind,context,embedding,base,targets,ntrain,cfg,seed,folder,signature,resume):
    folder.mkdir(parents=True,exist_ok=True)
    scaler = TrainScaler().fit(context[:ntrain],embedding[:ntrain])
    cx,emb = scaler.transform(context,embedding)
    x,e,b,y = [torch.as_tensor(v,dtype=torch.float32) for v in [cx,emb,base,targets]]
    means = y[:ntrain].mean(0)
    seed_all(seed,cfg['threads'])
    model = ResidualCountModel(kind,cfg['hidden'],cfg['dropout'])
    optimizer = torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    baseline_mae = np.abs(base[ntrain:]-targets[ntrain:]).mean(0)
    baseline_score = float((baseline_mae/np.maximum(means.numpy(),.1)).mean())
    best,stale,best_epoch,start,history = baseline_score,0,0,1,[]
    saved_last = folder/'ultimo.pt'
    if resume and saved_last.is_file():
        last = torch.load(saved_last,map_location='cpu',weights_only=True)
        require(last['signature']==signature,'Checkpoint residual de otra corrida')
        model.load_state_dict(last['model'])
        optimizer.load_state_dict(last['optimizer'])
        best,stale,best_epoch,start,history = last['best'],last['stale'],last['best_epoch'],last['epoch']+1,last['history']
    else:
        torch.save({'model':cpu_state(model),'epoch':0},folder/'mejor.pt')
    for epoch in range(start,cfg['epochs']+1):
        if stale>=cfg['patience']: break
        seed_all(seed+epoch,cfg['threads'])
        model.train()
        total,started = 0.,time.perf_counter()
        for ids in torch.randperm(ntrain).split(cfg['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            p,delta = model(x[ids],e[ids],b[ids])
            loss = balanced_poisson(p,y[ids],means)+cfg['regularization']*delta.square().mean()
            require(torch.isfinite(loss).item(),'Perdida residual no finita')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'],error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach())*len(ids)
        p = predict(model,x[ntrain:],e[ntrain:],b[ntrain:],cfg['batch_size'])
        mae = np.abs(p-targets[ntrain:]).mean(0)
        score = float((mae/np.maximum(means.numpy(),.1)).mean())
        if score<best-cfg['min_delta']:
            best,stale,best_epoch = score,0,epoch
            torch.save({'model':cpu_state(model),'epoch':epoch},folder/'mejor.pt')
        else: stale += 1
        row = {'epoch':epoch,'train_loss':total/ntrain,'validation_mae':mae.tolist(),
            'selection_score':score,'seconds':time.perf_counter()-started}
        history.append(row)
        torch.save({'model':cpu_state(model),'optimizer':optimizer.state_dict(),'best':best,'stale':stale,
            'best_epoch':best_epoch,'epoch':epoch,'history':history,'signature':signature},saved_last)
        write_json(folder/'historia.json',history)
        print(f'  {kind} {epoch}/{cfg["epochs"]}: MAE={np.round(mae,4)} mejor={best_epoch} ({row["seconds"]:.1f}s)',flush=True)
    model.load_state_dict(torch.load(folder/'mejor.pt',map_location='cpu',weights_only=True)['model'])
    p = predict(model,x[ntrain:],e[ntrain:],b[ntrain:],cfg['batch_size'])
    if best_epoch==0: p = base[ntrain:].copy()
    require(np.isfinite(p).all() and (p>0).all() and (np.diff(p,axis=1)>=0).all(),'Conteos residuales invalidos')
    checkpoint = {'format':'residual_v1','kind':kind,'model':cpu_state(model),'config':cfg,
        'scaler':scaler.to_dict(),'training_means':means.tolist(),'best_epoch':best_epoch,
        'signature':signature,'baseline_selection_score':baseline_score,'best_selection_score':best,
        'uses_learned_correction':best_epoch>0}
    torch.save(checkpoint,folder/'pronostico.pt')
    restored = ResidualCountModel(kind,cfg['hidden'],cfg['dropout'])
    restored.load_state_dict(torch.load(folder/'pronostico.pt',map_location='cpu',weights_only=True)['model'])
    np.testing.assert_allclose(predict(restored,x[ntrain:],e[ntrain:],b[ntrain:],cfg['batch_size']),p,rtol=1e-5,atol=1e-5)
    return p,best_epoch,baseline_score,best,len(history)

def reports(output,cfg,basecfg):
    predictions = pd.concat([pd.read_csv(p) for p in sorted((output/'pronosticos').glob('*.csv'))],ignore_index=True)
    metric,daily,activity = metric_tables(predictions)
    for name,table in [('metricas',metric),('metricas_por_dia',daily),('metricas_por_actividad',activity)]:
        table.to_csv(output/(name+'.csv'),index=False)
    summary = metric[metric.subset=='todas'].groupby(['horizon_hours','model']).agg(
        mae=('mae','mean'),mae_sd=('mae','std'),rmse=('rmse','mean'),bias=('bias','mean'),
        poisson_deviance=('poisson_deviance','mean'),runs=('mae','size')).reset_index()
    summary.to_csv(output/'resumen_modelos.csv',index=False)
    comparisons = []
    for reference in ['catalog_transformer','residual_catalog','residual_amplitude','residual_random',
                      'ssl_transformer','supervised_transformer','lstm_matched','training_median']:
        a = predictions[predictions.model.isin(['residual_ssl',reference])].copy()
        a['model'] = a.model.map({'residual_ssl':'ssl_transformer',reference:'supervised_transformer'})
        c = paired_block_comparison(a,**basecfg['bootstrap'])
        if len(c):
            c['candidate'],c['reference'] = 'residual_ssl',reference
            comparisons.append(c)
    pd.concat(comparisons,ignore_index=True).to_csv(output/'comparaciones_pareadas.csv',index=False)
    index = summary.set_index(['model','horizon_hours'])
    lines = ['# Resultados del Transformer con fusion residual', '',
        '**Prueba tecnica: no usar para conclusiones.**' if cfg['smoke'] else
        '**Resultados de desarrollo sobre validacion conocida. El test sigue reservado.**', '',
        '| Modelo | MAE 1 h | MAE 6 h | MAE 24 h |', '|---|---:|---:|---:|']
    names = ['mean','training_median','persistence','lstm_reference','lstm_matched','ssl_transformer',
        'supervised_transformer','catalog_mlp','catalog_transformer','waveform_ssl','fusion_random','fusion_ssl',*cfg['models']]
    for name in names:
        lines.append('| '+name+' | '+' | '.join(f'{index.loc[(name,h),"mae"]:.4f}' for h in [1,6,24])+' |')
    jobs = read_json(output/'trabajos.json')
    lines += ['', '## Seleccion de las correcciones', '', '| Variante | Correccion seleccionada | Conserva base sin ajuste |', '|---|---:|---:|']
    for name in cfg['models']:
        selected = [j for j in jobs if j['model']==name]
        lines.append(f'| {name} | {sum(j["best_epoch"]>0 for j in selected)} | {sum(j["best_epoch"]==0 for j in selected)} |')
    lines += ['', '## Comparaciones necesarias para la tesis', '',
        '| Referencia | Horizonte | MAE residual SSL | MAE referencia | Reduccion relativa |', '|---|---:|---:|---:|---:|']
    for ref in ['ssl_transformer','lstm_matched','catalog_transformer','residual_catalog','residual_amplitude','residual_random']:
        for h in [1,6,24]:
            c,b = index.loc[('residual_ssl',h),'mae'],index.loc[(ref,h),'mae']
            lines.append(f'| {ref} | {h} h | {c:.4f} | {b:.4f} | {100*(b-c)/b:+.2f}% |')
    lines += ['', 'Una reduccion positiva favorece residual_ssl. Es desarrollo exploratorio; no una mejora confirmada en test.', '',
        '## Interpretacion y alcance', '',
        '- La mejora frente al Transformer original incluye informacion del catalogo que aquel no recibia.',
        '- residual_catalog controla la recalibracion; residual_amplitude controla resumenes de senales; residual_random controla el encoder no preentrenado.',
        '- Solo la comparacion frente a esos controles permite estudiar un aporte incremental de las representaciones SSL.',
        '- Epoca cero significa que se conserva el pronostico base; no cuenta como una correccion aprendida ni una contribucion de SSL.',
        '- El criterio de seleccion considera los tres horizontes conjuntamente. No garantiza menor MAE en cada uno.',
        '- La red estima conteos medios con Poisson. MAE, RMSE, sesgo y desviancia pueden favorecer modelos distintos.',
        '- Las nueve combinaciones fold/semilla comparten historia. La DE entre corridas no es un intervalo de confianza.',
        '- Revisar errores por dia y actividad y objetivos no solapados. Los intervalos por bloques son descriptivos.',
        '- Se conservaron los resultados de la fusion directa que motivo esta segunda ronda; no se descartan modelos desfavorables.',
        '- El diseno se adapto tras observar validacion: cualquier afirmacion final requiere configurar y congelar la evaluacion reservada.',
        '- Una estacion, tres meses, catalogo retrospectivo M>=1.0 y sin latencias: no demuestra generalizacion operacional.', '',
        'Fuentes: PROTOCOLO.md de ambas rondas, configuracion_utilizada.json, procedencia.json, metricas.csv, ',
        'metricas_por_dia.csv, metricas_por_actividad.csv, comparaciones_pareadas.csv y verificacion.json.']
    (output/'LEER_RESULTADOS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    draw(summary,output)
    return metric,predictions

def draw(summary,output):
    import os
    os.environ.setdefault('MPLCONFIGDIR',str(output/'.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = ['training_median','lstm_matched','ssl_transformer','catalog_transformer',
             'residual_catalog','residual_amplitude','residual_random','residual_ssl']
    labels = ['Mediana train','LSTM 100 Hz','SSL original','Catalogo Transformer',
              'Residual catalogo','Residual amplitud','Residual aleatorio','Residual SSL']
    graphs = output/'graficas'
    graphs.mkdir(exist_ok=True)
    fig,axes = plt.subplots(1,3,figsize=(18,6))
    for ax,h in zip(axes,[1,6,24]):
        d = summary[summary.horizon_hours==h].set_index('model').loc[names]
        ax.bar(range(len(names)),d.mae,color=['#a9b5c1']*4+['#247b87']*4)
        ax.errorbar(range(len(names)),d.mae,yerr=d.mae_sd.fillna(0),fmt='none',color='#24313b',capsize=2)
        ax.set_xticks(range(len(names)),labels,rotation=50,ha='right',fontsize=9)
        ax.set(title=f'{h} h',ylabel='MAE (terremotos)',ylim=(0,None))
        ax.grid(axis='y',alpha=.2)
    fig.suptitle('Desarrollo: fusion residual y controles\nBarras de error: DE entre folds/semillas, no intervalos de confianza')
    fig.tight_layout()
    fig.savefig(graphs/'comparacion_residual.png',dpi=170)
    fig.savefig(graphs/'comparacion_residual.pdf')
    plt.close(fig)

def run(config_path,name,resume=False,smoke=False):
    cfg = read_json(config_path)
    source = project_path(cfg['context_run'])
    require(read_json(source/'estado.json')['status']=='completado','Esperar a que termine la ronda contextual completa')
    original = read_json(source/'procedencia.json')
    require(original['code']==source_hashes(),'Codigo contextual modificado')
    basecfg = read_json(source/'configuracion_utilizada.json')
    require(not basecfg['smoke'] and read_json(source/'verificacion.json')['passed'],'La ronda fuente debe estar completa y verificada')
    folds,seeds = basecfg['folds'],basecfg['seeds']
    cfg = {**cfg,'smoke':smoke,'folds':folds[-1:] if smoke else folds,'seeds':seeds[:1] if smoke else seeds}
    if smoke: cfg['epochs'],cfg['patience'] = 2,2
    protocol = read_json(source/'protocolo_datos.json')
    store = WaveformStore(project_path(basecfg['dataset_dir']))
    require(store.metadata['window_table_sha256']==original['windows'] and
            store.metadata['events_sha256']==original['events'],'Datos distintos de la ronda contextual')
    used = store.folder/'test_utilizado.json'
    require(not used.exists(),'Test ya consultado; reservar fechas nuevas')
    output = project_path('transformer/resultados/residuales/'+name)
    require(output.parent==project_path('transformer/resultados/residuales'),'Nombre de corrida invalido')
    identity = {'config':cfg,'code':code(),'source_signature':original['signature'],
        'windows':store.metadata['window_table_sha256'],'events':store.metadata['events_sha256'],
        'environment':environment(torch.device('cpu'))}
    signature = digest(identity)
    if output.exists():
        require(resume and read_json(output/'procedencia.json')['signature']==signature,'Corrida existente o cambios de procedencia; usar nombre nuevo')
    else:
        output.mkdir(parents=True)
        write_json(output/'procedencia.json',{'signature':signature,**identity})
        write_json(output/'configuracion_utilizada.json',cfg)
        write_json(output/'protocolo_datos.json',protocol)
    (output/'pronosticos').mkdir(exist_ok=True)
    write_json(output/'estado.json',{'status':'en_ejecucion','test_evaluated':False,'smoke':smoke,'started_utc':now()})
    cutoff = boundary(protocol['final_test']['start'])
    columns = ['end_exclusive_utc']+[f'{m}_{c}' for m in ['std','peak_abs'] for c in ['BHE','BHN','BHZ']]
    w = store.windows.loc[time_ns(store.windows.end_exclusive_utc)<cutoff,columns]
    events = pd.read_csv(store.folder/'terremotos_filtrados.csv',usecols=['origin_utc'])
    events = events.loc[time_ns(events.origin_utc)<cutoff]
    jobs = []
    try:
        for foldname in cfg['folds']:
            fold = next(f for f in protocol['development_folds'] if f['id']==foldname)
            train,val = selected_ids(store,protocol,basecfg,fold)
            ids = np.r_[train,val]
            context = causal_context(w,events,time_ns(store.windows.iloc[ids].end_exclusive_utc))
            targets = store.windows.iloc[ids][['n_1h','n_6h','n_24h']].to_numpy(np.float32)
            part = store.windows.iloc[ids][['window_id','start_utc','end_exclusive_utc','sample_index']].copy()
            part['split'] = ['train']*len(train)+['validation']*len(val)
            part.to_csv(output/f'particiones_{foldname}.csv',index=False)
            for seed in cfg['seeds']:
                basefolder = source/'trabajos'/foldname/f'seed_{seed}_catalog_transformer'
                basepath = basefolder/'pronostico.pt'
                require(sha256(basepath)==read_json(basefolder/'completado.json')['checkpoint_sha256'],'Base contextual alterada')
                saved = torch.load(basepath,map_location='cpu',weights_only=True)
                seed_all(seed,cfg['threads'])
                base_model = ContextCountModel(basecfg,'catalog_transformer',saved['training_means']).eval()
                base_model.load_state_dict(saved['state_dict'])
                cx,emb = TrainScaler.from_dict(saved['scaler']).transform(context,np.zeros((len(ids),64),np.float32))
                # Conservar tambien la forma de los lotes de validacion de la fuente.
                base = np.concatenate([
                    predict_arrays(base_model,torch.from_numpy(cx[:len(train)]),torch.from_numpy(emb[:len(train)]),128),
                    predict_arrays(base_model,torch.from_numpy(cx[len(train):]),torch.from_numpy(emb[len(train):]),128)])
                frame = pd.read_csv(source/'pronosticos'/f'{foldname}_{seed}_catalog_transformer.csv')
                parity = []
                for j,h in enumerate([1,6,24]):
                    ref = frame[frame.horizon_hours==h].set_index('window_id').loc[store.windows.iloc[val].window_id]
                    difference = np.abs(base[len(train):,j]-ref.predicted.to_numpy())
                    # CPU y CUDA acumulan atencion con distinto orden. Se mide
                    # la diferencia; para validar se restauran EXACTAMENTE los
                    # pronosticos guardados, no se favorece el nuevo dispositivo.
                    np.testing.assert_allclose(base[len(train):,j],ref.predicted,rtol=2e-4,atol=2e-4)
                    parity.append({'horizon_hours':h,'max_absolute_difference':float(difference.max()),
                                   'rtol':2e-4,'atol':2e-4,'validation_predictions_restored':True})
                    base[len(train):,j] = ref.predicted.to_numpy(np.float32)
                write_json(output/f'paridad_base_{foldname}_{seed}.json',parity)
                embeddings = {}
                print(f'{foldname}, seed={seed}: correcciones de base congelada',flush=True)
                for kind in cfg['models']:
                    folder = output/'trabajos'/foldname/f'seed_{seed}_{kind}'
                    path = output/'pronosticos'/f'{foldname}_{seed}_{kind}.csv'
                    done = folder/'completado.json'
                    if resume and done.is_file():
                        job = read_json(done)
                        require(job['signature']==signature and sha256(folder/'pronostico.pt')==job['checkpoint_sha256']
                            and sha256(path)==job['predictions_sha256'],'Trabajo residual alterado')
                        jobs.append(job)
                        continue
                    if kind in ['residual_random','residual_ssl']:
                        key = 'random' if kind=='residual_random' else 'ssl'
                        require((source/'cache'/f'{foldname}_{seed}_{key}.npy').is_file(),'Falta cache de representaciones')
                        if key not in embeddings:
                            encoder_run = project_path(basecfg['reference_run'])
                            encoder_config = read_json(encoder_run/'configuracion_utilizada.json')['model']
                            encoder_source = ('random_initialization' if key=='random' else
                                sha256(encoder_run/'trabajos'/foldname/f'seed_{seed}_ssl/mejor.pt'))
                            embeddings[key] = load_producer_cache(source/'cache'/f'{foldname}_{seed}_{key}.npy',
                                ids,seed,encoder_source,encoder_config,original,store.metadata['window_table_sha256'])
                        embedding = embeddings[key]
                    else: embedding = np.zeros((len(ids),64),np.float32)
                    p,best,score0,score,epochs = fit(kind,context,embedding,base,targets,len(train),cfg,seed,folder,
                        signature+f'-{foldname}-{seed}-{kind}',resume)
                    frames = [prediction_frame(store,val,store.windows[f'n_{h}h'].to_numpy(float),p[:,j],
                        foldname,seed,h,kind,'validation') for j,h in enumerate([1,6,24])]
                    pd.concat(frames,ignore_index=True).to_csv(path,index=False)
                    job = {'fold':foldname,'seed':seed,'model':kind,'best_epoch':best,'epochs':epochs,
                        'signature':signature,'checkpoint':relative(folder/'pronostico.pt'),
                        'checkpoint_sha256':sha256(folder/'pronostico.pt'),'predictions_sha256':sha256(path),
                        'base_checkpoint':relative(basepath),'base_sha256':sha256(basepath),
                        'baseline_selection_score':score0,'selected_score':score,'reload_verified':True}
                    write_json(done,job)
                    jobs.append(job)
                    write_json(output/'trabajos.json',jobs)
            for path in (source/'pronosticos').glob('*.csv'):
                frame = pd.read_csv(path)
                if frame.fold.iloc[0]!=foldname or frame.seed.iloc[0] not in cfg['seeds']: continue
                shutil.copyfile(path,output/'pronosticos'/('fuente_'+path.name))
        metric,predictions = reports(output,cfg,basecfg)
        checked = 0
        for key,f in predictions.groupby(['fold','seed','horizon_hours','model','split']):
            r = metric[(metric.fold==key[0]) & (metric.seed==key[1]) & (metric.horizon_hours==key[2]) &
                (metric.model==key[3]) & (metric.split==key[4]) & (metric.subset=='todas')].iloc[0]
            err = [float(p)-float(y) for p,y in zip(f.predicted,f.observed)]
            np.testing.assert_allclose([r.mae,r.rmse,r.bias],[sum(abs(v) for v in err)/len(err),
                (sum(v*v for v in err)/len(err))**.5,sum(err)/len(err)],rtol=1e-10,atol=1e-10)
            checked += 3
        require(not used.exists() and code()==identity['code'],'Cambios de codigo o consulta test durante entrenamiento')
        write_json(output/'verificacion.json',{'passed':True,'metrics_independently_recomputed':checked,
            'test_still_reserved':True,'models':len(jobs),'prediction_rows':len(predictions),
            'reload_verified':True,'monotonic_outputs':True,'smoke':smoke})
        write_json(output/'estado.json',{'status':'completado','finished_utc':now(),'test_evaluated':False,
            'smoke':smoke,'models':len(jobs)})
    except BaseException as exc:
        write_json(output/'estado.json',{'status':'interrumpido' if isinstance(exc,KeyboardInterrupt) else 'fallido',
            'error':str(exc),'test_evaluated':False,'updated_utc':now()})
        raise
    print(f'Resultados residuales: {output}',flush=True)
    return output
