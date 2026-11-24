"""Busqueda finita con controles emparejados y test sin examinar."""
from __future__ import annotations
import copy
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from comun import ROOT,read_json,write_json,project_path,relative,sha256,require,now
from ajuste import seed_all,cpu_state,choose_device
from experimento import digest,environment,prediction_frame
from experimento_contextual import source_hashes,selected_ids,frozen_embeddings
from protocolo import time_ns,boundary,spread_subset
from almacen import WaveformStore
from datos_historia import hourly_history,HistoryScaler
from modelo_historia import WaveHistoryModel,count_loss,estimate_dispersion
from informes_busqueda import reports

HERE=Path(__file__).resolve().parent

def code():
    return {**source_hashes(),**{relative(p):sha256(p) for p in sorted(HERE.glob('*.py'))}}

def predict(model,x,current,batch):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x[i:i+batch],current[i:i+batch]) for i in range(0,len(x),batch)]).cpu().numpy()

def pretrain(model,x,ntrain,cfg,folder,seed,device,signature,resume):
    settings=cfg['pretraining']
    complete,last=folder/'pretraining_complete.pt',folder/'pretraining_last.pt'
    if complete.exists():
        saved=torch.load(complete,map_location=device,weights_only=True)
        require(saved['signature']==signature,'Preentrenamiento de otra corrida')
        model.load_state_dict(saved['model'])
        return
    optimizer=torch.optim.AdamW(model.parameters(),lr=settings['learning_rate'],weight_decay=cfg['weight_decay'])
    start,history=1,[]
    if resume and last.exists():
        saved=torch.load(last,map_location=device,weights_only=True)
        require(saved['signature']==signature,'Checkpoint SSL incompatible')
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        start,history=saved['epoch']+1,saved['history']
    head=cpu_state(model.head)
    for epoch in range(start,settings['epochs']+1):
        seed_all(seed+1000+epoch,cfg['threads'])
        model.train()
        total,masked,started=0.,0.,time.perf_counter()
        for ids in torch.randperm(ntrain,device=device).split(cfg['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            loss,fraction=model.ssl_loss(x[ids],settings['mask_probability'],settings['mask_span'])
            require(torch.isfinite(loss).item(),'SSL temporal no finito')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'],error_if_nonfinite=True)
            optimizer.step()
            total+=float(loss.detach())*len(ids);masked+=fraction*len(ids)
        row={'epoch':epoch,'reconstruction_mse':total/ntrain,'masked_fraction':masked/ntrain,
             'seconds':time.perf_counter()-started}
        history.append(row)
        torch.save({'model':cpu_state(model),'optimizer':optimizer.state_dict(),'epoch':epoch,
                    'history':history,'signature':signature},last)
        write_json(folder/'pretraining_history.json',history)
        print(f'    SSL temporal {epoch}/{settings["epochs"]}: MSE={row["reconstruction_mse"]:.4f}',flush=True)
    model.head.load_state_dict(head)
    torch.save({'model':cpu_state(model),'signature':signature},complete)

def fit(raw,current,targets,ntrain,candidate,arm,cfg,folder,seed,device,signature,resume,architecture='transformer'):
    folder.mkdir(parents=True,exist_ok=True)
    raw=raw[:,-candidate['hours']:]
    scaler=HistoryScaler().fit(raw[:ntrain],current[:ntrain])
    xx,cc=scaler.transform(raw,current)
    x,c,y=[torch.as_tensor(v,dtype=torch.float32,device=device) for v in [xx,cc,targets]]
    means=y[:ntrain].mean(0)
    alpha=estimate_dispersion(y[:ntrain])
    seed_all(seed,cfg['threads'])
    model=WaveHistoryModel(candidate,means,architecture).to(device)
    if arm=='temporal_ssl': pretrain(model,x,ntrain,cfg,folder,seed,device,signature+'-ssl',resume)
    optimizer=torch.optim.AdamW(model.parameters(),lr=candidate['learning_rate'],weight_decay=cfg['weight_decay'])
    p0=predict(model,x[ntrain:],c[ntrain:],cfg['batch_size'])
    score0=float((np.abs(p0-targets[ntrain:]).mean(0)/np.maximum(means.cpu().numpy(),.1)).mean())
    best,stale,best_epoch,start,history=score0,0,0,1,[]
    last,bestpath=folder/'ultimo.pt',folder/'mejor.pt'
    if resume and last.exists():
        saved=torch.load(last,map_location=device,weights_only=True)
        require(saved['signature']==signature,'Checkpoint de otro trabajo')
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        start,history,best,stale,best_epoch=saved['epoch']+1,saved['history'],saved['best'],saved['stale'],saved['best_epoch']
    else: torch.save({'model':cpu_state(model),'epoch':0},bestpath)
    for epoch in range(start,cfg['epochs']+1):
        if stale>=cfg['patience']: break
        seed_all(seed+epoch,cfg['threads'])
        model.train();total=0.;started=time.perf_counter()
        for ids in torch.randperm(ntrain,device=device).split(cfg['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            p,delta=model(x[ids],c[ids],True)
            loss=count_loss(p,y[ids],means,candidate['loss'],alpha)+cfg['delta_penalty']*delta.square().mean()
            require(torch.isfinite(loss).item(),'Perdida de conteos no finita')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'],error_if_nonfinite=True)
            optimizer.step();total+=float(loss.detach())*len(ids)
        p=predict(model,x[ntrain:],c[ntrain:],cfg['batch_size'])
        mae=np.abs(p-targets[ntrain:]).mean(0)
        score=float((mae/np.maximum(means.cpu().numpy(),.1)).mean())
        if score<best-cfg['min_delta']:
            best,stale,best_epoch=score,0,epoch
            torch.save({'model':cpu_state(model),'epoch':epoch},bestpath)
        else: stale+=1
        history.append({'epoch':epoch,'train_loss':total/ntrain,'selection_score':score,
                        'validation_mae':mae.tolist(),'seconds':time.perf_counter()-started})
        torch.save({'model':cpu_state(model),'optimizer':optimizer.state_dict(),'epoch':epoch,'history':history,
                    'best':best,'stale':stale,'best_epoch':best_epoch,'signature':signature},last)
        write_json(folder/'historia.json',history)
        print(f'    counts {epoch}/{cfg["epochs"]}: MAE={np.round(mae,4)} mejor={best_epoch}',flush=True)
    model.load_state_dict(torch.load(bestpath,map_location=device,weights_only=True)['model'])
    p=predict(model,x[ntrain:],c[ntrain:],cfg['batch_size'])
    require(np.isfinite(p).all() and (p>0).all() and (np.diff(p,axis=1)>=0).all(),'Pronosticos invalidos')
    checkpoint={'format':'wave_history_v1','model':cpu_state(model),'candidate':candidate,'arm':arm,
        'architecture':architecture,'training_means':means.cpu().tolist(),'dispersion':alpha.cpu().tolist(),
        'scaler':scaler.to_dict(),'signature':signature,'best_epoch':best_epoch,'initial_score':score0,'selected_score':best,
        'input_modality':'waveforms_only','current_embedding_dim':64,'hourly_feature_dim':136}
    torch.save(checkpoint,folder/'pronostico.pt')
    loaded=torch.load(folder/'pronostico.pt',map_location='cpu',weights_only=True)
    restored=WaveHistoryModel(candidate,loaded['training_means'],architecture).to(device)
    restored.load_state_dict(loaded['model'])
    np.testing.assert_allclose(predict(restored,x[ntrain:],c[ntrain:],cfg['batch_size']),p,rtol=1e-5,atol=1e-5)
    return p,best,best_epoch,means.cpu().tolist(),alpha.cpu().tolist(),len(history)

def features_for(store,train,val,fold,seed,cfg,device,cache_root,smoke=False):
    ids=np.r_[train,val]
    cutoff=int(time_ns(store.windows.iloc[val].end_exclusive_utc).max())
    require(cutoff<boundary(read_json(project_path(cfg['data_config']))['final_test']['start']),'Origen fuera de desarrollo')
    starts,ends=time_ns(store.windows.start_utc),time_ns(store.windows.end_exclusive_utc)
    take=(starts%(cfg['encoding_stride_minutes']*60*10**9)==0)&(ends<=cutoff)
    if cfg['exclude_flat_windows']: take &= ~store.windows.quality_flat.to_numpy(bool)
    grid=np.flatnonzero(take)
    pos=np.searchsorted(grid,ids)
    require((pos<len(grid)).all() and np.array_equal(grid[pos],ids),'El minuto actual no esta en la malla de codificacion')
    grid_key=digest({'ids':grid.tolist(),'fold':fold,'seed':seed,'device':str(device),
        'torch':str(torch.__version__),'windows':store.metadata['window_table_sha256'],'encoder_code':source_hashes()})[:20]
    cache=cache_root/grid_key
    source=project_path(cfg['encoder_source'])
    # Solo campos de senales: no se carga ni se consulta un catalogo aqui.
    cols=['end_exclusive_utc']+[f'{m}_{q}' for m in ['std','peak_abs'] for q in ['BHE','BHN','BHZ']]
    observed=store.windows.loc[ends<=cutoff,cols]
    result={}
    for name,random in [('random',True),('ssl',False)]:
        encoded=frozen_embeddings(store,grid,source,fold,seed,cfg,cache,device,random)
        context=hourly_history(observed,ends[grid],encoded,ends[ids],cfg['max_history_hours'])
        result[name]=(context,encoded[pos])
    return result,grid_key

def select_winners(jobs,cfg):
    table=pd.DataFrame([j for j in jobs if j['seed']==cfg['seeds'][0] and j['architecture']=='transformer'])
    ranking=table.groupby(['candidate','arm']).selected_score.agg(['mean','std','size']).reset_index()
    winners={}
    order={c['id']:i for i,c in enumerate(cfg['candidates'])}
    for arm in cfg['arms']:
        candidates=ranking[ranking.arm==arm].sort_values('candidate',key=lambda s:s.map(order))
        require(len(candidates)==len(cfg['candidates']) and candidates['size'].eq(len(cfg['folds'])).all(),'Exploracion incompleta')
        best=None
        for _,row in candidates.iterrows():
            if best is None or row['mean']<best['mean']-cfg['min_delta']: best=row
        winners[arm]=str(best['candidate'])
    return winners,ranking

def import_references(output,store,validation,cfg):
    source=project_path(cfg['encoder_source'])
    for file in sorted((source/'pronosticos').glob('*.csv')):
        part=pd.read_csv(file)
        fold=part.fold.iloc[0]
        if fold not in validation or int(part.seed.iloc[0]) not in cfg['seeds']: continue
        ids=validation[fold]
        part=part[part.window_id.isin(store.windows.iloc[ids].window_id)]
        require(len(part)==len(ids) and part.window_id.is_unique,'Referencia con origenes distintos')
        expected=store.windows.iloc[ids].set_index('window_id')[f'n_{int(part.horizon_hours.iloc[0])}h']
        np.testing.assert_array_equal(part.observed.to_numpy(),expected.loc[part.window_id].to_numpy())
        part.to_csv(output/'pronosticos'/('referencia_'+file.name),index=False)
    for fold,ids in validation.items():
        for seed in cfg['seeds']:
            # La mediana se calcula solo sobre el train de ESTE protocolo.
            partition=pd.read_csv(output/f'particiones_{fold}.csv')
            train=partition[partition.split=='train'].sample_index.to_numpy(int)
            frames=[]
            for h in [1,6,24]:
                y=store.windows[f'n_{h}h'].to_numpy(float)
                p=np.full(len(ids),np.median(y[train]))
                frames.append(prediction_frame(store,ids,y,p,fold,seed,h,'training_median','validation'))
            pd.concat(frames,ignore_index=True).to_csv(output/'pronosticos'/f'referencia_{fold}_{seed}_median.csv',index=False)

def run(config_path,name,override=None,smoke=False,resume=False):
    cfg=read_json(config_path)
    if override: cfg['device']=override
    cfg['smoke']=smoke
    if smoke:
        cfg['folds'],cfg['seeds'],cfg['candidates']=cfg['folds'][-1:],cfg['seeds'][:1],cfg['candidates'][:1]
        cfg['epochs'],cfg['patience'],cfg['pretraining']['epochs']=2,2,1
    require(str(torch.__version__)==cfg['encoder_torch_version'],'Usar copia local PyTorch GPU fijada para reproducir los encoders')
    device=choose_device(cfg['device']);seed_all(cfg['seeds'][0],cfg['threads'])
    protocol=read_json(project_path(cfg['data_config']))
    require(protocol==read_json(project_path(cfg['context_source'])/'protocolo_datos.json'),'Las fechas/protocolo fuente cambiaron')
    producer=read_json(project_path(cfg['context_source'])/'procedencia.json')
    require(producer['code']==source_hashes(),'Codigo anterior modificado')
    store=WaveformStore(project_path(cfg['dataset_dir']),verify_shards=True)
    require(store.metadata['window_table_sha256']==producer['windows'] and store.metadata['events_sha256']==producer['events'],'La base cambio')
    used=store.folder/'test_utilizado.json'
    require(not used.exists(),'Test ya consultado; reservar fechas nuevas')
    output=project_path('transformer/resultados/busqueda_senales/'+name)
    require(output.parent==project_path('transformer/resultados/busqueda_senales'),'Nombre de corrida invalido')
    encoders={f'{f}/{s}':sha256(project_path(cfg['encoder_source'])/'trabajos'/f/f'seed_{s}_ssl/mejor.pt')
              for f in cfg['folds'] for s in cfg['seeds']}
    identity={'config':cfg,'protocol':protocol,'encoders':encoders,'code':code(),'windows':producer['windows'],'events':producer['events'],
              'source_signature':producer['signature'],'environment':environment(device)}
    signature=digest(identity)
    if output.exists():
        require(resume and read_json(output/'procedencia.json')['signature']==signature,'Corrida existente o cambios de codigo/configuracion/entorno')
    else:
        output.mkdir(parents=True)
        write_json(output/'procedencia.json',{'signature':signature,**identity})
        write_json(output/'configuracion_utilizada.json',cfg)
        write_json(output/'protocolo_datos.json',protocol)
    (output/'pronosticos').mkdir(exist_ok=True)
    write_json(output/'estado.json',{'status':'en_ejecucion','started_utc':now(),'test_evaluated':False,'smoke':smoke})
    cache=output.parent/'.cache_encoders'
    partitions={}
    for fold in cfg['folds']:
        spec=next(f for f in protocol['development_folds'] if f['id']==fold)
        train,val=selected_ids(store,protocol,cfg,spec)
        if smoke: train,val=spread_subset(train,128),spread_subset(val,48)
        partitions[fold]=(train,val)
        frame=store.windows.iloc[np.r_[train,val]][['window_id','start_utc','end_exclusive_utc','sample_index']].copy()
        frame['split']=['train']*len(train)+['validation']*len(val)
        frame.to_csv(output/f'particiones_{fold}.csv',index=False)
    jobs=[]
    def task(fold,seed,candidate,arm,features,phase,architecture='transformer'):
        train,val=partitions[fold]
        modelname=candidate['id']+'__'+arm+('__mlp' if architecture=='pooled_mlp' else '')
        folder=output/'trabajos'/fold/f'seed_{seed}_{modelname}'
        predfile=output/'pronosticos'/f'{fold}_{seed}_{modelname}.csv'
        done=folder/'completado.json'
        if resume and done.exists():
            job=read_json(done)
            require(job['signature']==signature and sha256(folder/'pronostico.pt')==job['checkpoint_sha256']
                and sha256(predfile)==job['predictions_sha256'],'Trabajo completado alterado')
            jobs.append(job)
            print(f'  Reutilizado {fold}/{seed}/{modelname}',flush=True)
            return
        raw,current=features['random' if arm=='random' else 'ssl']
        targets=store.windows.iloc[np.r_[train,val]][['n_1h','n_6h','n_24h']].to_numpy(np.float32)
        print(f'  {phase}: {fold}/{seed}/{modelname}',flush=True)
        p,score,best,means,alpha,epochs=fit(raw,current,targets,len(train),candidate,arm,cfg,folder,
            seed,device,signature+f'-{fold}-{seed}-{modelname}',resume,architecture)
        frames=[prediction_frame(store,val,store.windows[f'n_{h}h'].to_numpy(float),p[:,j],fold,seed,h,modelname,'validation')
                for j,h in enumerate([1,6,24])]
        pd.concat(frames,ignore_index=True).to_csv(predfile,index=False)
        job={'fold':fold,'seed':seed,'candidate':candidate['id'],'arm':arm,'model':modelname,'architecture':architecture,
             'phase':phase,'selected_score':score,'best_epoch':best,'epochs':epochs,'training_means':means,'dispersion':alpha,
             'checkpoint':relative(folder/'pronostico.pt'),'checkpoint_sha256':sha256(folder/'pronostico.pt'),
             'predictions_sha256':sha256(predfile),'reload_verified':True,'signature':signature,'modality':'waveforms_only'}
        write_json(done,job);jobs.append(job);write_json(output/'trabajos.json',jobs)
    try:
        for fold in cfg['folds']:
            train,val=partitions[fold]
            feature,_=features_for(store,train,val,fold,cfg['seeds'][0],cfg,device,cache,smoke)
            for candidate in cfg['candidates']:
                for arm in cfg['arms']: task(fold,cfg['seeds'][0],candidate,arm,feature,'screen')
            del feature
        winners,ranking=select_winners(jobs,cfg)
        ranking.to_csv(output/'ranking_exploracion.csv',index=False)
        selected=[c for c in cfg['candidates'] if c['id'] in set(winners.values())]
        write_json(output/'seleccion.json',{'winners_by_arm':winners,'confirmed_candidates':[c['id'] for c in selected],
            'primary_model':winners['temporal_ssl']+'__temporal_ssl','selection_seed':cfg['seeds'][0],
            'criterion':'mean normalized validation MAE over all three folds; ties retain declared configuration order',
            'independent_temporal_confirmation':False,'test_used':False})
        for fold in cfg['folds']:
            train,val=partitions[fold]
            for seed in cfg['seeds'][1:]:
                feature,_=features_for(store,train,val,fold,seed,cfg,device,cache,smoke)
                for candidate in selected:
                    for arm in cfg['arms']: task(fold,seed,candidate,arm,feature,'stability')
                del feature
        primary=next(c for c in cfg['candidates'] if c['id']==winners['temporal_ssl'])
        for fold in cfg['folds']:
            train,val=partitions[fold]
            for seed in cfg['seeds']:
                feature,_=features_for(store,train,val,fold,seed,cfg,device,cache,smoke)
                for arm in ['random','wave_ssl']: task(fold,seed,primary,arm,feature,'pooled_control','pooled_mlp')
                del feature
        import_references(output,store,{f:v for f,(_,v) in partitions.items()},cfg)
        report=reports(output,cfg,jobs,winners)
        require(not used.exists() and code()==identity['code'],'Codigo cambio o se consulto el test durante desarrollo')
        expected=len(cfg['folds'])*len(cfg['candidates'])*len(cfg['arms'])
        expected+=len(cfg['folds'])*len(selected)*len(cfg['arms'])*(len(cfg['seeds'])-1)
        expected+=len(cfg['folds'])*2*len(cfg['seeds'])
        require(len(jobs)==expected,'Busqueda incompleta')
        write_json(output/'verificacion.json',{'passed':True,'jobs':len(jobs),'expected_jobs':expected,
            'input_modality':'waveforms_only','no_catalog_predictors':True,'test_still_reserved':True,
            'reload_verified':True,'monotonic_outputs':True,'smoke':smoke,**report})
        write_json(output/'estado.json',{'status':'completado','finished_utc':now(),'jobs':len(jobs),
            'test_evaluated':False,'smoke':smoke,'primary_model':winners['temporal_ssl']+'__temporal_ssl'})
    except BaseException as exc:
        write_json(output/'estado.json',{'status':'interrumpido' if isinstance(exc,KeyboardInterrupt) else 'fallido',
            'error':str(exc),'updated_utc':now(),'test_evaluated':False})
        raise
    print(f'Resultados de busqueda: {output}',flush=True)
    return output
