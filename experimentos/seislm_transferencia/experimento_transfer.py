"""Desarrollo de transferencia de waveform, sin reabrir el antiguo test."""
import entorno
from entorno import HERE,ROOT,versions
import copy,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from comun import read_json,write_json,sha256,project_path,relative,require,now
from protocolo import select_fold,time_ns,boundary,spread_subset
from almacen import WaveformStore
from extraccion import encoded_grid,seed_all,digest
from datos_transfer import TrainScaler,history_indices
from modelo_transfer import TransferCountModel,poisson_loss


def cpu_state(model): return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def code_hashes():
    files=list(HERE.glob('*.py'))+list((HERE/'.official/seisLM').rglob('*.py'))
    files+=[ROOT/'ampliacion/src'/n for n in ['comun.py','protocolo.py','almacen.py','evaluacion.py']]
    files+=[ROOT/'transformer/src/datos.py']
    return {relative(p):sha256(p) for p in sorted(files)}


class FeatureBatches:
    """Solo mantiene una malla de embeddings y un mapa de indices en GPU."""
    def __init__(self,features,grid_times,origins,minutes,scaler,device):
        grid=np.concatenate([features,np.ones((len(features),1),np.float32)],axis=1)
        scaled=scaler.transform(grid[:,None])[:,0]
        positions,visible=history_indices(grid_times,origins,minutes)
        self.grid=torch.as_tensor(scaled,dtype=torch.float32,device=device)
        self.positions=torch.as_tensor(positions,dtype=torch.long,device=device)
        self.visible=torch.as_tensor(visible,dtype=torch.bool,device=device)

    def batch(self,ids):
        visible=self.visible[ids]
        values=self.grid[self.positions[ids]]
        return torch.where(visible[...,None],values,torch.zeros_like(values))


def predict(model,batches,positions,batch):
    model.eval();arrays=[]
    with torch.no_grad():
        for ids in positions.split(batch): arrays.append(model(batches.batch(ids)).cpu().numpy())
    return np.concatenate(arrays)


def fit(features,grid_times,origins,targets,ntrain,candidate,cfg,seed,folder,signature,resume):
    folder.mkdir(parents=True,exist_ok=True)
    train_grid=grid_times<=origins[ntrain-1]
    raw=np.concatenate([features[train_grid],np.ones((int(train_grid.sum()),1),np.float32)],axis=1)[:,None]
    scaler=TrainScaler().fit(raw)
    device=torch.device(cfg['device'])
    data=FeatureBatches(features,grid_times,origins,candidate['history_minutes'],scaler,device)
    y=torch.as_tensor(targets,dtype=torch.float32,device=device)
    means=y[:ntrain].mean(0)
    seed_all(seed,cfg['threads'])
    model=TransferCountModel(candidate,means).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    val_ids=torch.arange(ntrain,len(origins),device=device)
    initial=predict(model,data,val_ids,cfg['batch_size'])
    scales=np.maximum(means.cpu().numpy(),.1)
    best=float((np.abs(initial-targets[ntrain:]).mean(0)/scales).mean())
    score0=best;best_epoch=0;stale=0;first=1;history=[]
    last,bestpath=folder/'ultimo.pt',folder/'mejor.pt'
    if last.exists():
        require(resume,'Trabajo iniciado: usar --reanudar')
        saved=torch.load(last,map_location=device,weights_only=True)
        require(saved['signature']==signature,'Checkpoint de otro trabajo')
        model.load_state_dict(saved['state_dict']);optimizer.load_state_dict(saved['optimizer'])
        best,best_epoch,stale,first,history=saved['best'],saved['best_epoch'],saved['stale'],saved['epoch']+1,saved['history']
    else: torch.save({'state_dict':cpu_state(model),'epoch':0},bestpath)
    for epoch in range(first,cfg['epochs']+1):
        if stale>=cfg['patience']: break
        seed_all(seed+epoch,cfg['threads']);model.train();total=0.;started=time.perf_counter()
        for ids in torch.randperm(ntrain,device=device).split(cfg['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            mu,delta=model(data.batch(ids),True)
            loss=poisson_loss(mu,y[ids],means)+cfg['regularization']*delta.square().mean()
            require(torch.isfinite(loss).item(),'Perdida no finita')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'],error_if_nonfinite=True)
            optimizer.step();total+=float(loss.detach())*len(ids)
        p=predict(model,data,val_ids,cfg['batch_size'])
        mae=np.abs(p-targets[ntrain:]).mean(0)
        score=float((mae/scales).mean())
        if score<best-cfg['min_delta']:
            best,best_epoch,stale=score,epoch,0
            torch.save({'state_dict':cpu_state(model),'epoch':epoch},bestpath)
        else: stale+=1
        history.append({'epoch':epoch,'train_loss':total/ntrain,'validation_mae':mae.tolist(),
                        'selection_score':score,'seconds':time.perf_counter()-started})
        torch.save({'state_dict':cpu_state(model),'optimizer':optimizer.state_dict(),'signature':signature,
            'epoch':epoch,'best':best,'best_epoch':best_epoch,'stale':stale,'history':history},last)
        write_json(folder/'historia.json',history)
        write_json(folder/'progreso.json',{'epoch':epoch,'best_epoch':best_epoch,'last':history[-1],'updated_utc':now()})
        print(f'    conteos {epoch}/{cfg["epochs"]}: MAE={np.round(mae,4)} mejor={best_epoch} ({history[-1]["seconds"]:.1f}s)',flush=True)
    model.load_state_dict(torch.load(bestpath,map_location=device,weights_only=True)['state_dict'])
    p=predict(model,data,val_ids,cfg['batch_size'])
    require(np.isfinite(p).all() and (p>0).all() and (np.diff(p,axis=1)>=0).all(),'Pronosticos invalidos')
    checkpoint={'format':'seislm_transfer_v1','state_dict':cpu_state(model),'candidate':candidate,
        'training_means':means.cpu().tolist(),'scaler':scaler.to_dict(),'best_epoch':best_epoch,
        'signature':signature,'initial_score':score0,'selected_score':best,'input_modality':'waveforms_only',
        'encoder_frozen':True,'feature_dim':480,'external_pretraining_overlap_not_ruled_out':True}
    torch.save(checkpoint,folder/'pronostico.pt')
    restored=TransferCountModel(candidate,checkpoint['training_means']).to(device)
    restored.load_state_dict(torch.load(folder/'pronostico.pt',map_location='cpu',weights_only=True)['state_dict'])
    np.testing.assert_allclose(predict(restored,data,val_ids,cfg['batch_size']),p,rtol=1e-5,atol=1e-5)
    return p,best,best_epoch,len(history),means.cpu().tolist()


def frame(store,ids,y,p,fold,seed,name):
    return pd.concat([pd.DataFrame({'window_id':store.windows.iloc[ids].window_id.to_numpy(),
        'end_exclusive_utc':store.windows.iloc[ids].end_exclusive_utc.to_numpy(),'fold':fold,'seed':seed,
        'model':name,'horizon_hours':h,'split':'validation','observed':y[:,j],'predicted':p[:,j]})
        for j,h in enumerate([1,6,24])],ignore_index=True)


def run(name,resume=False,integration=False):
    cfg=read_json(HERE/'configuracion.json');cfg['integration']=integration
    if integration:
        cfg['folds']=cfg['folds'][-1:];cfg['seeds']=cfg['seeds'][:1];cfg['candidates']=cfg['candidates'][:1]
        cfg['epochs']=2;cfg['patience']=2
    require(versions()['torch']=='2.11.0+cu128' and torch.cuda.is_available(),'Usar entorno GPU fijado')
    torch.cuda.set_per_process_memory_fraction(.55)
    seed_all(cfg['seeds'][0],cfg['threads'])
    protocol=read_json(project_path(cfg['data_config']))
    require(cfg['folds'] and set(cfg['folds']).issubset({f['id'] for f in protocol['development_folds']}),'Folds invalidos')
    store=WaveformStore(project_path(cfg['dataset_dir']),verify_shards=True)
    marker=store.folder/'test_utilizado.json';require(marker.exists(),'Esta ronda declara explicitamente que el test anterior ya fue usado')
    marker_hash=sha256(marker)
    cutoff=boundary(protocol['final_test']['start'])
    ends=time_ns(store.windows.end_exclusive_utc);starts=time_ns(store.windows.start_utc)
    partitions={}
    for fold in protocol['development_folds']:
        if fold['id'] not in cfg['folds']: continue
        train,val=select_fold(store.windows,protocol,cfg,fold)
        train=train[ends[train]>boundary(fold['train_start'])+cfg['max_history_hours']*3600*10**9]
        if integration: train,val=spread_subset(train,48),spread_subset(val,24)
        require(len(train)>0 and len(val)>0 and ends[np.r_[train,val]].max()<cutoff,'Particion no permitida')
        partitions[fold['id']]=(train,val)
    last=max(ends[val].max() for _,val in partitions.values())
    take=(starts%(cfg['encoding_stride_minutes']*60*10**9)==0)&(ends<=last)&(~store.windows.quality_flat.to_numpy(bool))
    grid=np.flatnonzero(take)
    if integration: grid=np.unique(np.concatenate([np.r_[a,b] for a,b in partitions.values()]))
    require(ends[grid].max()<cutoff,'Extraccion fuera de desarrollo')
    official=read_json(HERE/'artefactos/procedencia.json')
    for item in official['bundle']: require(sha256(HERE/'artefactos/seislm-base'/item['file'])==item['sha256'],'Peso oficial alterado')
    identity={'config':cfg,'code':code_hashes(),'versions':versions(),'windows':store.metadata['window_table_sha256'],
        'events':store.metadata['events_sha256'],'official':official,'old_test_marker':marker_hash,
        'new_final_test_accessed':False,'grid_ids_sha256':digest(grid.tolist())}
    signature=digest(identity)
    output=project_path('transformer/resultados/transferencia_seislm/'+name)
    require(output.parent==project_path('transformer/resultados/transferencia_seislm'),'Nombre de corrida invalido')
    if output.exists(): require(resume and read_json(output/'procedencia.json')['signature']==signature,'Corrida existente o fuente cambiada')
    else:
        output.mkdir(parents=True);write_json(output/'procedencia.json',{'signature':signature,**identity})
        write_json(output/'configuracion_utilizada.json',cfg);write_json(output/'protocolo_datos.json',protocol)
    (output/'pronosticos').mkdir(exist_ok=True)
    for fold,(train,val) in partitions.items():
        part=store.windows.iloc[np.r_[train,val]][['window_id','sample_index','start_utc','end_exclusive_utc']].copy()
        part['split']=['train']*len(train)+['validation']*len(val);part.to_csv(output/f'particiones_{fold}.csv',index=False)
    write_json(output/'estado.json',{'status':'en_ejecucion','started_utc':now(),'previous_test_already_used':True,
        'old_test_reused':False,'new_final_test_evaluated':False,'integration':integration})
    jobs=read_json(output/'trabajos.json') if (output/'trabajos.json').exists() else []
    cache=output.parent/'.cache_encoder';features={}
    def task(fold,seed,candidate,arm,phase):
        nonlocal jobs
        modelname=candidate['id']+'__'+arm
        existing=[j for j in jobs if (j['fold'],j['seed'],j['model'])==(fold,seed,modelname)]
        file=output/'pronosticos'/f'{fold}_{seed}_{modelname}.csv'
        if existing:
            job=existing[0];require(sha256(project_path(job['checkpoint']))==job['checkpoint_sha256'] and sha256(file)==job['predictions_sha256'],'Trabajo alterado')
            return
        source_key=('pretrained',0) if arm=='pretrained' else ('random',seed)
        if source_key not in features:
            values,key=encoded_grid(store,grid,arm,seed,cfg,cache);features[source_key]=(values,key)
        values,key=features[source_key]
        train,val=partitions[fold];ids=np.r_[train,val]
        y=store.windows.iloc[ids][['n_1h','n_6h','n_24h']].to_numpy(np.float32)
        folder=output/'trabajos'/fold/f'seed_{seed}_{modelname}'
        print(f'{phase}: {fold}/{seed}/{modelname}',flush=True)
        p,score,epoch,epochs,means=fit(values,ends[grid],ends[ids],y,len(train),candidate,cfg,seed,folder,
                                     signature+f'/{fold}/{seed}/{modelname}',resume)
        frame(store,val,y[len(train):],p,fold,seed,modelname).to_csv(file,index=False)
        job={'fold':fold,'seed':seed,'candidate':candidate['id'],'arm':arm,'model':modelname,'phase':phase,
            'selected_score':score,'best_epoch':epoch,'epochs':epochs,'training_means':means,
            'checkpoint':relative(folder/'pronostico.pt'),'checkpoint_sha256':sha256(folder/'pronostico.pt'),
            'predictions_sha256':sha256(file),'encoder_cache_key':key,'reload_verified':True,'input_modality':'waveforms_only'}
        jobs.append(job);write_json(output/'trabajos.json',jobs)
    try:
        for arm in cfg['arms']:
            for fold in cfg['folds']:
                for candidate in cfg['candidates']: task(fold,cfg['seeds'][0],candidate,arm,'exploracion')
        table=pd.DataFrame([j for j in jobs if j['seed']==cfg['seeds'][0]])
        ranking=table.groupby(['candidate','arm']).selected_score.agg(['mean','std','size']).reset_index()
        ranking.to_csv(output/'ranking_exploracion.csv',index=False)
        winners={}
        for arm in cfg['arms']:
            best=None
            for candidate in cfg['candidates']:
                row=ranking[(ranking.candidate==candidate['id'])&(ranking.arm==arm)].iloc[0]
                require(row['size']==len(cfg['folds']),'Exploracion incompleta')
                if best is None or row['mean']<best['mean']-cfg['min_delta']: best=row
            winners[arm]=str(best['candidate'])
        chosen=[c for c in cfg['candidates'] if c['id'] in set(winners.values())]
        write_json(output/'seleccion.json',{'winners_by_arm':winners,'selection_seed':cfg['seeds'][0],
            'confirmation_candidates':[c['id'] for c in chosen],'primary_model':winners['pretrained']+'__pretrained',
            'selection_on_old_test':False,'independent_temporal_confirmation':False,'integration':integration})
        for seed in cfg['seeds'][1:]:
            for arm in cfg['arms']:
                for fold in cfg['folds']:
                    for candidate in chosen: task(fold,seed,candidate,arm,'estabilidad')
        from informes_transfer import reports
        checked=reports(output,cfg,store,partitions,jobs)
        require(sha256(marker)==marker_hash and identity['code']==code_hashes(),'Cambios de fuentes o marcador test anterior')
        write_json(output/'verificacion.json',{'passed':True,'jobs':len(jobs),'metrics_independently_recomputed':checked,
            'input_modality':'waveforms_only','encoder_frozen':True,'official_pretrained_used':True,
            'old_test_marker_unchanged':True,'old_test_reused_for_selection':False,'new_final_test_evaluated':False,
            'external_pretraining_overlap_not_ruled_out':True,'integration':integration})
        write_json(output/'estado.json',{'status':'completado','finished_utc':now(),'jobs':len(jobs),
            'old_test_reused':False,'new_final_test_evaluated':False,'integration':integration})
        print(f'Ronda terminada: {output}',flush=True)
    except BaseException as exc:
        write_json(output/'estado.json',{'status':'interrumpido','updated_utc':now(),
            'error':type(exc).__name__+': '+str(exc),'old_test_reused':False,'new_final_test_evaluated':False,
            'integration':integration});raise
    return output
