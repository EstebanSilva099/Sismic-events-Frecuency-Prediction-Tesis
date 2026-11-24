"""Inferencia exclusivamente con checkpoints y escaladores ya congelados."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import entorno
from entorno import ROOT
import numpy as np
import pandas as pd
import torch
from comun import read_json,sha256,project_path,require
from protocolo import time_ns
from datos_transfer import TrainScaler
from modelo_transfer import TransferCountModel
from experimento_transfer import FeatureBatches,predict as predict_head
from ajuste import model_for,predict as predict_reference


def transfer(job,store,ids,features,grid_ids,device):
    path=project_path(job['checkpoint'])
    require(sha256(path)==job['checkpoint_sha256'],'Checkpoint nuevo alterado')
    saved=torch.load(path,map_location='cpu',weights_only=True)
    model=TransferCountModel(saved['candidate'],saved['training_means']).to(device)
    model.load_state_dict(saved['state_dict'],strict=True)
    data=FeatureBatches(features,time_ns(store.windows.iloc[grid_ids].end_exclusive_utc),
        time_ns(store.windows.iloc[ids].end_exclusive_utc),saved['candidate']['history_minutes'],
        TrainScaler.from_dict(saved['scaler']),device)
    positions=torch.arange(len(ids),device=device)
    p=predict_head(model,data,positions,128)
    require(p.shape==(len(ids),3) and np.isfinite(p).all() and (p>0).all() and (np.diff(p,axis=1)>=0).all(),
            'Salida conjunta invalida')
    return p


def reference(job,store,ids,device):
    path=project_path(job['checkpoint'])
    require(sha256(path)==job['checkpoint_sha256'],'Checkpoint de referencia alterado')
    saved=torch.load(path,map_location='cpu',weights_only=True)
    cfg={'model':saved['model_config'],'target_rate_hz':saved['target_rate_hz'],
         'lstm_hidden_size':saved['lstm_hidden_size']}
    require(saved['kind']==job['model'] and saved['horizon_hours']==job['horizon_hours'],'Identidad incompatible')
    model=model_for(job['model'],cfg).to(device)
    model.load_state_dict(saved['state_dict'],strict=True)
    return predict_reference(model,store,ids,saved['preprocessing'],{'batch_size':32,'workers':0},device)


def frame(store,ids,p,seed,name,horizons=(1,6,24),source_seed=None):
    if np.asarray(p).ndim==1:p=np.asarray(p)[:,None]
    require(p.shape==(len(ids),len(horizons)),'Dimensiones de pronostico incompatibles')
    return pd.concat([pd.DataFrame({'window_id':store.windows.iloc[ids].window_id.to_numpy(),
        'end_exclusive_utc':store.windows.iloc[ids].end_exclusive_utc.to_numpy(),
        'fold':'independent_202501','seed':seed,'source_seed':source_seed if source_seed is not None else seed,
        'horizon_hours':h,'model':name,'split':'test',
        'observed':store.windows.iloc[ids][f'n_{h}h'].to_numpy(),
        'predicted':p[:,j]}) for j,h in enumerate(horizons)],ignore_index=True)
