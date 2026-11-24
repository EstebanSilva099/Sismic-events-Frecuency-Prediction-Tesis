"""Extraccion de entradas observadas; caches con identidad y hashes."""
import entorno
from entorno import HERE,versions
import hashlib
import json
import random
import time
import numpy as np
import torch
from seisLM import load_pretrained, encode
from seisLM.model.foundation.multidim_wav2vec2 import MultiDimWav2Vec2ForPreTraining
from ml_collections import ConfigDict
from comun import read_json,write_json,sha256,require,now
from datos_transfer import prepare_halves


def seed_all(seed,threads=1):
    random.seed(int(seed));np.random.seed(int(seed)%(2**32));torch.manual_seed(int(seed))
    torch.set_num_threads(threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed));torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)


def digest(value): return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def encoder(arm,seed,device):
    seed_all(seed)
    if arm=='pretrained': model=load_pretrained(HERE/'artefactos/seislm-base',device=device)
    elif arm=='random':
        cfg=read_json(HERE/'artefactos/seislm-base/config.json')['model_config']
        model=MultiDimWav2Vec2ForPreTraining(ConfigDict(cfg)).to(device)
    else: raise ValueError('Encoder desconocido')
    model.eval().requires_grad_(False)
    return model


def encoded_grid(store,ids,arm,seed,cfg,cache):
    source=sha256(HERE/'artefactos/seislm-base/model.safetensors') if arm=='pretrained' else f'random_seed_{seed}'
    identity={'source':source,'ids':np.asarray(ids).tolist(),'windows':store.metadata['window_table_sha256'],
        'preprocessing':{'ZNE':True,'source_hz':40,'target_hz':100,'halves_seconds':30,'concat_halves':True,
                         'demean_before_resample':True},
        'torch':str(torch.__version__),'versions':versions(),'device':cfg['device'],'batch_size':cfg['encoding_batch_size'],
        'code':{p.name:sha256(p) for p in [HERE/'entorno.py',HERE/'datos_transfer.py',HERE/'extraccion.py']},
        'official_code':{p.relative_to(HERE/'.official').as_posix():sha256(p) for p in sorted((HERE/'.official/seisLM').rglob('*.py'))}}
    key=digest(identity)
    folder=cache/key
    folder.mkdir(parents=True,exist_ok=True)
    final=folder/'embeddings.npy';meta=folder/'completado.json';partial=folder/'parcial.npy';progress=folder/'progreso.json'
    shape=(len(ids),480)
    if meta.exists():
        saved=read_json(meta)
        require(saved['signature']==key and saved['sha256']==sha256(final),'Cache alterada')
        values=np.load(final,allow_pickle=False)
        require(values.shape==shape and np.isfinite(values).all(),'Cache invalida')
        return values,key
    start=0
    if progress.exists():
        saved=read_json(progress);require(saved['signature']==key,'Extraccion de otra identidad')
        start=saved['completed_windows']
        mapped=np.lib.format.open_memmap(partial,mode='r+',dtype=np.float32,shape=shape)
    else:
        mapped=np.lib.format.open_memmap(partial,mode='w+',dtype=np.float32,shape=shape)
    model=None
    try:
        model=encoder(arm,seed,torch.device(cfg['device']))
        windows_batch=max(1,cfg['encoding_batch_size']//2)
        started=time.perf_counter()
        for i in range(start,len(ids),windows_batch):
            batch_ids=ids[i:i+windows_batch]
            x=torch.from_numpy(prepare_halves(store.batch(batch_ids)))
            z=encode(model,x).mean(1).cpu().numpy().reshape(len(batch_ids),480)
            require(np.isfinite(z).all(),'Representaciones no finitas')
            mapped[i:i+len(batch_ids)]=z
            if (i//windows_batch)%50==0 or i+len(batch_ids)==len(ids):
                mapped.flush()
                done=i+len(batch_ids)
                write_json(progress,{'signature':key,'completed_windows':done,'total':len(ids),'updated_utc':now()})
                print(f'  Encoder {arm}/seed{seed}: {done}/{len(ids)} ventanas ({time.perf_counter()-started:.1f}s desde reanudacion)',flush=True)
    finally:
        mapped.flush();mapped._mmap.close();del mapped
        if model is not None: del model
    partial.replace(final)
    write_json(meta,{'signature':key,'sha256':sha256(final),'identity':identity,'frozen':True,'shape':list(shape)})
    values=np.load(final,allow_pickle=False)
    return values,key
