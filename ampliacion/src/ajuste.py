"""Entrenamiento por lotes, CPU/CUDA y reanudacion al final de cada epoca."""
from __future__ import annotations
import os
import random
import sys
import time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torch import nn
from comun import ROOT, write_json, require, now
from almacen import make_loader

sys.path.insert(0, str(ROOT / 'transformer/src'))
sys.path.insert(0, str(ROOT / 'modelos_base/src'))
from modelo import ModelConfig, SeismicCountTransformer
from recurrentes import CountRNN

def seed_all(seed, threads=4):
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32))
    torch.manual_seed(int(seed))
    torch.set_num_threads(int(threads))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.use_deterministic_algorithms(True)

def cpu_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}

def model_for(kind, config):
    if kind in ['ssl_transformer', 'supervised_transformer', 'ssl_pretraining']:
        return SeismicCountTransformer(ModelConfig(**config['model']))
    if kind in ['lstm_reference', 'lstm_matched']:
        return CountRNN('lstm', 3, 40 if kind == 'lstm_reference' else int(config['target_rate_hz']), config['lstm_hidden_size'])
    raise ValueError(f'Modelo desconocido: {kind}')

def choose_device(value):
    if value == 'auto':
        value = 'cuda' if torch.cuda.is_available() else 'cpu'
    require(value in ['cpu','cuda'], 'Dispositivo debe ser auto, cpu o cuda')
    require(value != 'cuda' or torch.cuda.is_available(), 'PyTorch no tiene CUDA disponible; instalar la variante GPU o elegir cpu')
    return torch.device(value)

def predict(model, store, indices, preprocessing, config, device):
    model.eval()
    outputs = []
    loader = make_loader(store, indices, None, preprocessing, config['batch_size'],
                         workers=config.get('workers',0), device=device)
    with torch.no_grad():
        for x, _ in loader:
            outputs.append(model(x.to(device)).detach().cpu().numpy())
    p = np.concatenate(outputs)
    require(np.isfinite(p).all() and (p >= 0).all(), 'Pronosticos invalidos')
    return p

def poisson_loss(y, prediction):
    return float(np.mean(prediction - y * np.log(np.maximum(prediction,1e-8))))

def fit_stage(model, store, train_ids, val_ids, targets, preprocessing, cfg, folder, seed,
              device, signature, stage='counts', resume=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    last_path, best_path = folder / 'ultimo.pt', folder / 'mejor.pt'
    seed_all(seed, cfg.get('threads',4))
    model.to(device)
    optimizer_cls = torch.optim.Adam if cfg.get('optimizer') == 'Adam' else torch.optim.AdamW
    kwargs = {'lr': cfg['learning_rate']}
    if optimizer_cls is torch.optim.AdamW:
        kwargs['weight_decay'] = cfg.get('weight_decay',0.01)
    optimizer = optimizer_cls(model.parameters(), **kwargs)
    history, first_epoch, best_score, stale, best_epoch = [], 1, float('inf'), 0, None
    if resume and last_path.exists():
        saved = torch.load(last_path, map_location='cpu', weights_only=True)
        require(saved['signature'] == signature, 'Checkpoint de otro experimento')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        history = saved['history']
        first_epoch, best_score, stale, best_epoch = saved['epoch'] + 1, saved['best_score'], saved['stale'], saved['best_epoch']
    require(stage in ['ssl','counts'], 'Etapa desconocida')
    if stage == 'counts':
        require(targets is not None and val_ids is not None, 'Ajuste requiere etiquetas y validacion')
    for epoch in range(first_epoch, cfg['epochs'] + 1):
        if stage == 'counts' and stale >= cfg['patience']:
            break
        # Cada epoca tiene una semilla reproducible; una epoca interrumpida se repite.
        seed_all(seed + epoch, cfg.get('threads',4))
        model.train()
        loader = make_loader(store, train_ids, None if stage == 'ssl' else targets, preprocessing,
            cfg['batch_size'], True, seed + epoch, cfg.get('workers',0), device)
        total, n, extra = 0.0, 0, {}
        started = time.perf_counter()
        for batch, (x, y) in enumerate(loader, 1):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            if stage == 'ssl':
                loss, details = model.ssl_loss(x, mask_probability=cfg['mask_probability'],
                    mask_span=cfg['mask_span'], negatives=cfg['negatives'], temperature=cfg['temperature'],
                    diversity_weight=cfg['diversity_weight'])
            else:
                loss = nn.functional.poisson_nll_loss(model(x), y, log_input=False, full=False)
                details = {}
            require(torch.isfinite(loss).item(), 'Perdida no finita; revisar datos y configuracion')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.get('gradient_clip',1.0), error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(x)
            n += len(x)
            for key, value in details.items():
                extra[key] = extra.get(key,0.) + value * len(x)
            if batch % 100 == 0:
                print(f'  {stage} epoca {epoch}: lote {batch}/{len(loader)}', flush=True)
        row = {'epoch': epoch, 'train_loss': total / n,
               **{key: value/n for key,value in extra.items()}}
        if stage == 'counts':
            p = predict(model, store, val_ids, preprocessing, cfg, device)
            yv = np.asarray(targets)[val_ids]
            row['validation_mae'] = float(np.abs(p-yv).mean())
            row['validation_poisson_nll'] = poisson_loss(yv,p)
            score = row['validation_poisson_nll'] if cfg.get('selection_metric') == 'poisson' else row['validation_mae']
        else:
            score = row['train_loss']
        row['seconds'] = round(time.perf_counter()-started,3)
        history.append(row)
        if stage == 'ssl' or score < best_score - cfg.get('min_delta',1e-6):
            best_score, stale, best_epoch = score, 0, epoch
            torch.save({'model':cpu_state(model), 'epoch':epoch, 'signature':signature}, best_path)
        else:
            stale += 1
        torch.save({'model':cpu_state(model), 'optimizer':optimizer.state_dict(), 'epoch':epoch,
                    'history':history, 'best_score':best_score, 'stale':stale, 'best_epoch':best_epoch,
                    'signature':signature}, last_path)
        write_json(folder / 'historia.json', history)
        write_json(folder / 'progreso.json', {'stage':stage,'epoch':epoch,'maximum_epochs':cfg['epochs'],
            'best_epoch':best_epoch,'updated_utc':now(),'last_epoch':row})
        print(f"  {stage} {epoch}/{cfg['epochs']}: loss={row['train_loss']:.4f}" +
              (f" val_MAE={row['validation_mae']:.4f}" if stage == 'counts' else '') +
              f" ({row['seconds']:.1f} s)", flush=True)
    require(best_path.exists(), 'No se produjo ninguna epoca valida')
    model.load_state_dict(torch.load(best_path,map_location='cpu',weights_only=True)['model'])
    return history, best_epoch
