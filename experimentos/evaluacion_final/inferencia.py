"""Inferencia de modelos existentes; no contiene optimizadores ni ajuste."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for folder in [ROOT/'ampliacion/src', ROOT/'experimentos/transformer_contextual', ROOT/'experimentos/fusion_residual']:
    sys.path.insert(0, str(folder))
from comun import project_path, read_json, require, sha256, relative
from almacen import make_loader
from ajuste import seed_all, model_for, predict as original_predict
from experimento import preprocessing, persistence
from datos_contexto import causal_context, TrainScaler
from modelo_contextual import ContextCountModel
from modelo_residual import ResidualCountModel
from modelo import ModelConfig, SeismicCountTransformer
from protocolo import time_ns, boundary


def joint_predict(model, context, embedding, batch_size, base=None):
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(context), batch_size):
            sl = slice(start, start+batch_size)
            args = [torch.as_tensor(context[sl]), torch.as_tensor(embedding[sl])]
            if base is not None:
                args.append(torch.as_tensor(base[sl]))
            result = model(*args)
            outputs.append((result[0] if base is not None else result).cpu().numpy())
    return np.concatenate(outputs)


def validate_joint(values, n):
    require(values.shape == (n, 3) and np.isfinite(values).all() and (values > 0).all(), 'Conteos conjuntos invalidos')
    require((np.diff(values, axis=1) >= 0).all(), 'Horizontes conjuntos no monotonos')


def context_prediction(checkpoint, context, batch):
    model = ContextCountModel(checkpoint['config'], checkpoint['kind'], checkpoint['training_means'])
    model.load_state_dict(checkpoint['state_dict'])
    x, e = TrainScaler.from_dict(checkpoint['scaler']).transform(context, np.zeros((len(context), 64), np.float32))
    values = joint_predict(model, x, e, batch)
    validate_joint(values, len(context))
    return values


def residual_prediction(checkpoint, context, embedding, base, batch):
    # Epoca cero conserva exactamente la base, sin afirmar una correccion aprendida.
    if checkpoint['best_epoch'] == 0:
        return base.copy()
    model = ResidualCountModel(checkpoint['kind'], checkpoint['config']['hidden'], checkpoint['config']['dropout'])
    model.load_state_dict(checkpoint['model'])
    x, e = TrainScaler.from_dict(checkpoint['scaler']).transform(context, embedding)
    values = joint_predict(model, x, e, batch, base)
    validate_joint(values, len(context))
    return values


class Inference:
    def __init__(self, cfg, store):
        self.cfg, self.store = cfg, store
        self.runs = {k: project_path(cfg[k+'_run']) for k in ['reference', 'context', 'residual']}
        self.refcfg = read_json(self.runs['reference']/'configuracion_utilizada.json')
        self.contextcfg = read_json(self.runs['context']/'configuracion_utilizada.json')
        self.jobs = {}
        for source, run in self.runs.items():
            for job in read_json(run/'trabajos.json'):
                if job['fold'] == cfg['fold'] and job['seed'] in cfg['seeds']:
                    self.jobs[(job['seed'], job['model'], job.get('horizon_hours'))] = job

    def checkpoint(self, seed, model, h=None):
        return torch.load(project_path(self.jobs[(seed, model, h)]['checkpoint']), map_location='cpu', weights_only=True)

    def embeddings(self, ids, seed, random=False):
        seed_all(seed, self.cfg['threads'])
        model = SeismicCountTransformer(ModelConfig(**self.refcfg['model']))
        if not random:
            path = self.runs['reference']/'trabajos'/self.cfg['fold']/f'seed_{seed}_ssl/mejor.pt'
            model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'])
        device = torch.device(self.cfg['waveform_device'])
        model.to(device).eval().requires_grad_(False)
        arrays = []
        loader = make_loader(self.store, ids, None, preprocessing(self.refcfg), self.cfg['waveform_batch_size'], device=device)
        with torch.no_grad():
            for x, _ in loader:
                z = model.features(x.to(device))
                arrays.append(model.contextualize(z).mean(1).cpu().numpy())
        values = np.concatenate(arrays).astype(np.float32)
        require(values.shape == (len(ids), 64) and np.isfinite(values).all(), 'Embedding invalido')
        del model
        return values

    def context(self, ids):
        events = pd.read_csv(self.store.folder/'terremotos_filtrados.csv')
        origins = time_ns(self.store.windows.iloc[ids].end_exclusive_utc)
        return causal_context(self.store.windows, events, origins)

    def predict_seed(self, ids, seed):
        """Genera modelos completos; todos usan los mismos origenes."""
        context = self.context(ids)
        embeddings = {}
        base = context_prediction(self.checkpoint(seed, 'catalog_transformer'), context, self.cfg['context_batch_size'])
        for name in self.cfg['models']:
            print(f'  Inferencia: {name}, semilla {seed}, {len(ids)} origenes', flush=True)
            if name in ['catalog_transformer', 'catalog_mlp']:
                values = base if name == 'catalog_transformer' else context_prediction(self.checkpoint(seed, name), context, self.cfg['context_batch_size'])
            elif name.startswith('residual_'):
                ckpt = self.checkpoint(seed, name)
                key = 'random' if name == 'residual_random' else 'ssl'
                if name in ['residual_random', 'residual_ssl'] and ckpt['best_epoch'] > 0:
                    if key not in embeddings:
                        embeddings[key] = self.embeddings(ids, seed, random=key == 'random')
                    emb = embeddings[key]
                else:
                    emb = np.zeros((len(ids), 64), np.float32)
                values = residual_prediction(ckpt, context, emb, base, self.cfg['context_batch_size'])
            elif name == 'training_median':
                # Valores ya usados en desarrollo; no se recalculan con test.
                source = pd.read_csv(self.runs['context']/'pronosticos'/f'{self.cfg["fold"]}_{seed}_training_median.csv')
                medians = []
                for h in self.cfg['horizons_hours']:
                    p = source.loc[source.horizon_hours == h, 'predicted'].unique()
                    require(len(p) == 1, 'Mediana de referencia no constante')
                    medians.append(float(p[0]))
                values = np.broadcast_to(medians, (len(ids), 3)).copy()
            elif name in ['mean', 'persistence']:
                columns = []
                for h in self.cfg['horizons_hours']:
                    job = self.jobs[(seed, name, h)]
                    info = read_json(project_path(job['baseline']))
                    columns.append(persistence(self.store, ids, h) if name == 'persistence' else np.full(len(ids), info['training_mean']))
                values = np.stack(columns, axis=1)
            else:
                columns = []
                for h in self.cfg['horizons_hours']:
                    ckpt = self.checkpoint(seed, name, h)
                    model = model_for(name, self.refcfg).to(self.cfg['waveform_device'])
                    model.load_state_dict(ckpt['state_dict'])
                    columns.append(original_predict(model, self.store, ids, ckpt['preprocessing'],
                        {'batch_size': self.cfg['count_batch_size'], 'workers': 0}, torch.device(self.cfg['waveform_device'])))
                    del model
                values = np.stack(columns, axis=1)
            require(values.shape == (len(ids), 3) and np.isfinite(values).all() and (values >= 0).all(), 'Pronostico invalido')
            yield name, values

    def development_predictions(self, seed, name):
        if name.startswith('residual_'):
            return pd.read_csv(self.runs['residual']/'pronosticos'/f'{self.cfg["fold"]}_{seed}_{name}.csv')
        if name in ['catalog_mlp', 'catalog_transformer', 'training_median']:
            return pd.read_csv(self.runs['context']/'pronosticos'/f'{self.cfg["fold"]}_{seed}_{name}.csv')
        return pd.concat([pd.read_csv(self.runs['reference']/'pronosticos'/f'{self.cfg["fold"]}_seed_{seed}_h{h}_{name}.csv')
                          for h in self.cfg['horizons_hours']], ignore_index=True)


def prediction_frame(store, ids, seed, name, values, split):
    frames = []
    for j, h in enumerate([1, 6, 24]):
        frames.append(pd.DataFrame({'window_id': store.windows.iloc[ids].window_id.to_numpy(),
            'end_exclusive_utc': store.windows.iloc[ids].end_exclusive_utc.to_numpy(),
            'fold': 'marzo_inicial', 'seed': seed, 'horizon_hours': h, 'model': name, 'split': split,
            'observed': store.windows.iloc[ids][f'n_{h}h'].to_numpy(float), 'predicted': values[:, j]}))
    return pd.concat(frames, ignore_index=True)


def verify_future_targets(store, ids):
    """Reconteo independiente de las etiquetas del conjunto evaluado."""
    events = pd.read_csv(store.folder/'terremotos_filtrados.csv')
    require(events.event_id.is_unique, 'Identificadores duplicados en catalogo')
    times = sorted(time_ns(events.origin_utc).tolist())
    from bisect import bisect_left
    count = 0
    for row in store.windows.iloc[ids].itertuples():
        t = boundary(row.end_exclusive_utc)
        for h in [1, 6, 24]:
            expected = bisect_left(times, t+h*3600*10**9)-bisect_left(times, t)
            require(expected == getattr(row, f'n_{h}h'), 'Etiqueta no coincide con catalogo')
            require(getattr(row, f'valid_{h}h'), 'Etiqueta sin cobertura completa')
            count += 1
    return count
