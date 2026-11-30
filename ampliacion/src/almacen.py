"""Lectura por lotes de shards .npy; ningun tensor contiene todo el trimestre."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from comun import ROOT, project_path, read_json, sha256, require

sys.path.insert(0, str(ROOT / 'transformer/src'))
from datos import prepare_waveforms

class WaveformStore:
    def __init__(self, folder, verify_shards=False, relocated=False):
        self.folder = Path(folder).resolve()
        self.metadata = read_json(self.folder / 'dataset.json')
        self.relocated = relocated
        require(self.metadata['format_version'] == 2, 'Formato de ampliacion desconocido')
        require(sha256(self.folder / 'ventanas.csv') == self.metadata['window_table_sha256'], 'Tabla de ventanas alterada')
        require(sha256(self.folder / 'terremotos_filtrados.csv') == self.metadata['events_sha256'], 'Catalogo alterado')
        self.windows = pd.read_csv(self.folder / 'ventanas.csv')
        require(self.windows.window_id.is_unique, 'Ventanas duplicadas')
        require(np.array_equal(self.windows.sample_index, np.arange(len(self.windows))), 'Indices globales invalidos')
        require(self.windows.sampling_rate_hz.eq(self.metadata['config']['sampling_rate_hz']).all(), 'Frecuencias incompatibles')
        self.cache = {}
        if verify_shards:
            for d in self.metadata['days']:
                if d['accepted_windows']:
                    p = self.folder / 'dias' / d['day'] / 'muestras.npy'
                    require(sha256(p) == d['npy_sha256'], f'Shard alterado: {d["day"]}')

    def get(self, index):
        row = self.windows.iloc[int(index)]
        name = row.samples_path
        if name not in self.cache:
            path = project_path(name)
            if self.relocated:
                prefix = Path(self.metadata['config']['dataset_dir'])
                suffix = Path(name).relative_to(prefix)
                path = (self.folder / suffix).resolve()
                require(path.is_relative_to(self.folder), 'Shard fuera de la base indicada')
            arr = np.load(path, mmap_mode='r', allow_pickle=False)
            require(arr.ndim == 3 and arr.shape[1:] == (3, 2400), 'Shard incompatible con la arquitectura')
            self.cache[name] = arr
        return self.cache[name][int(row.shard_index)]

    def batch(self, indices):
        return np.stack([self.get(i) for i in indices])

    def __getstate__(self):
        result = self.__dict__.copy()
        result['cache'] = {}
        return result

class WindowDataset(Dataset):
    def __init__(self, store, indices, targets=None):
        self.store = store
        self.indices = np.asarray(indices, dtype=int)
        self.targets = targets

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, pos):
        index = int(self.indices[pos])
        y = 0.0 if self.targets is None else float(self.targets[index])
        return np.array(self.store.get(index), dtype=np.float32, copy=True), y

class Collate:
    def __init__(self, preprocessing):
        self.preprocessing = preprocessing

    def __call__(self, rows):
        x = np.stack([r[0] for r in rows])
        cfg = self.preprocessing
        if cfg['normalization'] == 'training_channel':
            x = (x.astype(np.float64) - np.asarray(cfg['mean'])[None,:,None]) / np.asarray(cfg['scale'])[None,:,None]
            x = x.astype(np.float32)
        else:
            x = prepare_waveforms(x, cfg['source_rate_hz'], cfg['target_rate_hz'])
        require(np.isfinite(x).all(), 'Preprocesamiento no finito')
        return torch.from_numpy(x), torch.tensor([r[1] for r in rows], dtype=torch.float32)

def make_loader(store, indices, targets, preprocessing, batch_size, shuffle=False, seed=0, workers=0, device='cpu'):
    require(len(indices) > 0 and batch_size > 0, 'Lote o particion vacios')
    generator = torch.Generator().manual_seed(int(seed))
    return DataLoader(WindowDataset(store, indices, targets), batch_size=batch_size, shuffle=shuffle,
        num_workers=workers, collate_fn=Collate(preprocessing), generator=generator,
        pin_memory=str(device).startswith('cuda'), persistent_workers=False)

def training_statistics(store, indices):
    """Media/varianza combinadas por lotes, exclusivamente sobre train."""
    count, mean, m2 = 0, np.zeros(3), np.zeros(3)
    for lo in range(0, len(indices), 128):
        x = store.batch(indices[lo:lo+128]).astype(np.float64).transpose(1,0,2).reshape(3,-1)
        n = x.shape[1]
        batch_mean = x.mean(1)
        batch_m2 = ((x - batch_mean[:,None]) ** 2).sum(1)
        delta = batch_mean - mean
        total = count + n
        m2 += batch_m2 + delta ** 2 * count * n / total
        mean += delta * n / total
        count = total
    return mean.tolist(), np.maximum(np.sqrt(m2 / count), 1e-8).tolist()
