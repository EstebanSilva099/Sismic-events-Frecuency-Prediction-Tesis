"""Mide el costo de una ventana y regenera las señales de la figura metodológica."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from verificar import EVIDENCE, HORIZONS, MODELS, ROOT, SEEDS, validate_registry
from ajuste import choose_device, seed_all
from almacen import WaveformStore
from comun import read_json, require, write_json
from datos import prepare_waveforms
from inferir_2025 import load_checkpoint


def parameters(models):
    lstm, compact = (models[model] for model in MODELS)
    total = sum(p.numel() for p in compact.parameters())
    auxiliary = sum(p.numel() for module in (compact.quantizer, compact.contrastive_projection)
                    for p in module.parameters()) + compact.mask_embedding.numel()
    return {'lstm_matched':sum(p.numel() for p in lstm.parameters()), 'compact_ssl':total,
            'compact_forecast_active_parameters':total-auxiliary}


def benchmark(dataset, output, device_name):
    jobs = validate_registry()['checkpoints']
    records = read_json(EVIDENCE / 'historias_y_benchmark.json')['benchmark']
    with np.load(EVIDENCE / 'ventana_workflow.npz', allow_pickle=False) as original:
        raw = original['raw_window'][None]
        maps = {key:original[key] for key in ('normalized_window','compact_latent','compact_context')}
    if dataset is not None:
        store = WaveformStore(dataset, relocated=True)
        row = store.windows.loc[store.windows.window_id.eq(records['waveform_id'])]
        require(len(row)==1, 'No se encontró la ventana de marzo de 2019')
        real = store.batch([int(row.iloc[0].sample_index)])
        np.testing.assert_array_equal(real, raw)
        raw = real
    device = choose_device(device_name)
    seed_all(SEEDS[0],1)
    selected = {j['model']:j for j in jobs if j['seed']==SEEDS[0] and j['horizon_hours']==HORIZONS[-1]}
    models = {model:load_checkpoint(selected[model], device)[0] for model in MODELS}
    count = parameters(models)
    require(count == records['parameters'], 'Los parámetros no coinciden con el paper')
    new_maps, timings = {'raw_window':raw[0]}, {}

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    def forward(net):
        x = torch.from_numpy(prepare_waveforms(raw,40,100)).to(device)
        return net(x)

    with torch.inference_mode():
        x = torch.from_numpy(prepare_waveforms(raw,40,100)).to(device)
        compact = models[MODELS[1]]
        z = compact.features(x)
        context = compact.contextualize(z)
        new_maps.update(normalized_window=x[0].cpu().numpy(),compact_latent=z[0].cpu().numpy(),
                        compact_context=context[0].cpu().numpy())
        deltas = {}
        for key,value in maps.items():
            np.testing.assert_allclose(new_maps[key],value,rtol=1e-4,atol=5e-4)
            deltas[key] = float(np.max(np.abs(new_maps[key] - value)))
        for name, net in models.items():
            for _ in range(10):
                forward(net)
            samples = []
            for _ in range(50):
                sync()
                start = time.perf_counter()
                forward(net)
                sync()
                samples.append((time.perf_counter()-start)*1000)
            timings[name] = dict(median_ms=float(np.median(samples)), p95_ms=float(np.quantile(samples,.95)),
                                 individual_ms=samples)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'ventana_workflow.npz', **new_maps)
    hardware = torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU'
    write_json(output / 'benchmark.json', dict(hardware=hardware, torch=str(torch.__version__),
        parameters=count, warmup=10, repetitions=50, batch_size=1, latency=timings,
        waveform_id=records['waveform_id'], thread_count=1, max_abs_difference_from_archived_maps=deltas))
    print(f'Costo medido en {hardware}; parámetros verificados: {count}. Salidas: {output}')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, help='Base 2019 para verificar la ventana archivada')
    parser.add_argument('--device', choices=('auto','cpu','cuda'), default='auto')
    parser.add_argument('--salida', type=Path, default=ROOT/'resultados/benchmark')
    args = parser.parse_args()
    benchmark(args.dataset,args.salida,args.device)
