"""Coteja los dos conjuntos reconstruidos con las tablas y el protocolo del paper."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import UTCDateTime, read_inventory

from verificar import CONFIG, EVIDENCE, HORIZONS, ROOT, read_test
from almacen import WaveformStore
from comun import read_json, require, sha256
from protocolo import select_block, select_fold, time_ns


def inspect_metadata(path, config):
    inventory = read_inventory(str(path))
    start = UTCDateTime(config['signal_start_utc'])
    end = UTCDateTime(config['signal_end_exclusive_utc'])
    result = {}
    for code in config['channels']:
        matches = [channel for net in inventory if net.code == config['network']
                   for sta in net if sta.code == config['station']
                   for channel in sta if channel.code == code and channel.location_code == config['location']
                   and channel.start_date <= start and (channel.end_date is None or channel.end_date >= end)]
        require(len(matches) == 1, f'StationXML: época no unívoca para {code}')
        channel = matches[0]
        require(channel.sample_rate == config['sampling_rate_hz'], f'Tasa inesperada en {code}')
        result[code] = dict(azimuth=float(channel.azimuth),
                           sensitivity=float(channel.response.instrument_sensitivity.value))
    return result


def audit(dataset_root):
    reference = read_json(EVIDENCE / 'referencia_paper.json')['databases']
    archive = read_json(EVIDENCE / 'auditoria_datos.json')
    for i, config_file in enumerate(('datos_2019q1.json', 'datos_test_202501.json')):
        config = read_json(CONFIG / config_file)
        directory = dataset_root / 'procesados' / config['dataset_id']
        store = WaveformStore(directory, verify_shards=True, relocated=True)
        meta = store.metadata
        require(meta['config'] == config, 'Configuración de datos distinta al protocolo del paper')
        for field in ('window_table_sha256','events_sha256','source_fingerprint','labels_independently_recounted','samples_verified'):
            require(meta[field] == archive[config['dataset_id']][field], f'Difiere {field} de la adquisición histórica')
        events = pd.read_csv(directory / 'terremotos_filtrados.csv')
        require(len(events) == reference['Filtered catalog events'][i], 'Número de eventos distinto')
        xml = dataset_root / 'originales' / config['dataset_id'] / 'metadatos/CI_GSC.xml'
        station = inspect_metadata(xml, config)
        require(station['BHN']['azimuth'] == reference['BHN metadata azimuth'][i], 'Azimut BHN distinto')
        if i == 0:
            with np.load(EVIDENCE / 'predicciones_desarrollo.npz',allow_pickle=False) as archived:
                training = {'horizons_hours':HORIZONS,'train_stride_minutes':5,'evaluation_stride_minutes':10}
                for fold in config['development_folds']:
                    train, validation = select_fold(store.windows, config, training, fold)
                    for name, ids in [('train',train),('validation',validation)]:
                        np.testing.assert_array_equal(time_ns(store.windows.iloc[ids].start_utc),
                                                      archived[f'{fold["id"]}_{name}_start'])
        else:
            period = config['final_test']
            ids = select_block(store.windows,period['start'],period['end'],24,10,True)
            test = read_test()
            np.testing.assert_array_equal(store.windows.iloc[ids].window_id, test['window_id'])
            np.testing.assert_array_equal(store.windows.iloc[ids][['n_1h','n_6h','n_24h']], test['observed'])
        print(f'{config["dataset_id"]}: {len(store.windows)} ventanas, {len(events)} terremotos, SHA StationXML {sha256(xml)}')
        print(station)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datos', type=Path, default=ROOT/'datos')
    audit(parser.parse_args().datos)
