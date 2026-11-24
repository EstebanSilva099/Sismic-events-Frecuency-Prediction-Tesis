"""Construccion por dia: muestras originales, etiquetas auditadas y shards."""
from __future__ import annotations
import copy
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from obspy import UTCDateTime
from comun import ROOT, project_path, relative, read_json, write_json, sha256, require, now

sys.path.insert(0, str(ROOT / 'src'))
from sismos.procesamiento import (load_signals, inspect_stationxml, normalize_catalog,
    build_windows, validate_dataset, verify_sample_correspondence, extract_window)

def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

def build_day(segments, ids, fs, events, sources, cfg):
    try:
        return build_windows(segments,ids,fs,events,sources,cfg)
    except ValueError as exc:
        if not str(exc).startswith('Ninguna ventana completa'):
            raise
        # Un dia completamente desalineado es un descarte documentado, no un fallo
        # de red ni 1440 etiquetas de cero. Se mantienen las tolerancias del piloto.
        begin, end = UTCDateTime(cfg['signal_start_utc']),UTCDateTime(cfg['signal_end_exclusive_utc'])
        rejected = []
        i = 0
        while begin+i*cfg['stride_seconds'] < end:
            start = begin+i*cfg['stride_seconds']
            stop = start+cfg['window_seconds']
            values,reason,_ = extract_window(segments,ids,start,cfg['window_seconds'],fs,cfg['sample_alignment_tolerance'])
            require(values is None,'Inconsistencia al reconstruir descartes de un dia vacio')
            rejected.append({'window_id':f"{cfg['pilot_id']}_{i:06d}",'start_utc':str(start),
                             'end_exclusive_utc':str(stop),'reason':reason})
            i += 1
        empty = pd.DataFrame(columns=['window_id','start_utc','end_exclusive_utc','samples_path','sample_index'])
        return None,empty,pd.DataFrame(rejected)

def build_dataset(config):
    raw = project_path(config['raw_dir'])
    output = project_path(config['dataset_dir'])
    output.mkdir(parents=True, exist_ok=True)
    sources = read_json(raw / 'fuentes.json')
    require(sources['config'] == config, 'La configuracion difiere de la adquisicion fijada')
    manifest = read_json(raw / 'descargas.json')
    for p in sources['waveforms'] + [sources['stationxml']] + [q['file'] for q in sources['catalog_queries']]:
        require(sha256(project_path(p)) == manifest['files'][p]['sha256'], f'Original alterado: {p}')
    all_events, events, catalog_audit = normalize_catalog(sources['catalog_queries'], config)
    all_events.to_csv(output / 'catalogo_normalizado.csv', index=False)
    events.to_csv(output / 'terremotos_filtrados.csv', index=False)
    write_json(output / 'auditoria_catalogo.json', catalog_audit)
    identity = fingerprint({'config': config, 'events': sha256(output / 'terremotos_filtrados.csv'),
                            'files': {k: v['sha256'] for k, v in manifest['files'].items()}})
    tables, audits, discarded_tables = [], [], []
    for day_record in sources['days']:
        day = day_record['day']
        folder = output / 'dias' / day
        info_path = folder / 'validacion.json'
        if info_path.exists():
            info = read_json(info_path)
            require(info['source_fingerprint'] == identity, 'Los originales o la seleccion cambiaron durante reanudacion')
            require(sha256(folder / 'ventanas.csv') == info['windows_sha256'], 'Tabla diaria alterada')
            if info['accepted_windows']:
                require(sha256(folder / 'muestras.npy') == info['npy_sha256'], 'Shard diario alterado')
            table = pd.read_csv(folder / 'ventanas.csv')
            discarded = pd.read_csv(folder / 'descartes.csv')
        else:
            folder.mkdir(parents=True, exist_ok=True)
            begin = UTCDateTime(day)
            cfg = copy.deepcopy(config)
            cfg.update(pilot_id=f"{config['network']}_{config['station']}_{begin.strftime('%Y%m%d')}",
                       signal_start_utc=str(begin), signal_end_exclusive_utc=str(begin + 86400),
                       dataset_dir=relative(folder))
            daily_sources = {'stationxml': sources['stationxml'], 'waveforms': day_record['waveforms'],
                'catalog_queries': [q for q in sources['catalog_queries'] if
                    UTCDateTime(q['start_utc']) < begin + 86400 + max(config['future_hours']) * 3600 and
                    UTCDateTime(q['end_exclusive_utc']) > begin]}
            if day_record['missing_channels']:
                table = pd.DataFrame(columns=['window_id','start_utc','end_exclusive_utc','samples_path','sample_index'])
                discarded = pd.DataFrame({'window_id': [f"{cfg['pilot_id']}_{i:06d}" for i in range(1440)],
                    'start_utc': [str(begin + 60 * i) for i in range(1440)],
                    'end_exclusive_utc': [str(begin + 60 * (i + 1)) for i in range(1440)],
                    'reason': 'canal_no_disponible_en_archivo:' + ','.join(day_record['missing_channels'])})
                validation = {'passed': True, 'missing_channels': day_record['missing_channels']}
            else:
                segments, ids, fs, audit = load_signals(daily_sources['waveforms'], cfg)
                require(fs == config['sampling_rate_hz'], f'Frecuencia distinta en {day}: {fs}')
                audit['station_metadata'] = inspect_stationxml(sources['stationxml'], cfg, fs)
                write_json(folder / 'auditoria_senales.json', audit)
                samples, table, discarded = build_day(segments, ids, fs, events, daily_sources, cfg)
                if samples is not None:
                    require(np.issubdtype(samples.dtype, np.integer), 'Se esperaban cuentas digitales enteras')
                    np.save(folder / 'muestras.npy', samples, allow_pickle=False)
                    stored = np.load(folder / 'muestras.npy', mmap_mode='r', allow_pickle=False)
                    validation = validate_dataset(stored, table, events, daily_sources, cfg)
                    validation['samples_compared_to_originals'] = verify_sample_correspondence(stored, table, segments, ids)
                    std = np.asarray(samples, dtype=np.float64).std(axis=-1)
                    table['quality_flat'] = (std == 0).any(axis=1)
                    for j, channel in enumerate(config['channels']):
                        table[f'std_{channel}'] = std[:, j]
                        table[f'peak_abs_{channel}'] = np.abs(samples[:, j, :].astype(np.int64)).max(axis=-1)
                    table = table.drop(columns=['catalog_files', 'region'], errors='ignore')
                else:
                    validation = {'passed':True,'empty_due_to_temporal_integrity':True,
                                  'discard_reasons':discarded.reason.value_counts().to_dict()}
            table.to_csv(folder / 'ventanas.csv', index=False)
            discarded.to_csv(folder / 'descartes.csv', index=False)
            info = {'day': day, 'source_fingerprint': identity, 'accepted_windows': len(table),
                    'discarded_windows': len(discarded), 'validation': validation,
                    'npy_sha256': sha256(folder / 'muestras.npy') if len(table) else None,
                    'windows_sha256': sha256(folder / 'ventanas.csv')}
            write_json(info_path, info)
        if len(table):
            table['shard_index'] = table['sample_index'].astype(int)
            tables.append(table)
        discarded_tables.append(discarded)
        audits.append(info)
        print(f"{day}: {info['accepted_windows']} ventanas, {info['discarded_windows']} descartes", flush=True)
    require(tables, 'La ampliacion no contiene ventanas utilizables')
    windows = pd.concat(tables, ignore_index=True).sort_values('start_utc').reset_index(drop=True)
    require(windows.window_id.is_unique, 'Identificadores repetidos entre dias')
    require((pd.to_datetime(windows.start_utc, utc=True).diff().dropna() > pd.Timedelta(0)).all(), 'Orden temporal incorrecto')
    windows['sample_index'] = np.arange(len(windows))
    windows.to_csv(output / 'ventanas.csv', index=False)
    pd.concat(discarded_tables, ignore_index=True).to_csv(output / 'descartes.csv', index=False)
    expected = int((UTCDateTime(config['signal_end_exclusive_utc']) - UTCDateTime(config['signal_start_utc'])) / 60)
    dataset = {'format_version': 2, 'created_utc': now(), 'config': config,
        'source_manifest': relative(raw / 'fuentes.json'), 'source_fingerprint': identity,
        'window_table_sha256': sha256(output / 'ventanas.csv'),
        'events_sha256': sha256(output / 'terremotos_filtrados.csv'),
        'days': audits, 'accepted_windows': len(windows), 'expected_windows': expected,
        'discarded_windows': sum(x['discarded_windows'] for x in audits),
        'coverage_fraction': len(windows) / expected,
        'flat_windows': int(windows.quality_flat.sum()),
        'samples_verified': sum(x['validation'].get('samples_compared_to_originals', 0) for x in audits),
        'labels_independently_recounted': sum(x['validation'].get('labels_independently_recounted', 0) for x in audits),
        'catalog_query_coverage': sources['catalog_queries'],
        'catalog_detection_completeness_established': False,
        'limitations': ['Una estacion y tres meses no garantizan ausencia de sesgo.',
                       'Ventanas consecutivas tienen objetivos futuros solapados.',
                       'Integridad temporal no certifica ausencia de ruido o saturacion.',
                       'Catalogo retrospectivo: no se conocen latencias operacionales.']}
    write_json(output / 'dataset.json', dataset)
    print(f"Base lista: {len(windows):,} ventanas de {len(audits)} dias; {relative(output)}", flush=True)
    return output
