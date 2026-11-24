"""Archivo publico SCEDC: adquisicion reanudable y verificable por archivo."""
from __future__ import annotations
import concurrent.futures
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path
import requests
from obspy import UTCDateTime, read_events
from comun import project_path, relative, read_json, write_json, sha256, now, require

S3 = 'https://scedc-pds.s3.us-west-2.amazonaws.com/'
EVENT = 'https://service.scedc.caltech.edu/fdsnws/event/1/query'

class ArchiveDownloader:
    def __init__(self, config):
        self.folder = project_path(config['raw_dir'])
        self.folder.mkdir(parents=True, exist_ok=True)
        self.folder = self.folder.resolve(strict=True)
        self.path = self.folder / 'descargas.json'
        self.manifest = read_json(self.path) if self.path.exists() else {'files': {}, 'bytes_received': 0, 'attempts': []}
        self.limit = int(config['maximum_download_bytes'])
        self.lock = threading.RLock()

    def get(self, url, name, params=None):
        destination = (self.folder / name).resolve()
        require(destination.is_relative_to(self.folder), f'Destino fuera de originales: {destination} ; base: {self.folder}')
        destination.parent.mkdir(parents=True, exist_ok=True)
        request_url = requests.Request('GET', url, params=params).prepare().url
        key = relative(destination)
        if destination.exists():
            item = self.manifest['files'].get(key)
            require(item is not None and item['url'] == request_url and item['sha256'] == sha256(destination),
                    f'Original existente distinto o sin procedencia: {key}')
            return destination, item['status']
        partial = destination.with_name(destination.name + '.part')
        for attempt_number in range(4):
            attempt = {'url': request_url, 'started_utc': now(), 'bytes': 0}
            with self.lock:
                self.manifest['attempts'].append(attempt)
                write_json(self.path, self.manifest)
            try:
                with requests.get(request_url, stream=True, timeout=(20, 90), headers={
                    'User-Agent': 'USFQ-seismic-count-thesis/2.0', 'Accept-Encoding': 'identity'}) as response:
                    attempt['status'] = response.status_code
                    response.raise_for_status()
                    require(response.status_code in [200, 204], 'Respuesta HTTP inesperada')
                    declared = int(response.headers.get('Content-Length', 0))
                    received = 0
                    with partial.open('wb') as output:
                        for chunk in response.iter_content(chunk_size=1024 * 1024):
                            if not chunk:
                                continue
                            with self.lock:
                                require(self.manifest['bytes_received'] + len(chunk) <= self.limit,
                                        'Se alcanzo el presupuesto configurado de descarga')
                                self.manifest['bytes_received'] += len(chunk)
                                attempt['bytes'] += len(chunk)
                            output.write(chunk)
                            received += len(chunk)
                    require(not declared or received == declared, 'Respuesta HTTP truncada')
                    partial.replace(destination)
                    item = {'url': request_url, 'status': response.status_code, 'retrieved_utc': now(),
                            'bytes': received, 'sha256': sha256(destination),
                            'etag': response.headers.get('ETag'), 'last_modified': response.headers.get('Last-Modified')}
                    with self.lock:
                        self.manifest['files'][key] = item
                        attempt['complete'] = True
                        write_json(self.path, self.manifest)
                    return destination, response.status_code
            except Exception as exc:
                with self.lock:
                    attempt['error'] = str(exc)
                    write_json(self.path, self.manifest)
                if isinstance(exc, ValueError) or attempt_number == 3:
                    raise
                status = getattr(getattr(exc, 'response', None), 'status_code', None)
                if status and status not in [408, 429, 500, 502, 503, 504]:
                    raise
                time.sleep(min(30, 2 ** (attempt_number + 1)))

def acquire(config, catalogs_only=False):
    downloader = ArchiveDownloader(config)
    config_path = downloader.folder / 'seleccion_fijada.json'
    if config_path.exists():
        require(read_json(config_path) == config, 'Seleccion cambiada: utilizar otra carpeta de originales')
    else:
        write_json(config_path, config)
    start = UTCDateTime(config['signal_start_utc'])
    end = UTCDateTime(config['signal_end_exclusive_utc'])
    require(start < end and start == UTCDateTime(start.date) and end == UTCDateTime(end.date),
            'Seleccionar dias UTC completos')
    metadata, _ = downloader.get(S3 + f"FDSNstationXML/{config['network']}/{config['network']}_{config['station']}.xml",
                                 f"metadatos/{config['network']}_{config['station']}.xml")
    catalog_begin = start - config['catalog_history_hours'] * 3600
    catalog_end = end + max(config['future_hours']) * 3600
    queries = []
    day = catalog_begin
    while day < catalog_end:
        until = min(day + 86400, catalog_end)
        path, status = downloader.get(EVENT, f"catalogo/{day.strftime('%Y%m%d')}.xml", {
            'starttime': day.datetime.isoformat(), 'endtime': until.datetime.isoformat(),
            'catalog': 'SCEDC', 'format': 'xml', 'orderby': 'time-asc', 'nodata': 204})
        events = read_events(str(path)) if status == 200 else []
        queries.append({'start_utc': str(day), 'end_exclusive_utc': str(until), 'file': relative(path),
                        'status': status, 'complete': True, 'returned_events': len(events),
                        'coverage_basis': 'Consulta historica completa sin limit/offset; no garantiza completitud de deteccion.'})
        if len(queries) % 10 == 0 or until == catalog_end:
            print(f'Catalogo: {len(queries)} dias verificados', flush=True)
        day = until
    write_json(downloader.folder / 'catalogo_fuentes.json', {'config': config, 'catalog_queries': queries})
    if catalogs_only:
        return queries
    plans = []
    ns = {'s': 'http://s3.amazonaws.com/doc/2006-03-01/'}
    day = start
    while day < end:
        prefix = f"continuous_waveforms/{day.year}/{day.year}_{day.julday:03d}/{config['network']}{config['station']}"
        listing, _ = downloader.get(S3, f"listados/{day.strftime('%Y%j')}.xml", {
            'list-type': 2, 'prefix': prefix, 'max-keys': 1000})
        tree = ET.parse(listing)
        require(tree.findtext('s:IsTruncated', namespaces=ns) == 'false', 'Listado S3 truncado')
        objects = {e.findtext('s:Key', namespaces=ns): int(e.findtext('s:Size', namespaces=ns))
                   for e in tree.findall('s:Contents', ns)}
        files, missing = [], []
        for channel in config['channels']:
            filename = f"{config['network']}{config['station']:_<5}{channel}{config['location']:_<2}_{day.year}{day.julday:03d}.ms"
            key = f'continuous_waveforms/{day.year}/{day.year}_{day.julday:03d}/{filename}'
            if key in objects:
                files.append({'url': S3 + key, 'name': 'senales/' + filename, 'bytes': objects[key]})
            else:
                missing.append(channel)
        plans.append({'day': day.strftime('%Y-%m-%d'), 'files': files, 'missing_channels': missing})
        day += 86400
    require(sum(f['bytes'] for p in plans for f in p['files']) < config['maximum_download_bytes'],
            'La planificacion supera el presupuesto de descarga')
    write_json(downloader.folder / 'plan_descarga.json', {'days': plans, 'planned_waveform_bytes':
               sum(f['bytes'] for p in plans for f in p['files'])})
    tasks = [f for p in plans for f in p['files']]
    print(f"Senales: {len(tasks)} archivos, {sum(f['bytes'] for f in tasks) / 1e9:.2f} GB", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=config['download_workers']) as pool:
        futures = [pool.submit(downloader.get, f['url'], f['name']) for f in tasks]
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            future.result()
            if i % 15 == 0 or i == len(tasks):
                print(f'Senales verificadas: {i}/{len(tasks)}', flush=True)
    days = [{'day': p['day'], 'missing_channels': p['missing_channels'],
             'waveforms': [relative(downloader.folder / f['name']) for f in p['files']]} for p in plans]
    sources = {'config': config, 'stationxml': relative(metadata), 'catalog_queries': queries, 'days': days,
               'waveforms': [f for p in days for f in p['waveforms']],
               'scope': 'Continuo de una estacion, 90 dias calendario; sin seleccion por actividad.',
               'catalog_warning': 'Magnitud >=1.0 define el objetivo; no constituye un estudio de completitud.'}
    write_json(downloader.folder / 'fuentes.json', sources)
    return sources
