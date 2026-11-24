"""Descarga pública acotada de SCEDC; nunca ejecuta código del clon."""
from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from obspy import UTCDateTime, read_events

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sismos.archivos import Downloader, project_path, read_json, relative, write_json

S3 = "https://scedc-pds.s3.us-west-2.amazonaws.com/"
SERVICE = "https://service.scedc.caltech.edu/fdsnws/"


def main(config_path):
    config = read_json(project_path(config_path))
    downloader = Downloader(config["raw_dir"], config["maximum_download_bytes"])
    start = UTCDateTime(config["signal_start_utc"])
    end = UTCDateTime(config["signal_end_exclusive_utc"])
    if end <= start:
        raise ValueError("Periodo vacío")
    net, sta, loc = config["network"], config["station"], config["location"]
    availability = []
    available = set()
    for channel in config["channels"]:
        path = downloader.get(SERVICE + "availability/1/query", f"disponibilidad_{channel}.json", {
            "net": net, "sta": sta, "loc": loc or "--", "cha": channel,
            "start": start.datetime.isoformat(), "end": end.datetime.isoformat(), "format": "json", "nodata": 404
        })
        availability.append(relative(path))
        available.update(row["channel"] for row in read_json(path)["datasources"])
    if not set(config["channels"]).issubset(available):
        raise ValueError(f"Canales no disponibles: {set(config['channels']) - available}")
    day = UTCDateTime(start.date)
    waveform_paths = []
    planned = []
    while day < end:
        prefix = f"continuous_waveforms/{day.year}/{day.year}_{day.julday:03d}/{net}{sta}"
        listing = downloader.get(S3, f"listados/{day.strftime('%Y%j')}.xml", {
            "list-type": 2, "prefix": prefix, "max-keys": 1000
        })
        tree = ET.parse(listing)
        ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
        if tree.findtext("s:IsTruncated", namespaces=ns) != "false":
            raise ValueError("Listado truncado: estreche la selección antes de descargar")
        objects = {item.findtext("s:Key", namespaces=ns): int(item.findtext("s:Size", namespaces=ns))
                   for item in tree.findall("s:Contents", ns)}
        for channel in config["channels"]:
            filename = f"{net}{sta:_<5}{channel}{loc:_<2}_{day.year}{day.julday:03d}.ms"
            key = f"continuous_waveforms/{day.year}/{day.year}_{day.julday:03d}/{filename}"
            if key not in objects:
                raise FileNotFoundError(f"Objeto SCEDC no disponible: {key}")
            planned.append((key, filename, objects[key]))
        day += 86400
    if sum(size for _, _, size in planned) > downloader.max_bytes:
        raise ValueError("La selección de señales excede el presupuesto de 500 MB")
    for key, filename, size in planned:
        print(f"Señal {filename}: {size:,} bytes", flush=True)
        waveform_paths.append(relative(downloader.get(S3 + key, "senales/" + filename)))
    metadata = downloader.get(S3 + f"FDSNstationXML/{net}/{net}_{sta}.xml", f"metadatos/{net}_{sta}.xml")
    catalog_end = end + max(config["future_hours"]) * 3600
    query_start = start
    queries = []
    while query_start < catalog_end:
        query_end = min(UTCDateTime(query_start.date) + 86400, catalog_end)
        name = f"catalogo/{query_start.strftime('%Y%m%dT%H%M%S')}.xml"
        params = {"starttime": query_start.datetime.isoformat(), "endtime": query_end.datetime.isoformat(),
                  "catalog": "SCEDC", "format": "xml", "orderby": "time-asc", "nodata": 204}
        path = downloader.get(SERVICE + "event/1/query", name, params)
        record = downloader.manifest["files"][relative(path)]
        # No limit/offset: FDSN devuelve la selección completa. Un error no es cero.
        catalog = read_events(str(path)) if record["status"] == 200 else []
        if record["status"] not in (200, 204):
            raise ValueError("Respuesta de catálogo no válida")
        queries.append({"start_utc": str(query_start), "end_exclusive_utc": str(query_end),
                        "file": relative(path), "status": record["status"], "complete": True,
                        "returned_events": len(catalog), "query_url": record["url"],
                        "coverage_basis": "Consulta histórica SCEDC finalizada sin limit/offset; HTTP 200 con QuakeML válido o 204. No demuestra completitud de detección."})
        print(f"Catálogo {query_start.date}: {len(catalog)} registros", flush=True)
        query_start = query_end
    acquired = {
        "config": config, "waveforms": waveform_paths, "stationxml": relative(metadata),
        "availability": availability, "catalog_queries": queries,
        "catalog_coverage_interpretation": "Cobertura de consulta del archivo publicado, no garantía de detección de todos los sismos ni de inmutabilidad del catálogo."
    }
    source_path = downloader.raw_dir / "fuentes.json"
    if source_path.exists():
        old = read_json(source_path)
        for key in ("waveforms", "stationxml", "availability", "catalog_queries"):
            if old[key] != acquired[key]:
                raise ValueError("Adquisición diferente: use una carpeta de originales nueva")
    else:
        write_json(source_path, acquired)
    print(f"Descargas acumuladas: {downloader.manifest['bytes_received']:,} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configuracion/pilotos/ci_gsc_20190304.json")
    main(parser.parse_args().config)
