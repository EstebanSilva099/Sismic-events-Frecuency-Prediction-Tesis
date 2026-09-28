"""Segmentación exacta [inicio, fin) y conteos por hora de origen (UTC)."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
from obspy import Stream, UTCDateTime, read, read_events, read_inventory

from .archivos import project_path, read_json, sha256


@dataclass
class Segment:
    trace: object
    source: str


def iso(value):
    return str(UTCDateTime(value))


def ns(value):
    return UTCDateTime(value).ns


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_originals(sources, raw_dir):
    manifest = read_json(project_path(raw_dir) / "descargas.json")
    paths = sources["waveforms"] + [sources["stationxml"]]
    paths += [query["file"] for query in sources["catalog_queries"]]
    for path in paths:
        expected = manifest["files"][path]
        require(sha256(project_path(path)) == expected["sha256"], f"Original alterado: {path}")
        require(project_path(path).stat().st_size == expected["bytes"], f"Tamaño diferente: {path}")
    return manifest


def load_signals(paths, config):
    segments, audit, duplicates = [], [], []
    seen = {}
    expected_ids = [f"{config['network']}.{config['station']}.{config['location']}.{c}"
                    for c in config["channels"]]
    for source in paths:
        stream = read(str(project_path(source)), format="MSEED")
        for trace in stream:
            s = trace.stats
            require(trace.id in expected_ids, f"Canal inesperado en archivo: {trace.id}")
            signature = (trace.id, s.starttime.ns, s.sampling_rate, s.npts)
            duplicate = signature in seen and np.array_equal(trace.data, seen[signature].data)
            audit.append({"source_file": source, "trace_id": trace.id, "network": s.network,
                          "station": s.station, "location": s.location, "channel": s.channel,
                          "start_utc": str(s.starttime), "last_sample_utc": str(s.endtime),
                          "end_exclusive_utc": str(s.starttime + s.npts / s.sampling_rate),
                          "sampling_rate_hz": s.sampling_rate, "npts": s.npts,
                          "dtype": str(trace.data.dtype), "exact_duplicate": duplicate,
                          "mseed_quality": s.mseed.dataquality, "units": "digital counts"})
            if duplicate:
                duplicates.append({"id": trace.id, "start": str(s.starttime), "source": source})
            else:
                seen[signature] = trace
                segments.append(Segment(trace, source))
    require(bool(segments), "No hay señales reales")
    require(set(expected_ids) == {s.trace.id for s in segments}, "Falta una componente solicitada")
    rates = {s.trace.stats.sampling_rate for s in segments}
    require(len(rates) == 1, "Frecuencias incompatibles; no se remuestrea automáticamente")
    stream = Stream([s.trace for s in segments]).sort()
    gaps = [{"trace_id": ".".join(g[:4]), "last_sample_before_utc": str(g[4]),
             "first_sample_after_utc": str(g[5]), "gap_seconds": g[6],
             "missing_samples_negative_if_overlap": g[7]} for g in stream.get_gaps()]
    return segments, expected_ids, rates.pop(), {"traces": audit, "gaps_and_overlaps": gaps,
                                                "exact_duplicates_removed": duplicates}


def inspect_stationxml(path, config, fs):
    inventory = read_inventory(str(project_path(path)))
    start, end = UTCDateTime(config["signal_start_utc"]), UTCDateTime(config["signal_end_exclusive_utc"])
    selected = inventory.select(network=config["network"], station=config["station"],
                                location=config["location"], starttime=start, endtime=end)
    rows = []
    for net in selected:
        for sta in net:
            for channel in sta:
                if channel.code not in config["channels"]:
                    continue
                sensitivity = channel.response.instrument_sensitivity if channel.response else None
                full_epoch = (channel.start_date is None or channel.start_date <= start) and (
                    channel.end_date is None or channel.end_date >= end)
                rows.append({"channel": channel.code, "location": channel.location_code,
                             "latitude": channel.latitude, "longitude": channel.longitude,
                             "elevation_m": channel.elevation, "azimuth_degrees": channel.azimuth,
                             "dip_degrees": channel.dip, "metadata_sampling_rate_hz": channel.sample_rate,
                             "epoch_start": str(channel.start_date), "epoch_end": str(channel.end_date),
                             "epoch_covers_signal_period": full_epoch,
                             "response_available": bool(channel.response and channel.response.response_stages),
                             "response_input_units": sensitivity.input_units if sensitivity else None,
                             "response_output_units": sensitivity.output_units if sensitivity else None})
    require(bool(rows), "StationXML no describe la estación/periodo solicitados")
    for channel in config["channels"]:
        matching = [r for r in rows if r["channel"] == channel and r["epoch_covers_signal_period"]]
        require(len(matching) == 1, f"Época instrumental ambigua o incompleta para {channel}")
        require(matching[0]["metadata_sampling_rate_hz"] == fs, f"fs de StationXML incompatible: {channel}")
    region = config["region"]
    require(all(region["min_latitude"] <= r["latitude"] <= region["max_latitude"] and
                region["min_longitude"] <= r["longitude"] <= region["max_longitude"] for r in rows),
            "La estación no está en la región de conteo: revisar compatibilidad geográfica")
    return rows


def grid_offset_seconds(segments, ids, start, duration, fs, tolerance=1e-4):
    """Fase común de muestreo respecto del borde UTC, sin mover muestras."""
    start = UTCDateTime(start)
    for segment in segments:
        s = segment.trace.stats
        if segment.trace.id in ids and s.starttime < start + duration and s.endtime >= start:
            offset = (s.starttime.ns - start.ns) * fs / 1e9
            phase = offset - np.floor(offset)
            if phase < tolerance or 1 - phase < tolerance:
                phase = 0.0
            return round(float(phase / fs), 9)
    return 0.0


def extract_window(segments, ids, start, duration, fs, tolerance=1e-4):
    """Une sólo muestras existentes. Rechaza huecos, solapes y desfase submuestra.

    Se aceptan archivos contiguos de días distintos; no se usa trim inclusivo.
    Los bordes UTC no tienen que coincidir con un instante de muestreo.
    La fase debe ser idéntica entre componentes. Ningún dato alcanza el fin.
    """
    start = UTCDateTime(start)
    end = start + duration
    count = duration * fs
    if abs(count - round(count)) > 1e-8:
        return None, "duracion_por_fs_no_entero", []
    count = int(round(count))
    require(count > 0, "Duración/frecuencia no positiva")
    dtype = np.result_type(*[s.trace.data.dtype for s in segments]) if segments else np.int32
    result = np.empty((len(ids), count), dtype=dtype)
    sources = set()
    first_sample = start + grid_offset_seconds(segments, ids, start, duration, fs, tolerance)
    for row, trace_id in enumerate(ids):
        occupied = np.zeros(count, dtype=bool)
        for segment in segments:
            trace, s = segment.trace, segment.trace.stats
            if trace.id != trace_id or s.starttime >= end or s.endtime < start:
                continue
            if s.sampling_rate != fs:
                return None, "frecuencia_incompatible", []
            # Resta entera de nanosegundos evita pérdida de precisión en épocas Unix.
            offset_float = (s.starttime.ns - first_sample.ns) * fs / 1_000_000_000
            offset = int(round(offset_float))
            if abs(offset_float - offset) > tolerance:
                return None, "componentes_desalineadas", []
            lo, hi = max(0, offset), min(count, offset + s.npts)
            if hi <= lo:
                continue
            if occupied[lo:hi].any():
                return None, "solapamiento", []
            values = trace.data[lo - offset:hi - offset]
            if np.ma.isMaskedArray(values) and np.ma.getmaskarray(values).any():
                return None, "muestras_enmascaradas", []
            if not np.isfinite(values).all():
                return None, "muestras_no_finitas", []
            result[row, lo:hi] = values
            occupied[lo:hi] = True
            sources.add(segment.source)
        if not occupied.all():
            return None, f"interrupcion_o_cobertura_insuficiente:{trace_id}", []
    return result, "completa_alineada", sorted(sources)


def normalize_catalog(queries, config):
    unique, rejected, duplicated = {}, [], []
    region = config["region"]
    total = 0
    for query in queries:
        if not query["complete"] or query["status"] == 204:
            continue
        for event in read_events(str(project_path(query["file"]))):
            total += 1
            event_id = str(event.resource_id)
            origin = event.preferred_origin() or (event.origins[0] if event.origins else None)
            magnitude = event.preferred_magnitude() or (event.magnitudes[0] if event.magnitudes else None)
            reason = None
            if origin is None or origin.time is None:
                reason = "sin_hora_origen"
            elif origin.latitude is None or origin.longitude is None:
                reason = "sin_coordenadas"
            elif magnitude is None or magnitude.mag is None or not np.isfinite(magnitude.mag):
                reason = "sin_magnitud"
            if reason:
                rejected.append({"event_id": event_id, "reason": reason, "source": query["file"]})
                continue
            record = {"event_id": event_id, "origin_utc": str(origin.time),
                      "latitude": origin.latitude, "longitude": origin.longitude,
                      "depth_km": origin.depth / 1000 if origin.depth is not None else None,
                      "magnitude": magnitude.mag, "magnitude_type": magnitude.magnitude_type,
                      "event_type": str(event.event_type), "source_files": [query["file"]]}
            if event_id in unique:
                old = unique[event_id]
                require({k: v for k, v in old.items() if k != "source_files"} ==
                        {k: v for k, v in record.items() if k != "source_files"},
                        f"Versiones contradictorias del evento {event_id}")
                old["source_files"].append(query["file"])
                duplicated.append(event_id)
            else:
                unique[event_id] = record
    filtered, all_rows = [], []
    for record in unique.values():
        reason = None
        if record["event_type"] != config["event_type"]:
            reason = "tipo_no_terremoto"
        elif record["magnitude"] < config["minimum_magnitude"]:
            reason = "magnitud_inferior"
        elif not (region["min_latitude"] <= record["latitude"] <= region["max_latitude"] and
                  region["min_longitude"] <= record["longitude"] <= region["max_longitude"]):
            reason = "fuera_region"
        elif not any(ns(q["start_utc"]) <= ns(record["origin_utc"]) < ns(q["end_exclusive_utc"])
                     for q in queries if q["complete"]):
            reason = "fuera_intervalo_consultado"
        row = {**record, "source_files": json.dumps(record["source_files"]), "included": reason is None,
               "exclusion_reason": reason or ""}
        all_rows.append(row)
        if reason is None:
            filtered.append(row)
    columns = ["event_id", "origin_utc", "latitude", "longitude", "depth_km", "magnitude",
               "magnitude_type", "event_type", "source_files", "included", "exclusion_reason"]
    all_events = pd.DataFrame(all_rows, columns=columns).sort_values(["origin_utc", "event_id"]).reset_index(drop=True)
    events = pd.DataFrame(filtered, columns=columns).sort_values(["origin_utc", "event_id"]).reset_index(drop=True)
    audit = {"raw_records": total, "unique_parseable_events": len(unique), "filtered_earthquakes": len(events),
             "duplicate_ids_removed": duplicated, "unusable_events": rejected,
             "exclusions": dict(Counter(row["exclusion_reason"] for row in all_rows if not row["included"]))}
    return all_events, events, audit


def interval_covered(start_ns, end_ns, queries):
    """Cobertura de consultas, incluso varios días; nunca usa el último evento."""
    cursor = start_ns
    for lo, hi in sorted((ns(q["start_utc"]), ns(q["end_exclusive_utc"])) for q in queries if q["complete"]):
        if lo > cursor:
            return False
        if hi > cursor:
            cursor = hi
        if cursor >= end_ns:
            return True
    return False


def future_labels(event_ns, end_time, horizons, queries):
    event_ns = np.asarray(event_ns, dtype=np.int64)
    require(np.all(event_ns[1:] >= event_ns[:-1]), "Eventos sin orden temporal")
    t = ns(end_time)
    labels = {}
    for hours in horizons:
        boundary = t + int(hours * 3600 * 1_000_000_000)
        valid = interval_covered(t, boundary, queries)
        count = int(np.searchsorted(event_ns, boundary, side="left") -
                    np.searchsorted(event_ns, t, side="left")) if valid else None
        labels[f"n_{hours}h"] = count
        labels[f"valid_{hours}h"] = valid
        labels[f"label_status_{hours}h"] = "cobertura_consulta_completa" if valid else "cobertura_incompleta"
    return labels


def build_windows(segments, ids, fs, events, sources, config):
    begin, end = UTCDateTime(config["signal_start_utc"]), UTCDateTime(config["signal_end_exclusive_utc"])
    length, stride = config["window_seconds"], config["stride_seconds"]
    require(length > 0 and stride > 0, "Ventana y desplazamiento deben ser positivos")
    event_ns = np.array([ns(t) for t in events["origin_utc"]], dtype=np.int64)
    samples, rows, discarded = [], [], []
    index = 0
    while begin + index * stride < end:
        start = begin + index * stride
        stop = start + length
        window_id = f"{config['pilot_id']}_{index:06d}"
        if stop > end:
            data, quality, paths = None, "fin_fuera_periodo_configurado", []
        else:
            data, quality, paths = extract_window(segments, ids, start, length, fs,
                                                  config["sample_alignment_tolerance"])
        if data is None:
            discarded.append({"window_id": window_id, "start_utc": str(start),
                              "end_exclusive_utc": str(stop), "reason": quality})
        else:
            labels = future_labels(event_ns, stop, config["future_hours"], sources["catalog_queries"])
            rows.append({"window_id": window_id, "network": config["network"], "station": config["station"],
                         "location": config["location"], "channels": json.dumps(config["channels"]),
                         "start_utc": str(start), "end_exclusive_utc": str(stop), "sampling_rate_hz": fs,
                         "first_sample_utc": str(start + grid_offset_seconds(segments, ids, start, length, fs)),
                         "last_sample_utc": str(start + grid_offset_seconds(segments, ids, start, length, fs) + (data.shape[1] - 1) / fs),
                         "sample_offset_seconds": grid_offset_seconds(segments, ids, start, length, fs),
                         "n_samples_per_component": data.shape[1], "n_components": len(ids),
                         "samples_path": config["dataset_dir"] + "/muestras.npy", "sample_index": len(samples),
                         "quality_status": quality, "units": "digital counts", "region": json.dumps(config["region"]),
                         "minimum_magnitude": config["minimum_magnitude"], "event_type": config["event_type"],
                         "original_waveform_files": json.dumps(paths), "stationxml_file": sources["stationxml"],
                         "catalog_files": json.dumps([q["file"] for q in sources["catalog_queries"]]), **labels})
            samples.append(data)
        index += 1
    require(bool(samples), "Ninguna ventana completa; consulte la auditoría de señales")
    windows = pd.DataFrame(rows)
    for h in config["future_hours"]:
        windows[f"n_{h}h"] = pd.array(windows[f"n_{h}h"], dtype="Int64")
    return np.stack(samples), windows, pd.DataFrame(discarded, columns=["window_id", "start_utc", "end_exclusive_utc", "reason"])


def validate_dataset(samples, windows, events, sources, config):
    require(len(windows) == len(samples), "Tabla y matriz no corresponden")
    require(not windows["window_id"].duplicated().any(), "IDs de ventanas repetidos")
    require(not events["event_id"].duplicated().any(), "IDs de terremotos repetidos")
    starts = np.array([ns(t) for t in windows["start_utc"]], dtype=np.int64)
    ends = np.array([ns(t) for t in windows["end_exclusive_utc"]], dtype=np.int64)
    event_times = np.array([ns(t) for t in events["origin_utc"]], dtype=np.int64)
    require(np.all(starts[1:] > starts[:-1]), "Orden temporal inválido")
    require(np.all(ends - starts == int(config["window_seconds"] * 1e9)), "Duración inválida")
    firsts = np.array([ns(t) for t in windows["first_sample_utc"]])
    lasts = np.array([ns(t) for t in windows["last_sample_utc"]])
    require(np.all(firsts >= starts) and np.all(lasts < ends), "Muestras fuera de [inicio, fin)")
    require(np.array_equal(windows["sample_index"], np.arange(len(samples))), "Índices de muestras inválidos")
    require(samples.shape[1] == len(config["channels"]), "Cantidad de canales inválida")
    require(np.all(windows["n_samples_per_component"] == samples.shape[2]), "Cantidad de muestras inválida")
    require(np.all(windows["window_id"].str.len() > 0), "IDs vacíos")
    require(samples.shape[2] == config["window_seconds"] * windows["sampling_rate_hz"].iloc[0], "L × fs inválido")
    # Verificación independiente exhaustiva: suma de predicados, sin searchsorted.
    for row_index, row in windows.iterrows():
        prior = -1
        for h in sorted(config["future_hours"]):
            hi = ends[row_index] + int(h * 3600 * 1e9)
            valid = interval_covered(ends[row_index], hi, sources["catalog_queries"])
            require(bool(row[f"valid_{h}h"]) == valid, "Bandera de cobertura incorrecta")
            value = row[f"n_{h}h"]
            if valid:
                expected = int(((event_times >= ends[row_index]) & (event_times < hi)).sum())
                require(value == expected, "Conteo no corresponde al catálogo")
                require(value >= prior, "Horizontes acumulativos no monótonos")
                prior = value
            else:
                require(pd.isna(value), "Etiqueta incompleta debe quedar vacía")
    return {"passed": True, "windows": len(windows), "shape": list(samples.shape),
            "dtype": str(samples.dtype), "sample_bytes": samples.nbytes,
            "labels_independently_recounted": len(windows) * len(config["future_hours"]),
            "checks": ["tamaños", "orden", "IDs únicos", "intervalos semiabiertos", "índices", "L por fs", "cobertura", "conteos por predicado", "monotonía"]}


def verify_sample_correspondence(samples, windows, segments, ids):
    """Compara todas las muestras guardadas con cortes independientes del original."""
    checked = 0
    for index, row in windows.iterrows():
        for component, trace_id in enumerate(ids):
            parts = []
            for segment in sorted(segments, key=lambda s: s.trace.stats.starttime.ns):
                tr, s = segment.trace, segment.trace.stats
                if tr.id != trace_id:
                    continue
                lo = max(0, int(np.ceil((ns(row.start_utc) - s.starttime.ns) * s.sampling_rate / 1e9 - 1e-6)))
                hi = min(s.npts, int(np.ceil((ns(row.end_exclusive_utc) - s.starttime.ns) * s.sampling_rate / 1e9 - 1e-6)))
                if hi > lo:
                    parts.append(tr.data[lo:hi])
            expected = np.concatenate(parts) if parts else np.array([])
            require(np.array_equal(samples[index, component], expected), "Muestras no corresponden al original")
            checked += len(expected)
    return checked
