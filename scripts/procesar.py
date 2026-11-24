"""Construye, valida y grafica el conjunto piloto sin acceso a la red."""
import argparse
import importlib.metadata
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "resultados" / ".matplotlib"))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sismos.archivos import project_path, read_json, write_json, sha256, utc_now
from sismos.procesamiento import (load_signals, inspect_stationxml, normalize_catalog,
                                 build_windows, validate_dataset, verify_originals, require, verify_sample_correspondence)
from sismos.graficas import plot_day, plot_windows, plot_labels


def main(config_path):
    config = read_json(project_path(config_path))
    output = project_path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    dataset = project_path(config["dataset_dir"])
    dataset.mkdir(parents=True, exist_ok=True)
    sources = read_json(project_path(config["raw_dir"]) / "fuentes.json")
    # Se puede cambiar el procesamiento, pero no atribuir datos de otra selección.
    for key in ("network", "station", "location", "channels", "signal_start_utc", "signal_end_exclusive_utc"):
        require(config[key] == sources["config"][key], f"La selección {key} cambió: ejecute descargar.py con otra carpeta")
    manifest = verify_originals(sources, config["raw_dir"])
    segments, ids, fs, signal_audit = load_signals(sources["waveforms"], config)
    signal_audit["station_metadata"] = inspect_stationxml(sources["stationxml"], config, fs)
    signal_audit["units_decision"] = "Cuentas digitales: StationXML se inspecciona, no se aplica corrección de respuesta."
    write_json(output / "auditoria_senales.json", signal_audit)
    all_events, events, catalog_audit = normalize_catalog(sources["catalog_queries"], config)
    all_events.to_csv(dataset / "catalogo_normalizado.csv", index=False)
    events.to_csv(dataset / "terremotos_filtrados.csv", index=False)
    write_json(output / "auditoria_catalogo.json", catalog_audit)
    samples, windows, discarded = build_windows(segments, ids, fs, events, sources, config)
    np.save(dataset / "muestras.npy", samples, allow_pickle=False)
    windows.to_csv(dataset / "ventanas.csv", index=False)
    discarded.to_csv(dataset / "descartes.csv", index=False)
    # Recarga el artefacto escrito: se valida también serialización y tamaño.
    saved = np.load(dataset / "muestras.npy", mmap_mode="r", allow_pickle=False)
    saved_windows = pd.read_csv(dataset / "ventanas.csv", dtype={f"n_{h}h": "Int64" for h in config["future_hours"]})
    validation = validate_dataset(saved, saved_windows, events, sources, config)
    validation["samples_compared_to_originals"] = verify_sample_correspondence(saved, saved_windows, segments, ids)
    validation["npy_file_bytes"] = (dataset / "muestras.npy").stat().st_size
    validation["npy_sha256"] = sha256(dataset / "muestras.npy")
    write_json(output / "validacion.json", validation)
    write_json(output / "configuracion_utilizada.json", config)
    versions = {name: importlib.metadata.version(name) for name in ["obspy", "numpy", "pandas", "matplotlib", "scipy", "requests"]}
    write_json(output / "entorno.json", {"python": sys.version, "packages": versions})
    summary = {"created_utc": utc_now(), "pilot_id": config["pilot_id"], "sampling_rate_hz": fs,
               "accepted_windows": len(windows), "discarded_windows": len(discarded), "shape": list(samples.shape),
               "catalog": catalog_audit, "downloaded_bytes": manifest["bytes_received"],
               "label_ranges": {f"n_{h}h": {"min": int(windows[f"n_{h}h"].min()) if windows[f"valid_{h}h"].any() else None,
                                             "max": int(windows[f"n_{h}h"].max()) if windows[f"valid_{h}h"].any() else None,
                                             "valid": int(windows[f"valid_{h}h"].sum())} for h in config["future_hours"]}}
    write_json(output / "resumen.json", summary)
    plots = output / "graficas"
    plots.mkdir(exist_ok=True)
    for name, fig in [("registro_diario", plot_day(segments, ids, config)),
                      ("ventanas_reales", plot_windows(samples, windows, config["channels"])),
                      ("conteos_futuros", plot_labels(windows, config))]:
        fig.savefig(plots / f"{name}.png")
        fig.savefig(plots / f"{name}.pdf")
        plt.close(fig)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configuracion/pilotos/ci_gsc_20190304.json")
    main(parser.parse_args().config)
