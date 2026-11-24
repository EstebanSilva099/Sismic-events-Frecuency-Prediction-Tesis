"""Entrena referencias reproducibles con purga temporal y artefactos recargables."""
import argparse
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))

import joblib
import numpy as np
import pandas as pd
from baselines import (load_data, chronological_split, signal_features, feature_model, past_counts,
                       fit_catalog_ar1, predict_catalog_ar1, metrics, time_ns, write_json, sha256, require)


def run(config_path):
    started = time.perf_counter()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output = (BASE / config["output_dir"]).resolve()
    require(output.is_relative_to(BASE), "Resultados deben quedar dentro de modelos_base")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "estado.json", {"status": "en_ejecucion"})
    require(config["purge_mode"] in ["per_horizon", "maximum_horizon"], "Modo de purga inválido")
    require(config["sarimax_order"] == [1, 0, 0], "Este baseline implementa SARIMAX(1,0,0)")
    samples, windows, events, source, coverage = load_data(BASE, config)
    fs = float(windows.sampling_rate_hz.iloc[0])
    features, names = signal_features(samples, fs, source["config"]["channels"])
    pd.DataFrame(features, columns=names).assign(window_id=windows.window_id).to_csv(output / "atributos.csv", index=False)
    write_json(output / "atributos.json", {"names": names, "units": "Atributos de cuentas digitales; frecuencias en Hz", "fit_scope": "cada ventana por separado"})
    event_ns = np.sort(time_ns(events.origin_utc))
    times = time_ns(windows.end_exclusive_utc)
    scores, predictions, split_tables, statuses = [], [], [], []
    for h in config["horizons_hours"]:
        purge = max(config["horizons_hours"]) if config["purge_mode"] == "maximum_horizon" else h
        split, summary, cuts = chronological_split(windows, h, config["split_fractions"], purge)
        part = windows[["window_id", "start_utc", "end_exclusive_utc"]].copy()
        part["horizon_hours"], part["split"], part["purge_hours"] = h, split, purge
        split_tables.append(part)
        status = {"horizon_hours": h, "purge_hours": purge, "splits": summary}
        statuses.append(status)
        if any(s["n"] < config["minimum_windows_per_split"] for s in summary):
            status.update(status="no_evaluable_datos_insuficientes", reason="No hay tres bloques con suficientes ventanas después de la purga. No se ajustó ni se puntuó este horizonte.")
            print(f"{h} h: no evaluable; n={','.join(str(s['n']) for s in summary)}", flush=True)
            continue
        y = windows[f"n_{h}h"].to_numpy(dtype=float)
        train, val, test = [np.flatnonzero(split == name) for name in ["train", "validation", "test"]]
        require(np.isfinite(y[np.r_[train, val, test]]).all(), "Etiquetas faltantes en partición")
        status.update(status="piloto_exploratorio", models=[])
        horizon_dir = output / f"h{h}"
        horizon_dir.mkdir(exist_ok=True)
        reference = float(y[train].mean())
        for name in config["models"]:
            t0 = time.perf_counter()
            family = "ondas"
            artifact = horizon_dir / f"{name}.joblib"
            if name == "media":
                model = {"mean": reference, "horizon_hours": h}
                pred = np.full(len(windows), reference)
                family = "sin_covariables"
            elif name == "persistencia":
                model = {"horizon_hours": h, "interval": "[t-h,t)", "catalog_assumption": "retrospectivo_sin_latencia"}
                pred = past_counts(event_ns, times, h, coverage)
                family = "catalogo"
            elif name == "sarimax":
                model = fit_catalog_ar1(event_ns, cuts[0], cuts[1], config["sarimax_bin_seconds"], coverage)
                pred = np.full(len(windows), np.nan)
                eval_ids = np.r_[val, test]
                pred[eval_ids] = predict_catalog_ar1(model, event_ns, times[eval_ids], h, coverage)
                family = "catalogo"
            elif name in ["lstm", "gru"]:
                import torch
                from recurrentes import fit_rnn, predict_checkpoint
                pred, model, history = fit_rnn(name, samples, y, train, val, config)
                artifact = horizon_dir / f"{name}.pt"
                torch.save(model, artifact)
                reloaded = torch.load(artifact, map_location="cpu", weights_only=True)
                np.testing.assert_allclose(predict_checkpoint(reloaded, samples[test[:3]]), pred[test[:3]], rtol=1e-5, atol=1e-6)
                write_json(horizon_dir / f"{name}_historia.json", history)
            else:
                model = feature_model(name, config)
                if name == "poisson" and not np.any(y[train] > 0):
                    raise ValueError("Poisson requiere al menos un conteo positivo en entrenamiento")
                model.fit(features[train], y[train])
                pred = np.maximum(model.predict(features), 0)
            if name not in ["lstm", "gru"]:
                joblib.dump(model, artifact)
                reloaded = joblib.load(artifact)
                if name in ["ridge", "poisson", "random_forest"]:
                    np.testing.assert_allclose(np.maximum(reloaded.predict(features[test]), 0), pred[test])
                elif name == "sarimax":
                    np.testing.assert_allclose(predict_catalog_ar1(reloaded, event_ns, times[test], h, coverage), pred[test])
                elif name == "media":
                    require(reloaded["mean"] == reference, "Media serializada diferente")
                else:
                    np.testing.assert_allclose(past_counts(event_ns, times[test], reloaded["horizon_hours"], coverage), pred[test])
            for split_name, ids in [("validation", val), ("test", test)]:
                # Panel secundario con intervalos objetivo disjuntos dentro del bloque.
                independent, next_time = [], -1
                for i in ids:
                    if times[i] >= next_time:
                        independent.append(i)
                        next_time = times[i] + h * 3600 * 1_000_000_000
                for subset, selected in [("todas", ids), ("objetivos_no_solapados", np.array(independent))]:
                    result = metrics(y[selected], pred[selected])
                    mean_mae = np.mean(np.abs(y[selected] - reference))
                    result["mae_skill_vs_train_mean"] = float(1 - result["mae"] / mean_mae) if mean_mae > 0 else None
                    scores.append({"horizon_hours": h, "model": name, "input_family": family, "split": split_name, "subset": subset, **result})
                predictions.append(pd.DataFrame({"window_id": windows.window_id.iloc[ids].to_numpy(),
                                                "end_exclusive_utc": windows.end_exclusive_utc.iloc[ids].to_numpy(),
                                                "horizon_hours": h, "model": name, "input_family": family,
                                                "split": split_name, "observed": y[ids], "predicted": pred[ids]}))
            status["models"].append({"name": name, "artifact": artifact.relative_to(output).as_posix(),
                                     "sha256": sha256(artifact), "seconds": round(time.perf_counter() - t0, 3),
                                     "reload_verified": True})
            print(f"{h} h / {name}: entrenado, evaluado y recargado", flush=True)
    score_table = pd.DataFrame(scores)
    score_table.to_csv(output / "metricas.csv", index=False)
    if predictions:
        pd.concat(predictions, ignore_index=True).to_csv(output / "predicciones.csv", index=False)
    pd.concat(split_tables, ignore_index=True).to_csv(output / "particiones.csv", index=False)
    write_json(output / "horizontes.json", statuses)
    write_json(output / "configuracion_utilizada.json", config)
    folder = (BASE / config["dataset_dir"]).resolve()
    write_json(output / "procedencia.json", {
        "data": {name: sha256(folder / name) for name in ["muestras.npy", "ventanas.csv", "terremotos_filtrados.csv"]},
        "source_manifest_sha256": sha256(BASE / config["source_manifest"]),
        "code": {p.relative_to(BASE).as_posix(): sha256(p) for sub in ["src", "scripts"] for p in (BASE / sub).glob("*.py")},
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in ["numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "torch", "joblib", "obspy"]},
        "caveats": ["Un día, una estación; no es evidencia de generalización.", "Catálogo retrospectivo; sin reconstrucción de latencias.",
                    "Purga por horizonte: cada h es un experimento independiente.", "Etiquetas vecinas correlacionadas; no hay intervalos de confianza IID.",
                    "Parámetros tabulares prefijados; época recurrente elegida solo en validación.", "No se elige un ganador con el test."]})
    lines = ["# Ejecución de los modelos base", "", "Estado: **piloto exploratorio, no baseline definitivo de la tesis**.", "",
             "La evaluación usa tres bloques cronológicos iguales y purga por horizonte. Las predicciones de catálogo suponen disponibilidad retrospectiva por hora de origen.", "",
             "| Horizonte | Entrenamiento | Validación | Prueba | Estado |", "|---|---:|---:|---:|---|"]
    for s in statuses:
        counts = [x["n"] for x in s["splits"]]
        lines.append(f"| {s['horizon_hours']} h | {counts[0]} | {counts[1]} | {counts[2]} | {s['status']} |")
    lines += ["", "## Error de prueba (ventanas cada minuto)", "", "No son observaciones independientes ni comparaciones entre horizontes equivalentes.", "",
              "| Horizonte | Modelo | MAE | RMSE |", "|---|---|---:|---:|"]
    for row in scores:
        if row["split"] == "test" and row["subset"] == "todas":
            lines.append(f"| {row['horizon_hours']} h | {row['model']} | {row['mae']:.4f} | {row['rmse']:.4f} |")
    lines += ["", "Consultar `metricas.csv` para el panel de objetivos no solapados: con 6 h solo queda uno por bloque. No se puede concluir superioridad de un modelo.",
              "", "`predicciones.csv` contiene resultados por ventana; `particiones.csv`, todas las inclusiones y purgas. Los modelos guardados se recargaron y verificaron.",
              "", "El horizonte de 24 h necesita más días. Para una comparación conjunta de horizontes, usar `purge_mode=maximum_horizon` sobre un periodo ampliado."]
    (output / "resumen_ejecucion.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(output / "estado.json", {"status": "completado", "evaluation_status": config["evaluation_status"],
                                       "seconds": round(time.perf_counter() - started, 3), "trained_artifacts": sum(len(s.get("models", [])) for s in statuses)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=BASE / "configuracion/piloto.json")
    args = parser.parse_args()
    run(args.config.resolve())
