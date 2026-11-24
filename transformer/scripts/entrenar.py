"""Ejecuta el prototipo SSL y sus controles sobre datos sísmicos auditados."""
import argparse
import copy
from datetime import datetime, timezone
import importlib.metadata
import platform
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
SHARED = BASE.parent / "modelos_base"
sys.path.insert(0, str(SHARED / "src"))
sys.path.insert(0, str(BASE / "src"))

import json
import numpy as np
import pandas as pd
import torch

from baselines import (load_data, chronological_split, metrics, past_counts, time_ns,
                       require, sha256, write_json)
from entrenamiento import fit_experiment, predict_checkpoint


def run(config_path, output=None, smoke=False):
    started = time.perf_counter()
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    require(config["purge_mode"] in ["per_horizon", "maximum_horizon"], "Purga desconocida")
    require(config["horizons_hours"] and all(h > 0 for h in config["horizons_hours"]), "Horizontes inválidos")
    if smoke:
        config = copy.deepcopy(config)
        config["pretraining"]["epochs"] = 1
        config["finetuning"]["epochs"] = 2
        config["finetuning"]["patience"] = 2
        config["evaluate_test"] = False
        config["evaluation_status"] = "prueba_integracion_datos_reales_subconjunto_no_comparacion_cientifica"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = Path(output).resolve() if output else BASE / "resultados" / ("smoke_" + stamp if smoke else "piloto_" + stamp)
    require(output.is_relative_to(BASE / "resultados"), "La salida debe quedar dentro de transformer/resultados")
    require(not output.exists(), "La salida ya existe; usar otra carpeta para preservar resultados")
    output.mkdir(parents=True)
    write_json(output / "estado.json", {"status": "en_ejecucion"})
    try:
        samples, windows, events, source, coverage = load_data(BASE, config)
        fs = float(windows.sampling_rate_hz.iloc[0])
        channels = source["config"]["channels"]
        require(len(channels) == 3, "El modelo requiere tres componentes")
        scores, predictions, partitions, statuses = [], [], [], []
        event_ns = np.sort(time_ns(events.origin_utc))
        times = time_ns(windows.end_exclusive_utc)
        for h in config["horizons_hours"]:
            purge = max(config["horizons_hours"]) if config["purge_mode"] == "maximum_horizon" else h
            split, summary, _ = chronological_split(windows, h, config["split_fractions"], purge)
            status = {"horizon_hours": h, "purge_hours": purge, "splits": summary}
            statuses.append(status)
            part = windows[["window_id", "start_utc", "end_exclusive_utc"]].copy()
            part["horizon_hours"], part["split"], part["purge_hours"] = h, split, purge
            part["used_for_fit"], part["used_for_validation"] = False, False
            partitions.append(part)
            if any(s["n"] < config["minimum_windows_per_split"] for s in summary):
                status.update(status="no_evaluable_datos_insuficientes", artifacts=[])
                print(f"{h} h: no evaluable después de purga {[s['n'] for s in summary]}", flush=True)
                continue
            train, val, test = [np.flatnonzero(split == label) for label in ["train", "validation", "test"]]
            if smoke:
                train, val = train[:32], val[:16]
            part.loc[train, "used_for_fit"] = True
            part.loc[val, "used_for_validation"] = True
            y = windows[f"n_{h}h"].to_numpy(dtype=float)
            print(f"{h} h: train={len(train)}, validation={len(val)}; SSL + control + LSTM", flush=True)
            results, pretrained, ssl_history = fit_experiment(samples, y, train, val, fs, config)
            folder = output / f"h{h}"
            folder.mkdir()
            pretrained.update(horizon_hours=h, channels=channels, seed=config["seed"], training_windows=len(train))
            torch.save(pretrained, folder / "pretraining.pt")
            write_json(folder / "pretraining_historia.json", ssl_history)
            status.update(status="prueba_integracion" if smoke else "piloto_exploratorio",
                          training_windows_used=len(train), validation_windows_used=len(val), artifacts=[])
            for name, (checkpoint, history, val_pred) in results.items():
                checkpoint.update(horizon_hours=h, channels=channels, seed=config["seed"],
                                  evaluation_status=config["evaluation_status"], training_windows=len(train))
                path = folder / f"{name}.pt"
                torch.save(checkpoint, path)
                reloaded = torch.load(path, map_location="cpu", weights_only=True)
                np.testing.assert_allclose(predict_checkpoint(reloaded, samples[val[:3]], fs, channels),
                                           val_pred[:3], rtol=1e-5, atol=1e-6)
                write_json(folder / f"{name}_historia.json", history)
                evaluated = [("validation", val, val_pred)]
                if config.get("evaluate_test", False):
                    evaluated.append(("test", test, predict_checkpoint(reloaded, samples[test], fs, channels)))
                for split_name, ids, pred in evaluated:
                    record(scores, predictions, windows, times, y, ids, pred, h, name, "ondas", split_name)
                status["artifacts"].append({"name": name, "path": path.relative_to(output).as_posix(),
                    "sha256": sha256(path), "reload_verified": True, "best_epoch": checkpoint["best_epoch"]})
            evaluation_ids = [("validation", val)]
            if config.get("evaluate_test", False):
                evaluation_ids.append(("test", test))
            for split_name, ids in evaluation_ids:
                for name, family, pred in [
                    ("persistencia", "catalogo", past_counts(event_ns, times[ids], h, coverage)),
                    ("media", "sin_covariables", np.full(len(ids), y[train].mean()))
                ]:
                    record(scores, predictions, windows, times, y, ids, pred, h, name, family, split_name)
            write_json(output / "horizontes.json", statuses)
        pd.DataFrame(scores).to_csv(output / "metricas.csv", index=False)
        if predictions:
            pd.concat(predictions, ignore_index=True).to_csv(output / "predicciones.csv", index=False)
        pd.concat(partitions, ignore_index=True).to_csv(output / "particiones.csv", index=False)
        write_json(output / "horizontes.json", statuses)
        write_json(output / "configuracion_utilizada.json", config)
        data_dir = (BASE / config["dataset_dir"]).resolve()
        code_paths = sorted((BASE / "src").glob("*.py")) + sorted((BASE / "scripts").glob("*.py"))
        code_paths += [SHARED / "src" / "baselines.py", SHARED / "src" / "recurrentes.py"]
        write_json(output / "procedencia.json", {
            "data": {name: sha256(data_dir / name) for name in ["muestras.npy", "ventanas.csv", "terremotos_filtrados.csv"]},
            "source_manifest_sha256": sha256(BASE / config["source_manifest"]),
            "data_validation_sha256": sha256(BASE / config["data_validation"]),
            "code": {p.relative_to(BASE.parent).as_posix(): sha256(p) for p in code_paths},
            "python": platform.python_version(), "platform": platform.platform(), "device": "cpu",
            "packages": {name: importlib.metadata.version(name) for name in ["numpy", "pandas", "scipy", "torch", "scikit-learn"]},
            "source": "https://arxiv.org/abs/2410.15765",
            "implementation": "compact_seislm_inspired_not_official_checkpoint_compatible",
            "smoke": smoke, "test_evaluated": config.get("evaluate_test", False)})
        lines = ["# Primera implementación del Transformer", "", f"Estado: {config['evaluation_status']}.", "",
            "Encoder compacto inspirado en SeisLM; no reproduce sus pesos, arquitectura completa ni resultados.",
            "Preentrenamiento solo con ventanas de entrenamiento y sin etiquetas. Época de ajuste elegida por MAE de validación.",
            "", "| Horizonte | Modelo | MAE validación | RMSE validación |", "|---|---|---:|---:|"]
        for row in scores:
            if row["split"] == "validation" and row["subset"] == "todas":
                lines.append(f"| {row['horizon_hours']} h | {row['model']} | {row['mae']:.4f} | {row['rmse']:.4f} |")
        lines += ["", "El piloto de un día y las etiquetas solapadas no permiten concluir superioridad ni generalización.",
                  "En modo smoke solo se usan las primeras 32 ventanas de train y 16 de validación por horizonte.",
                  "El horizonte de 24 h se omite si la purga deja bloques insuficientes.",
                  "Consultar particiones.csv para saber qué ventanas se utilizaron efectivamente.",
                  "La comparación final exige ampliar los datos y reservar un nuevo periodo de prueba."]
        (output / "resumen.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        write_json(output / "estado.json", {"status": "completado", "seconds": round(time.perf_counter() - started, 3),
            "evaluation_status": config["evaluation_status"], "test_evaluated": config.get("evaluate_test", False),
            "forecast_checkpoints": sum(len(s["artifacts"]) for s in statuses)})
    except Exception as exc:
        write_json(output / "estado.json", {"status": "fallido", "error": str(exc)})
        raise
    print(f"Resultados: {output}", flush=True)
    return output


def record(scores, predictions, windows, times, y, ids, prediction, horizon, name, family, split):
    # Panel adicional de etiquetas con intervalos disjuntos; no implica independencia sísmica.
    disjoint, next_time = [], -1
    for j, i in enumerate(ids):
        if times[i] >= next_time:
            disjoint.append(j)
            next_time = times[i] + horizon * 3600 * 1_000_000_000
    for subset, positions in [("todas", np.arange(len(ids))), ("objetivos_no_solapados", np.asarray(disjoint))]:
        scores.append({"horizon_hours": horizon, "model": name, "input_family": family, "split": split,
                       "subset": subset, **metrics(y[ids[positions]], prediction[positions])})
    predictions.append(pd.DataFrame({"window_id": windows.window_id.iloc[ids].to_numpy(),
        "end_exclusive_utc": windows.end_exclusive_utc.iloc[ids].to_numpy(), "horizon_hours": horizon,
        "model": name, "input_family": family, "split": split, "observed": y[ids], "predicted": prediction}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=BASE / "configuracion/piloto.json")
    parser.add_argument("--output", type=Path, help="Carpeta nueva dentro de transformer/resultados")
    parser.add_argument("--smoke", action="store_true", help="Integración reducida con datos reales; sin evaluar test")
    args = parser.parse_args()
    run(args.config.resolve(), args.output, args.smoke)
