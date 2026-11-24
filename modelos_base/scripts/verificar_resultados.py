"""Verifica artefactos guardados, separación temporal y errores exportados."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))
from baselines import sha256, require, write_json, time_ns


def main(folder):
    config = json.loads((folder / "configuracion_utilizada.json").read_text(encoding="utf-8"))
    provenance = json.loads((folder / "procedencia.json").read_text(encoding="utf-8"))
    horizons = json.loads((folder / "horizontes.json").read_text(encoding="utf-8"))
    state = json.loads((folder / "estado.json").read_text(encoding="utf-8"))
    require(state["status"] == "completado", "Ejecución incompleta")
    for name, digest in provenance["data"].items():
        require(sha256(BASE / config["dataset_dir"] / name) == digest, f"Datos modificados: {name}")
    for name, digest in provenance["code"].items():
        require(sha256(BASE / name) == digest, f"Código de entrenamiento modificado: {name}")
    require(sha256(BASE / config["source_manifest"]) == provenance["source_manifest_sha256"], "Procedencia modificada")
    pred = pd.read_csv(folder / "predicciones.csv")
    scores = pd.read_csv(folder / "metricas.csv")
    parts = pd.read_csv(folder / "particiones.csv")
    require(not pred.duplicated(["horizon_hours", "model", "window_id"]).any(), "Predicciones duplicadas")
    require(np.isfinite(pred.predicted).all() and (pred.predicted >= 0).all(), "Predicción inválida")
    checked = 0
    for horizon in horizons:
        h = horizon["horizon_hours"]
        if horizon["status"] == "no_evaluable_datos_insuficientes":
            require(not (pred.horizon_hours == h).any(), "Se publicaron predicciones de un horizonte bloqueado")
            require(not (scores.horizon_hours == h).any(), "Se publicaron métricas de un horizonte bloqueado")
            continue
        hp = parts.loc[parts.horizon_hours == h]
        for split in horizon["splits"]:
            selected = hp.loc[hp.split == split["split"]]
            require(len(selected) == split["n"], "Conteo de partición diferente")
            starts, ends = time_ns(selected.start_utc), time_ns(selected.end_exclusive_utc)
            lo, hi = time_ns([split["start_utc"], split["end_exclusive_utc"]])
            require(np.all(starts >= lo) and np.all(ends + horizon["purge_hours"] * 3600 * 10**9 <= hi), "Fuga temporal")
        for model in horizon["models"]:
            require(sha256(folder / model["artifact"]) == model["sha256"], "Modelo modificado")
            require(model["reload_verified"], "Modelo sin comprobación de recarga")
            checked += 1
            for split_name in ["validation", "test"]:
                rows = pred.loc[(pred.horizon_hours == h) & (pred.model == model["name"]) & (pred.split == split_name)]
                require(set(rows.window_id) == set(hp.loc[hp.split == split_name, "window_id"]), "IDs de evaluación diferentes")
                reference = pd.read_csv(BASE / config["dataset_dir"] / "ventanas.csv", usecols=["window_id", f"n_{h}h"]).set_index("window_id")
                np.testing.assert_array_equal(rows.observed, reference.loc[rows.window_id, f"n_{h}h"])
                error = rows.predicted.to_numpy() - rows.observed.to_numpy()
                score = scores.loc[(scores.horizon_hours == h) & (scores.model == model["name"]) & (scores.split == split_name) & (scores.subset == "todas")].iloc[0]
                np.testing.assert_allclose([np.abs(error).mean(), np.sqrt((error ** 2).mean())], [score.mae, score.rmse], atol=1e-12)
    require(checked == state["trained_artifacts"], "Cantidad de artefactos diferente")
    write_json(folder / "verificacion_resultados.json", {"passed": True, "artifacts_verified": checked,
               "prediction_rows": len(pred), "metric_rows": len(scores), "checks": ["hashes_datos_codigo_modelos", "limites_temporales",
               "mismos_ids_por_modelo", "etiquetas_guardadas", "MAE_RMSE_recalculados", "sin_metricas_horizontes_no_evaluables"]})
    print(f"Verificación correcta: {checked} artefactos, {len(pred)} predicciones, {len(scores)} filas de métricas")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resultados", type=Path, default=BASE / "resultados/piloto_20190304")
    main(parser.parse_args().resultados.resolve())
