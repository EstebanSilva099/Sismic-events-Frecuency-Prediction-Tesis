"""Desplazamientos descriptivos de etiquetas en las particiones ya conocidas."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def diagnose(name):
    folder = (ROOT / "transformer/resultados/transferencia_seislm" / name).resolve()
    assert folder.is_relative_to(ROOT)
    cfg = read(folder / "configuracion_utilizada.json")
    data = (ROOT / cfg["dataset_dir"]).resolve()
    assert data.is_relative_to(ROOT)
    with (data / "ventanas.csv").open(encoding="utf-8-sig", newline="") as handle:
        source = {r["window_id"]: r for r in csv.DictReader(handle)}
    rows = []
    for fold in cfg["folds"]:
        with (folder / f"particiones_{fold}.csv").open(encoding="utf-8-sig", newline="") as handle:
            parts = list(csv.DictReader(handle))
        for split in ["train", "validation"]:
            take = [r for r in parts if r["split"] == split]
            for h in cfg["horizons_hours"]:
                values = np.array([float(source[r["window_id"]][f"n_{h}h"]) for r in take])
                rows.append(dict(fold=fold, split=split, horizon_hours=h, origins=len(take),
                    first_origin=take[0]["end_exclusive_utc"], last_origin=take[-1]["end_exclusive_utc"],
                    mean=float(values.mean()), median=float(np.median(values)),
                    fraction_zero=float(np.mean(values == 0)),
                    percentile_95=float(np.quantile(values, .95)), maximum=float(values.max())))
    record = dict(scope="Known development labels only; overlapping targets are not independent events.",
        old_test_accessed=False, new_test_accessed=False, distributions=rows)
    (folder / "distribucion_train_validacion.json").write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8")
    print("fold,horas,media_train,media_validacion,mediana_train,ceros_validacion")
    for fold in cfg["folds"]:
        for h in cfg["horizons_hours"]:
            train = next(r for r in rows if (r["fold"], r["horizon_hours"], r["split"]) == (fold, h, "train"))
            val = next(r for r in rows if (r["fold"], r["horizon_hours"], r["split"]) == (fold, h, "validation"))
            print(f'{fold},{h},{train["mean"]:.4f},{val["mean"]:.4f},{train["median"]:.1f},{val["fraction_zero"]:.3f}')


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="transferencia_v1")
    diagnose(p.parse_args().run)
