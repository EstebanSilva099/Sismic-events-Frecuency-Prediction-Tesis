"""Diagnosticos descriptivos pareados; no cambian seleccion ni abren test."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def analyze(name, repetitions=2000):
    folder = (ROOT / "transformer/resultados/transferencia_seislm" / name).resolve()
    assert folder.is_relative_to(ROOT)
    assert read(folder / "estado.json")["status"] == "completado"
    assert read(folder / "auditoria_entrega.json")["passed"]
    cfg = read(folder / "configuracion_utilizada.json")
    assert not cfg["integration"]
    selected = read(folder / "seleccion.json")
    primary = selected["primary_model"]
    matched = selected["winners_by_arm"]["pretrained"] + "__random"
    tuned = selected["winners_by_arm"]["random"] + "__random"
    references = list(dict.fromkeys([
        "same_train_mean", "same_train_median", "lstm_matched", matched, tuned,
    ]))
    names = set(references + [primary])
    # Grain: model, fold, seed, horizon, forecast origin. Reject expanded joins.
    errors = {m: {} for m in names}
    targets = {}
    dates = {}
    for path in sorted((folder / "pronosticos").glob("*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                model = row["model"]
                if model not in names:
                    continue
                key = (row["fold"], int(row["seed"]), int(row["horizon_hours"]), row["window_id"])
                assert key not in errors[model], (model, key)
                observed = float(row["observed"])
                if key in targets:
                    assert targets[key] == observed
                targets[key] = observed
                dates[key] = row["end_exclusive_utc"][:10]
                errors[model][key] = abs(float(row["predicted"]) - observed)
    keys = set(errors[primary])
    assert all(set(values) == keys for values in errors.values())
    assert {k[1] for k in keys} == set(cfg["seeds"])
    paired = []
    block_results = []
    for ref in references:
        for horizon in cfg["horizons_hours"]:
            for fold in cfg["folds"]:
                for seed in cfg["seeds"]:
                    take = [k for k in keys if k[:3] == (fold, seed, horizon)]
                    assert take
                    a = float(np.mean([errors[primary][k] for k in take]))
                    b = float(np.mean([errors[ref][k] for k in take]))
                    paired.append(dict(candidate=primary, reference=ref, fold=fold, seed=seed,
                        horizon_hours=horizon, origins=len(take), mae_candidate=a,
                        mae_reference=b, relative_reduction_percent=100 * (b-a) / b,
                        improves=a < b))
            # Average errors across seeds at each origin, then aggregate by UTC day.
            by_origin = defaultdict(list)
            for k in sorted(keys):
                if k[2] == horizon:
                    by_origin[(k[0], k[3])].append(k)
            daily = defaultdict(lambda: np.zeros(3, dtype=np.float64))
            for (fold, _), origin_keys in by_origin.items():
                assert len(origin_keys) == len(cfg["seeds"])
                assert len({dates[k] for k in origin_keys}) == 1
                daily[(fold, dates[origin_keys[0]])] += [
                    np.mean([errors[primary][k] for k in origin_keys]),
                    np.mean([errors[ref][k] for k in origin_keys]), 1,
                ]
            arrays = [np.stack([v for (f, day), v in sorted(daily.items()) if f == fold])
                      for fold in cfg["folds"]]
            actual = np.sum([arr.sum(axis=0) for arr in arrays], axis=0)
            for block_days in [2, 3]:
                rng = np.random.default_rng(20261119)
                replicates = np.zeros((repetitions, 3), dtype=np.float64)
                for arr in arrays:
                    n = len(arr)
                    starts = rng.integers(0, n, size=(repetitions, (n + block_days - 1)//block_days))
                    ids = ((starts[..., None] + np.arange(block_days)) % n).reshape(repetitions, -1)[:, :n]
                    replicates += arr[ids].sum(axis=1)
                reductions = 100 * (replicates[:, 1] - replicates[:, 0]) / replicates[:, 1]
                delta = (replicates[:, 0] - replicates[:, 1]) / replicates[:, 2]
                lo, hi = np.quantile(reductions, [.025, .975])
                dlo, dhi = np.quantile(delta, [.025, .975])
                block_results.append(dict(candidate=primary, reference=ref, horizon_hours=horizon,
                    block_days=block_days, bootstrap_repetitions=repetitions,
                    mae_candidate=actual[0]/actual[2], mae_reference=actual[1]/actual[2],
                    relative_reduction_percent=100*(actual[1]-actual[0])/actual[1],
                    reduction_interval_low=lo, reduction_interval_high=hi,
                    delta_mae_interval_low=dlo, delta_mae_interval_high=dhi,
                    distinct_origins=int(actual[2]), unique_utc_days=len(daily),
                    exploratory_unadjusted=True))
    for filename, rows in [("comparaciones_por_fold_semilla.csv", paired),
                           ("sensibilidad_bloques_dias.csv", block_results)]:
        with (folder/filename).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = ["# Estabilidad descriptiva de la diferencia de MAE", "",
        "La seleccion principal permanece fijada en seleccion.json. Este diagnostico se calculo despues de entrenar; "
        "no selecciona candidatos ni modifica el criterio. Usa exclusivamente los origenes de validacion ya conocidos.", "",
        "| Referencia | Horizonte | Corridas con menor MAE | Reduccion media | Intervalo descriptivo 95%, bloques 2 dias |",
        "|---|---:|---:|---:|---:|"]
    for ref in references:
        for h in cfg["horizons_hours"]:
            items = [r for r in paired if r["reference"] == ref and r["horizon_hours"] == h]
            b = next(r for r in block_results if r["reference"] == ref and r["horizon_hours"] == h and r["block_days"] == 2)
            lines.append(f'| {ref} | {h} h | {sum(r["improves"] for r in items)}/{len(items)} | '
                f'{b["relative_reduction_percent"]:+.2f}% | [{b["reduction_interval_low"]:+.2f}%, {b["reduction_interval_high"]:+.2f}%] |')
    lines += ["", "Una reduccion positiva favorece al candidato. Las semillas comparten fechas y no son nueve periodos independientes.", "",
        "El remuestreo circular conserva bloques consecutivos de dos dias dentro de cada fold; primero se promedian "
        "los errores de las semillas en cada origen. Se recalcula el cociente de sumas de errores en 2.000 replicas, "
        "sin promediar porcentajes diarios ni tratar las ventanas solapadas como independientes. "
        "El archivo sensibilidad_bloques_dias.csv incluye bloques de tres dias como sensibilidad.", "",
        "Estos intervalos son exploratorios: no corrigen la seleccion de configuracion, parada temprana, multiples "
        "comparaciones ni el uso repetido de las fechas de desarrollo. Solo hay tres folds cortos de una estacion; "
        "dos o tres dias pueden no cubrir toda la dependencia temporal. Un intervalo favorable no confirma "
        "generalizacion ni descarta solapamiento con el preentrenamiento externo.", "",
        "Los baselines antiguos conservan sus entrenamientos originales; el control aleatorio nuevo coincide "
        "en arquitectura congelada, cabeza y presupuesto. La procedencia completa y las diferencias de entrenamiento "
        "estan documentadas en LEER_RESULTADOS.md. El test anterior y la reserva nueva no se evaluaron aqui.", ""]
    (folder / "ESTABILIDAD_PAREADA.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Comparaciones verificadas: {len(paired)} pares y {len(block_results)} sensibilidades; seleccion intacta.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="transferencia_v1")
    analyze(parser.parse_args().run)
