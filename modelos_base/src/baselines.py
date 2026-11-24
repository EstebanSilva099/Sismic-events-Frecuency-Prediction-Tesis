"""Baselines de conteos: entradas anteriores a t y etiquetas [t, t+h)."""
from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import periodogram
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SECOND = 1_000_000_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def time_ns(values):
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True)).as_unit("ns").asi8


def load_data(base, config):
    folder = (base / config["dataset_dir"]).resolve()
    windows = pd.read_csv(folder / "ventanas.csv")
    events = pd.read_csv(folder / "terremotos_filtrados.csv")
    samples = np.load(folder / "muestras.npy", mmap_mode="r", allow_pickle=False)
    source_path = (base / config["source_manifest"]).resolve()
    source = json.loads(source_path.read_text(encoding="utf-8-sig"))
    validation = json.loads((base / config["data_validation"]).read_text(encoding="utf-8"))
    cfg = source["config"]
    require(validation["passed"] and sha256(folder / "muestras.npy") == validation["npy_sha256"], "Matriz distinta de la auditada")
    require(samples.ndim == 3 and len(samples) == len(windows), "Dimensiones incompatibles")
    require(np.array_equal(windows.sample_index, np.arange(len(samples))), "Índice de muestras inválido")
    require(not windows.window_id.duplicated().any() and not events.event_id.duplicated().any(), "IDs duplicados")
    require(np.isfinite(samples).all(), "Muestras no finitas")
    starts, ends = time_ns(windows.start_utc), time_ns(windows.end_exclusive_utc)
    require(np.all(np.diff(starts) > 0), "Ventanas fuera de orden")
    require(np.all(ends - starts == cfg["window_seconds"] * SECOND), "Duración incorrecta")
    require(np.all(windows.sampling_rate_hz == windows.sampling_rate_hz.iloc[0]), "Frecuencias diferentes")
    require(samples.shape[1] == len(cfg["channels"]), "Canales incompatibles")
    require(all(json.loads(c) == cfg["channels"] for c in windows.channels), "Orden de canales incompatible")
    require(samples.shape[2] == cfg["window_seconds"] * windows.sampling_rate_hz.iloc[0], "L por fs incorrecto")
    region = cfg["region"]
    require(events.latitude.between(region["min_latitude"], region["max_latitude"]).all(), "Latitud inválida")
    require(events.longitude.between(region["min_longitude"], region["max_longitude"]).all(), "Longitud inválida")
    require((events.magnitude >= cfg["minimum_magnitude"]).all(), "Magnitud fuera de selección")
    require((events.event_type == cfg["event_type"]).all(), "Tipo de evento fuera de selección")
    event_ns = np.sort(time_ns(events.origin_utc))
    coverage = [(int(time_ns([q["start_utc"]])[0]), int(time_ns([q["end_exclusive_utc"]])[0]))
                for q in source["catalog_queries"] if q.get("complete") is True]
    for h in config["horizons_hours"]:
        valid = windows[f"valid_{h}h"]
        require(valid.isin([True, False]).all(), "Cobertura no booleana")
        for i, (t, flag) in enumerate(zip(ends, valid)):
            covered = interval_covered(int(t), int(t + h * 3600 * SECOND), coverage)
            require(bool(flag) == covered, "Cobertura de etiqueta no corresponde a consultas")
            observed = windows.iloc[i][f"n_{h}h"]
            if covered:
                expected = ((event_ns >= t) & (event_ns < t + h * 3600 * SECOND)).sum()
                require(observed == expected, "Etiqueta no corresponde al catálogo original")
            else:
                require(pd.isna(observed), "Etiqueta sin cobertura debe estar vacía")
    return samples, windows, events, source, coverage


def interval_covered(start, end, intervals):
    cursor = start
    for lo, hi in sorted(intervals):
        if hi <= cursor:
            continue
        if lo > cursor:
            return False
        cursor = hi
        if cursor >= end:
            return True
    return False


def chronological_split(windows, horizon_hours, fractions=(1 / 3, 2 / 3), purge_hours=None):
    require(0 < fractions[0] < fractions[1] < 1, "Fronteras de partición inválidas")
    starts, ends = time_ns(windows.start_utc), time_ns(windows.end_exclusive_utc)
    begin, finish = int(starts.min()), int(ends.max())
    # Redondear hacia abajo a segundos, evitando residuos de coma flotante.
    cuts = [begin] + [begin + int((finish - begin) / SECOND * f) * SECOND for f in fractions] + [finish]
    purge = (horizon_hours if purge_hours is None else purge_hours) * 3600 * SECOND
    valid = windows[f"valid_{horizon_hours}h"].to_numpy(dtype=bool)
    labels = np.full(len(windows), "purgada", dtype=object)
    summary = []
    for name, lo, hi in zip(["train", "validation", "test"], cuts[:-1], cuts[1:]):
        mask = (starts >= lo) & (ends + purge <= hi) & valid
        labels[mask] = name
        summary.append({"split": name, "start_utc": pd.Timestamp(lo, tz="UTC").isoformat(),
                        "end_exclusive_utc": pd.Timestamp(hi, tz="UTC").isoformat(), "n": int(mask.sum())})
    return labels, summary, cuts


def signal_features(samples, fs, channels):
    """Descriptores calculados por ventana; ninguna estadística entre ventanas."""
    values, names = [], []
    bands = [(0, 1), (1, 5), (5, 10), (10, fs / 2 + 1e-9)]
    for c, channel in enumerate(channels):
        x = np.asarray(samples[:, c, :], dtype=np.float64)
        centered = x - x.mean(axis=1, keepdims=True)
        rms = np.sqrt(np.mean(centered ** 2, axis=1))
        peak = np.max(np.abs(centered), axis=1)
        freq, power = periodogram(centered, fs=fs, axis=1, window="hann", detrend=False)
        total = power.sum(axis=1)
        safe = np.maximum(total, np.finfo(float).tiny)
        columns = [np.log1p(rms), np.log1p(peak), np.log1p(np.ptp(x, axis=1)),
                   np.mean(np.signbit(centered[:, 1:]) != np.signbit(centered[:, :-1]), axis=1),
                   peak / np.maximum(rms, 1e-12), (power * freq).sum(axis=1) / safe]
        labels = ["log_rms", "log_peak", "log_ptp", "zero_crossing", "crest", "spectral_centroid"]
        for lo, hi in bands:
            columns.append(power[:, (freq >= lo) & (freq < hi)].sum(axis=1) / safe)
            labels.append(f"power_fraction_{lo:g}_{min(hi, fs / 2):g}Hz")
        values.extend(columns)
        names.extend(f"{channel}_{name}" for name in labels)
    features = np.column_stack(values)
    require(np.isfinite(features).all(), "Descriptores no finitos")
    return features, names


def feature_model(name, config):
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=config["ridge_alpha"]))
    if name == "poisson":
        return make_pipeline(StandardScaler(), PoissonRegressor(alpha=config["poisson_alpha"], max_iter=2000))
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=config["forest_trees"], min_samples_leaf=config["forest_min_samples_leaf"],
                                     random_state=config["seed"], n_jobs=2)
    raise ValueError(name)


def past_counts(event_ns, times, horizon_hours, coverage):
    begin = times - horizon_hours * 3600 * SECOND
    valid = np.array([interval_covered(int(a), int(b), coverage) for a, b in zip(begin, times)])
    counts = np.searchsorted(event_ns, times, side="left") - np.searchsorted(event_ns, begin, side="left")
    return np.where(valid, counts, np.nan)


def fit_catalog_ar1(event_ns, train_start, train_end, bin_seconds, coverage):
    """SARIMAX(1,0,0) sin estacionalidad/exógenas, sobre conteos NO solapados."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    require(interval_covered(train_start, train_end, coverage), "Catálogo incompleto para AR(1)")
    step = bin_seconds * SECOND
    edges = np.arange(train_start, train_end + 1, step, dtype=np.int64)
    require(edges[-1] == train_end and len(edges) >= 31, "Bloque AR(1) insuficiente o desalineado")
    counts = np.diff(np.searchsorted(event_ns, edges, side="left")).astype(float)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted = SARIMAX(counts, order=(1, 0, 0), trend="c", seasonal_order=(0, 0, 0, 0),
                         enforce_stationarity=True).fit(disp=False, maxiter=200)
    require(bool(fitted.mle_retvals["converged"]), "SARIMAX no convergió")
    params = dict(zip(fitted.param_names, map(float, fitted.params)))
    return {"params": params, "bin_seconds": bin_seconds, "train_start_ns": int(train_start),
            "train_end_ns": int(train_end), "training_bins": len(counts), "converged": True,
            "warnings": list(dict.fromkeys(str(w.message) for w in caught))}


def predict_catalog_ar1(model, event_ns, times, horizon_hours, coverage):
    step = model["bin_seconds"] * SECOND
    require(np.all((times - model["train_start_ns"]) % step == 0), "Orígenes fuera de la grilla AR(1)")
    require(np.all(times >= model["train_end_ns"]), "Predicción anterior al ajuste AR(1)")
    require(all(interval_covered(int(t - step), int(t), coverage) for t in times), "Historia AR(1) incompleta")
    last = np.searchsorted(event_ns, times, side="left") - np.searchsorted(event_ns, times - step, side="left")
    steps = horizon_hours * 3600 / model["bin_seconds"]
    require(steps == int(steps), "Horizonte AR(1) no entero")
    phi, intercept = model["params"]["ar.L1"], model["params"]["intercept"]
    current = last.astype(float)
    prediction = np.zeros(len(times))
    for _ in range(int(steps)):
        current = intercept + phi * current
        prediction += np.maximum(current, 0)
    return prediction


def metrics(y, prediction):
    from sklearn.metrics import mean_poisson_deviance
    require(len(y) > 0 and np.isfinite(prediction).all() and np.all(prediction >= 0), "Predicción inválida")
    error = prediction - y
    variance = np.sum((y - y.mean()) ** 2)
    return {"n": len(y), "mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error ** 2))),
            "bias": float(error.mean()), "r2": float(1 - np.sum(error ** 2) / variance) if variance > 0 else None,
            "poisson_deviance": float(mean_poisson_deviance(y, np.maximum(prediction, 1e-8))),
            "target_mean": float(y.mean()), "target_std": float(y.std())}
