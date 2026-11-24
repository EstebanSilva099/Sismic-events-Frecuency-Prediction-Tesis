"""Gráficas de datos reales; la envolvente diaria sólo reduce puntos al dibujar."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from obspy import UTCDateTime

COLORS = ["#23649a", "#a76710", "#566e3d"]


def style():
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
                         "figure.facecolor": "white", "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 160})


def plot_day(segments, ids, config):
    style()
    fig, axes = plt.subplots(len(ids), 1, figsize=(12, 8), sharex=True, layout="constrained", squeeze=False)
    begin = UTCDateTime(config["signal_start_utc"])
    for i, trace_id in enumerate(ids):
        ax = axes[i, 0]
        for seg in segments:
            tr = seg.trace
            if tr.id != trace_id:
                continue
            # Extremos por segundo conservan excursiones visibles. NO cambia muestras.npy.
            block = max(1, int(round(tr.stats.sampling_rate)))
            full = tr.data.size // block
            values = tr.data[:full * block].reshape(full, block)
            hours = ((tr.stats.starttime - begin) + np.arange(full) * block / tr.stats.sampling_rate) / 3600
            ax.fill_between(hours, values.min(axis=1), values.max(axis=1), color=COLORS[i % 3], alpha=.85)
        ax.set_title(trace_id, loc="left")
        ax.set_ylabel("Cuentas digitales")
        ax.grid(axis="y", alpha=.2)
    axes[-1, 0].set_xlabel(f"Horas desde {begin.date} 00:00 UTC")
    axes[-1, 0].set_xticks([0, 4, 8, 12, 16, 20, 24])
    axes[-1, 0].set_xlim(0, (UTCDateTime(config["signal_end_exclusive_utc"]) - begin) / 3600)
    fig.suptitle("Registro continuo original · envolvente mín./máx. por segundo\nSin corrección instrumental; escalas verticales independientes")
    return fig


def plot_windows(samples, windows, channels, language="es"):
    style()
    indices = sorted(set([0, len(samples) // 2, len(samples) - 1]))
    fig, axes = plt.subplots(len(channels), len(indices), figsize=(14, 8), layout="constrained", squeeze=False)
    for j, index in enumerate(indices):
        row = windows.iloc[index]
        times = row.sample_offset_seconds + np.arange(samples.shape[2]) / row.sampling_rate_hz
        for i, channel in enumerate(channels):
            ax = axes[i, j]
            ax.plot(times, samples[index, i], color=COLORS[i % 3], linewidth=.65)
            ax.set_title(f"{channel} · {row.start_utc[11:19]} UTC")
            ax.set_xlabel("Time from window start (s)" if language == "en" else "Tiempo desde borde UTC (s)")
            ax.set_ylabel("Digital counts" if language == "en" else "Cuentas digitales")
            ax.set_xlim(0, UTCDateTime(row.end_exclusive_utc) - UTCDateTime(row.start_utc))
            ax.grid(axis="y", alpha=.2)
    if language == "en":
        fig.suptitle(f"Real waveform windows · {windows.iloc[0].start_utc[:10]} · [start, end)\nNo filtering or normalization; independent vertical scales")
    else:
        fig.suptitle(f"Ventanas reales · fecha inicial {windows.iloc[0].start_utc[:10]} · [inicio, fin)\nSin filtros ni normalización; escalas verticales independientes")
    return fig


def plot_labels(windows, config):
    style()
    fig, ax = plt.subplots(figsize=(12, 4.6), layout="constrained")
    dates = [UTCDateTime(t).datetime for t in windows["end_exclusive_utc"]]
    for i, h in enumerate(config["future_hours"]):
        y = windows[f"n_{h}h"].to_numpy(dtype=float, na_value=np.nan)
        ax.step(dates, y, where="post", label=f"Próximas {h} h", color=COLORS[i % 3],
                linestyle=[":", "--", "-"][i % 3], linewidth=1.7)
    ax.set_title(f"Terremotos registrados tras el cierre de cada ventana · M ≥ {config['minimum_magnitude']}")
    ax.set_ylabel("Número de terremotos (acumulativo)")
    ax.set_xlabel(f"Cierre de ventana, UTC · {config['signal_start_utc'][:10]} a {config['signal_end_exclusive_utc'][:10]}")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m\n%H:%M"))
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=.2)
    ax.legend(loc="upper right", ncols=3)
    return fig
