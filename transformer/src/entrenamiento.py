"""Preentrenamiento sin etiquetas y ajuste por MAE de validación."""
import random

import numpy as np
import torch
from torch import nn

from datos import prepare_waveforms, validate_indices
from modelo import ModelConfig, SeismicCountTransformer


def seed_everything(seed, threads=2):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def cpu_state(model):
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def predict_tensor(model, x, batch_size=32):
    if batch_size < 1 or len(x) < 1:
        raise ValueError("Se requiere un lote no vacío y batch_size positivo")
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x[i:i + batch_size]) for i in range(0, len(x), batch_size)]).numpy()


def pretrain(model, x_train, cfg, seed):
    """Esta función solo acepta señales de train, nunca etiquetas ni validación."""
    seed_everything(seed, cfg.get("threads", 2))
    if len(x_train) < 1 or cfg["epochs"] < 1 or cfg["batch_size"] < 1:
        raise ValueError("Preentrenamiento requiere datos, épocas y lotes positivos")
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                                  weight_decay=cfg.get("weight_decay", 0.01))
    history = []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        order = torch.randperm(len(x_train))
        sums = {}
        for lo in range(0, len(order), cfg["batch_size"]):
            ids = order[lo:lo + cfg["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            loss, details = model.ssl_loss(x_train[ids], mask_probability=cfg["mask_probability"],
                mask_span=cfg["mask_span"], negatives=cfg["negatives"],
                temperature=cfg["temperature"], diversity_weight=cfg["diversity_weight"])
            if not torch.isfinite(loss):
                raise ValueError("Pérdida autosupervisada no finita")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.get("gradient_clip", 1.0), error_if_nonfinite=True)
            optimizer.step()
            for key, value in {"loss": float(loss.detach()), **details}.items():
                sums[key] = sums.get(key, 0.) + value * len(ids)
        row = {"epoch": epoch, **{key: value / len(x_train) for key, value in sums.items()}}
        history.append(row)
        print(f"  SSL {epoch}/{cfg['epochs']}: loss={row['loss']:.4f}", flush=True)
    return history


def fit_counts(model, x_train, y_train, x_validation, y_validation, cfg, seed):
    """Poisson en train; seleccionar época con MAE de validación, sin leer test."""
    seed_everything(seed, cfg.get("threads", 2))
    for y in [y_train, y_validation]:
        if not torch.isfinite(y).all() or (y < 0).any():
            raise ValueError("Conteos deben ser finitos no negativos")
    if min(cfg["epochs"], cfg["batch_size"], cfg["patience"]) < 1:
        raise ValueError("Épocas, lotes y paciencia deben ser positivos")
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                                  weight_decay=cfg.get("weight_decay", 0.01))
    loss_fn = nn.PoissonNLLLoss(log_input=False, full=False)
    best_mae, best_state, best_epoch, stale = float("inf"), None, 0, 0
    history = []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        order = torch.randperm(len(x_train))
        total = 0.
        for lo in range(0, len(order), cfg["batch_size"]):
            ids = order[lo:lo + cfg["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x_train[ids]), y_train[ids])
            if not torch.isfinite(loss):
                raise ValueError("Pérdida de conteos no finita")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.get("gradient_clip", 1.0), error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(ids)
        prediction = torch.from_numpy(predict_tensor(model, x_validation, cfg["batch_size"]))
        val_mae = float((prediction - y_validation).abs().mean())
        val_nll = float(loss_fn(prediction, y_validation))
        if not np.isfinite(val_mae + val_nll):
            raise ValueError("Validación no finita")
        history.append({"epoch": epoch, "train_poisson_nll": total / len(x_train),
                        "validation_mae": val_mae, "validation_poisson_nll": val_nll})
        print(f"  conteos {epoch}/{cfg['epochs']}: val_MAE={val_mae:.4f}", flush=True)
        if val_mae < best_mae - cfg.get("min_delta", 1e-6):
            best_mae, best_state, best_epoch, stale = val_mae, cpu_state(model), epoch, 0
        else:
            stale += 1
        if stale >= cfg["patience"]:
            break
    model.load_state_dict(best_state)
    model.eval()
    return history, best_epoch


def fit_experiment(samples, y, train, validation, source_rate_hz, config):
    """Entrena SSL, control supervisado y LSTM con el mismo preprocesamiento."""
    train, validation = validate_indices(train, validation, len(samples))
    preprocessing = {"source_rate_hz": float(source_rate_hz),
                     "target_rate_hz": config["target_rate_hz"],
                     "raw_samples": int(samples.shape[-1]), "normalization": "per_window_per_channel",
                     "resample": "scipy.signal.resample_poly_kaiser5_zero_padding"}
    x_train = torch.from_numpy(prepare_waveforms(samples[train], source_rate_hz, config["target_rate_hz"]))
    x_val = torch.from_numpy(prepare_waveforms(samples[validation], source_rate_hz, config["target_rate_hz"]))
    y_train, y_val = [torch.tensor(np.asarray(y)[ids], dtype=torch.float32) for ids in [train, validation]]
    if any(not torch.isfinite(v).all() or (v < 0).any() for v in [y_train, y_val]):
        raise ValueError("Etiquetas de entrenamiento/validación inválidas")
    seed_everything(config["seed"], config["finetuning"]["threads"])
    model = SeismicCountTransformer(ModelConfig(**config["model"]))
    if model.token_count(x_train.shape[-1]) < 2:
        raise ValueError("Preentrenamiento requiere al menos dos tokens")
    initial_state = cpu_state(model)
    ssl_history = pretrain(model, x_train, config["pretraining"], config["seed"])
    pretrained_state = cpu_state(model)
    results = {}
    for name, state in [("ssl_transformer", pretrained_state), ("supervised_transformer", initial_state)]:
        model.load_state_dict(state)
        history, best = fit_counts(model, x_train, y_train, x_val, y_val,
                                   config["finetuning"], config["seed"])
        checkpoint = {"format_version": 1, "kind": name, "architecture": model.cfg.to_dict(),
                      "state_dict": cpu_state(model), "preprocessing": preprocessing,
                      "best_epoch": best, "selection_metric": "validation_mae"}
        results[name] = (checkpoint, history, predict_tensor(model, x_val))
    if config.get("matched_lstm", True):
        from recurrentes import CountRNN
        seed_everything(config["seed"], config["finetuning"]["threads"])
        init = {"kind": "lstm", "channels": 3, "patch_samples": int(config["target_rate_hz"]),
                "hidden_size": config["lstm_hidden_size"]}
        rnn = CountRNN(**init)
        history, best = fit_counts(rnn, x_train, y_train, x_val, y_val,
                                   config["finetuning"], config["seed"])
        checkpoint = {"format_version": 1, "kind": "lstm_matched", "architecture": init,
                      "state_dict": cpu_state(rnn), "preprocessing": preprocessing,
                      "best_epoch": best, "selection_metric": "validation_mae"}
        results["lstm_matched"] = (checkpoint, history, predict_tensor(rnn, x_val))
    pretraining_checkpoint = {"format_version": 1, "kind": "ssl_pretraining_only",
        "architecture": config["model"], "state_dict": pretrained_state,
        "preprocessing": preprocessing, "fit_scope": "train_waveforms_only",
        "selection": "last_fixed_epoch_no_validation"}
    return results, pretraining_checkpoint, ssl_history


def predict_checkpoint(checkpoint, samples, source_rate_hz, channels, batch_size=32):
    if batch_size < 1:
        raise ValueError("batch_size debe ser positivo")
    if checkpoint.get("format_version") != 1 or checkpoint["kind"] == "ssl_pretraining_only":
        raise ValueError("Se necesita un checkpoint de pronóstico versión 1")
    prep = checkpoint["preprocessing"]
    if float(source_rate_hz) != prep["source_rate_hz"] or list(channels) != checkpoint["channels"]:
        raise ValueError("Frecuencia u orden de canales distinto al entrenamiento")
    if samples.ndim != 3 or samples.shape[-1] != prep["raw_samples"] or len(samples) < 1:
        raise ValueError("Forma de entrada distinta al entrenamiento o lote vacío")
    if checkpoint["kind"] == "lstm_matched":
        from recurrentes import CountRNN
        model = CountRNN(**checkpoint["architecture"])
    elif checkpoint["kind"] in ["ssl_transformer", "supervised_transformer"]:
        model = SeismicCountTransformer(ModelConfig(**checkpoint["architecture"]))
    else:
        raise ValueError("Tipo de checkpoint desconocido")
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    prediction = []
    for lo in range(0, len(samples), batch_size):
        x = prepare_waveforms(samples[lo:lo + batch_size], source_rate_hz, prep["target_rate_hz"])
        prediction.append(predict_tensor(model, torch.from_numpy(x), batch_size))
    return np.concatenate(prediction)
