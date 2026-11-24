"""LSTM/GRU supervisadas sobre parches contiguos de muestras originales."""
import copy
import numpy as np
import torch
from torch import nn


class CountRNN(nn.Module):
    def __init__(self, kind, channels, patch_samples, hidden_size):
        super().__init__()
        self.patch_samples = patch_samples
        layer = {"lstm": nn.LSTM, "gru": nn.GRU}[kind]
        self.rnn = layer(channels * patch_samples, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        n, channels, length = x.shape
        if length % self.patch_samples:
            raise ValueError("La longitud debe ser múltiplo del parche; no se descartan muestras")
        # (N, C, 2400) -> (N, 60, C*40): reordenamiento, sin promedio ni diezmado.
        tokens = x.reshape(n, channels, length // self.patch_samples, self.patch_samples).permute(0, 2, 1, 3)
        tokens = tokens.reshape(n, length // self.patch_samples, -1)
        sequence, _ = self.rnn(tokens)
        return torch.nn.functional.softplus(self.head(sequence[:, -1, :])).squeeze(-1) + 1e-8


def fit_rnn(kind, samples, y, train, validation, config):
    cfg = config["recurrent"]
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(config["seed"])
    torch.use_deterministic_algorithms(True)
    x_train = np.asarray(samples[train], dtype=np.float64)
    mean = x_train.mean(axis=(0, 2), keepdims=True)
    scale = x_train.std(axis=(0, 2), keepdims=True)
    scale = np.maximum(scale, 1e-8)
    x = torch.tensor((np.asarray(samples, dtype=np.float64) - mean) / scale, dtype=torch.float32)
    target = torch.tensor(y, dtype=torch.float32)
    init = {"kind": kind, "channels": samples.shape[1], "patch_samples": cfg["patch_samples"], "hidden_size": cfg["hidden_size"]}
    model = CountRNN(**init)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    loss_fn = nn.PoissonNLLLoss(log_input=False, full=False)
    best_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0
    history = []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        losses = []
        # Orden cronológico de lotes; el estado recurrente se reinicia por ventana.
        for lo in range(0, len(train), cfg["batch_size"]):
            ids = train[lo:lo + cfg["batch_size"]]
            optimizer.zero_grad()
            loss = loss_fn(model(x[ids]), target[ids])
            if not torch.isfinite(loss):
                raise ValueError("Pérdida recurrente no finita")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append((float(loss.detach()), len(ids)))
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(x[validation]), target[validation]))
        history.append({"epoch": epoch, "train_poisson_nll": sum(v * n for v, n in losses) / len(train), "validation_poisson_nll": val_loss})
        if val_loss < best_loss - 1e-6:
            best_loss, best_state, best_epoch, stale = val_loss, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
        if stale >= cfg["patience"]:
            break
    if best_state is None:
        raise ValueError("Ninguna época recurrente válida")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        prediction = torch.cat([model(x[i:i + 128]) for i in range(0, len(x), 128)]).numpy()
    checkpoint = {"init": init, "state_dict": best_state, "mean": torch.tensor(mean), "scale": torch.tensor(scale), "best_epoch": best_epoch}
    return prediction, checkpoint, history


def predict_checkpoint(checkpoint, samples):
    model = CountRNN(**checkpoint["init"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    mean, scale = checkpoint["mean"].numpy(), checkpoint["scale"].numpy()
    x = torch.tensor((np.asarray(samples, dtype=np.float64) - mean) / scale, dtype=torch.float32)
    with torch.no_grad():
        return model(x).numpy()
