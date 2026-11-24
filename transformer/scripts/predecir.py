"""Carga un checkpoint ajustado y predice conteos desde ventanas .npy."""
import argparse
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE.parent / "modelos_base" / "src"))
sys.path.insert(0, str(BASE / "src"))

import numpy as np
import pandas as pd
import torch
from entrenamiento import predict_checkpoint


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--sampling-rate", required=True, type=float)
    parser.add_argument("--channels", required=True, nargs=3, help="Orden exacto, por ejemplo BHE BHN BHZ")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("La salida ya existe; elegir otra para no sobrescribirla")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    samples = np.load(args.samples, mmap_mode="r", allow_pickle=False)
    torch.set_num_threads(2)
    pred = predict_checkpoint(checkpoint, samples, args.sampling_rate, args.channels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"sample_index": np.arange(len(pred)), "horizon_hours": checkpoint["horizon_hours"],
                  "predicted_expected_count": pred}).to_csv(args.output, index=False)
    print(f"{len(pred)} pronósticos guardados en {args.output}")
