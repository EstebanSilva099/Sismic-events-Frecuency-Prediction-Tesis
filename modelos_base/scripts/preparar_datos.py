"""Reconstruye una copia auditada desde MiniSEED/QuakeML sin alterar el piloto."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT
sys.path.insert(0, str(DATA / "src"))
from sismos.archivos import sha256


def main():
    import pandas as pd
    config = json.loads((DATA / "configuracion/pilotos/ci_gsc_20190304.json").read_text(encoding="utf-8-sig"))
    config["dataset_dir"] = "datos/procesados/baseline_20190304"
    config["output_dir"] = "resultados/baseline_datos_20190304"
    path = DATA / "configuracion/pilotos/baseline_20190304.json"
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if not (DATA / config["raw_dir"] / "fuentes.json").exists():
        raise FileNotFoundError("Faltan originales. Desde la raíz del repositorio ejecute scripts/descargar.py antes de preparar los baselines.")
    subprocess.run([sys.executable, "-X", "utf8", str(DATA / "scripts/procesar.py"), "--config", str(path)], check=True)
    old = DATA / "datos/procesados/piloto_20190304"
    new = DATA / config["dataset_dir"]
    differences = {}
    has_previous = all((old / name).exists() for name in ["ventanas.csv", "terremotos_filtrados.csv", "muestras.npy"])
    if has_previous:
        for name in ["ventanas.csv", "terremotos_filtrados.csv"]:
            before = pd.read_csv(old / name, sep=None, engine="python", dtype=str).fillna("")
            after = pd.read_csv(new / name, dtype=str).fillna("")
            if before.shape != after.shape or list(before.columns) != list(after.columns):
                raise ValueError(f"Esquema inesperado: {name}")
            differences[name] = {col: int((before[col] != after[col]).sum()) for col in before if (before[col] != after[col]).any()}
    audit = {"previous_comparison": "realizada" if has_previous else "omitida_no_existe_piloto_previo",
             "old_samples_sha256": sha256(old / "muestras.npy") if has_previous else None,
             "new_samples_sha256": sha256(new / "muestras.npy"),
             "different_cells_by_column": differences,
             "decision": "Usar tablas reconstruidas desde originales; comparar con el piloto previo solo cuando exista."}
    (DATA / config["output_dir"] / "comparacion_tablas_previas.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
