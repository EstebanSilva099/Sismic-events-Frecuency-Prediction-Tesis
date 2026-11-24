"""Desarrollo acotado con contexto; no implementa ni abre una evaluacion test."""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
gpu = ROOT / 'ampliacion/.gpu'
if (gpu / 'instalacion_verificada.json').is_file():
    sys.path.insert(0, str(gpu))
sys.path.insert(0, str(ROOT / 'ampliacion/src'))
from experimento_contextual import run

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=HERE/'configuracion.json')
    p.add_argument('--run', default='contexto_v1')
    p.add_argument('--device', choices=['cpu','cuda','auto'])
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--reanudar', action='store_true')
    a = p.parse_args()
    run(a.config, a.run, a.device, a.smoke, a.reanudar)
