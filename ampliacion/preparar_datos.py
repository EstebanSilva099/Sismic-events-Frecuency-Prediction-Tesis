"""Descargar y construir la ampliacion, con reanudacion por archivo y dia."""
import argparse
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / 'src'))
from comun import load_config, project_path, read_json

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=BASE / 'configuracion/datos_2019q1.json')
    parser.add_argument('--solo-descargar', action='store_true')
    parser.add_argument('--solo-procesar', action='store_true')
    parser.add_argument('--solo-catalogo', action='store_true')
    args = parser.parse_args()
    config = load_config(args.config)
    if not args.solo_procesar:
        from adquisicion import acquire
        acquire(config, args.solo_catalogo)
    if not args.solo_descargar and not args.solo_catalogo:
        from construccion import build_dataset
        build_dataset(config)

if __name__ == '__main__':
    main()
