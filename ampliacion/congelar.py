"""Fijar los modelos antes de consultar el periodo final reservado."""
import argparse
import sys
from pathlib import Path
BASE = Path(__file__).resolve().parent
if (BASE / '.gpu/instalacion_verificada.json').is_file():
    sys.path.insert(0,str(BASE / '.gpu'))
sys.path.insert(0,str(BASE / 'src'))
from experimento import freeze_run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True,help='Ruta a la carpeta de resultados que se desea congelar')
    freeze_run(parser.parse_args().run)
