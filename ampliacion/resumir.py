"""Regenerar tablas y figuras a partir de pronosticos ya guardados."""
import argparse
import sys
from pathlib import Path
BASE = Path(__file__).resolve().parent
sys.path.insert(0,str(BASE / 'src'))
from comun import read_json
from informes import generate_reports

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    args = parser.parse_args()
    generate_reports(args.run,read_json(args.run / 'configuracion_utilizada.json'))
