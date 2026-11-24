"""Evaluar una ejecucion congelada; test separado del ajuste y seleccion."""
import argparse
import sys
from pathlib import Path
BASE = Path(__file__).resolve().parent
if (BASE / '.gpu/instalacion_verificada.json').is_file():
    sys.path.insert(0,str(BASE / '.gpu'))
sys.path.insert(0,str(BASE / 'src'))
from experimento import evaluate_test

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--device',choices=['auto','cpu','cuda'])
    args = parser.parse_args()
    print(evaluate_test(args.run,args.device))
