"""Entrenar y comparar modelos en desarrollo sin evaluar el test reservado."""
import argparse
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
if (BASE / '.gpu/instalacion_verificada.json').is_file():
    sys.path.insert(0,str(BASE / '.gpu'))
sys.path.insert(0,str(BASE / 'src'))
from experimento import run_development

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=BASE / 'configuracion/entrenamiento_rapido.json')
    parser.add_argument('--run',help='Nombre de carpeta nueva dentro de transformer/resultados/ampliados')
    parser.add_argument('--reanudar',action='store_true',help='Reanudar --run desde la ultima epoca guardada')
    parser.add_argument('--smoke',action='store_true',help='Prueba tecnica sobre 128/48 ventanas repartidas en el calendario')
    parser.add_argument('--device',choices=['auto','cpu','cuda'])
    args = parser.parse_args()
    run_development(args.config,args.run,args.reanudar,args.smoke,args.device)
