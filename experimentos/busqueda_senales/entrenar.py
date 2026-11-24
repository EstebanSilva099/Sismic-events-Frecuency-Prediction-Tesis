"""Busqueda de parametros con entradas exclusivamente de senales."""
import argparse
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'ampliacion/.gpu'))
sys.path.insert(0,str(ROOT/'ampliacion/src'))
sys.path.insert(0,str(HERE.parent/'transformer_contextual'))
from busqueda import run
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',default='senales_temporales_v1')
    p.add_argument('--config',type=Path,default=HERE/'configuracion.json')
    p.add_argument('--device',choices=['cpu','cuda'])
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--reanudar',action='store_true')
    a=p.parse_args()
    run(a.config,a.run,a.device,a.smoke,a.reanudar)
