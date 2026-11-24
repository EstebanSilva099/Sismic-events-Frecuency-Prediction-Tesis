"""Punto de entrada de transferencia; no abre el antiguo ni el nuevo test."""
import argparse
import entorno
from experimento_transfer import run

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',default='transferencia_v1')
    parser.add_argument('--reanudar',action='store_true')
    parser.add_argument('--integracion',action='store_true')
    args=parser.parse_args()
    run(args.run,args.reanudar,args.integracion)
