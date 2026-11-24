"""Segunda ronda acotada; requiere la ronda contextual completa y test cerrado."""
import argparse
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# Esta ronda entrena un MLP pequeno en el entorno CPU existente. Las
# representaciones GPU se cargan como datos con la identidad del productor.
sys.path.insert(0,str(ROOT/'ampliacion/src'))
sys.path.insert(0,str(HERE.parent/'transformer_contextual'))
from experimento_residual import run
if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',default='residual_v1')
    p.add_argument('--reanudar',action='store_true')
    p.add_argument('--smoke',action='store_true')
    a = p.parse_args()
    run(HERE/'configuracion.json',a.run,a.reanudar,a.smoke)
