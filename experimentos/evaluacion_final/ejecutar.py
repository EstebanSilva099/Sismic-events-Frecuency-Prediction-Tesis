"""Preflight en validacion, congelacion y evaluacion unica del test reservado."""
import argparse
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'ampliacion/.gpu'))
from control import preflight, freeze, evaluate
from comun import read_json, project_path, require

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--etapa', required=True, choices=['preflight', 'congelar', 'test'])
    parser.add_argument('--run', default='fusion_residual_v1')
    args = parser.parse_args()
    require(args.run and Path(args.run).name == args.run and args.run not in ['.', '..'], 'Nombre de corrida invalido')
    output = project_path('transformer/resultados/finales/'+args.run)
    output.mkdir(parents=True, exist_ok=True)
    cfg = read_json(HERE/'configuracion.json')
    {'preflight': preflight, 'congelar': freeze, 'test': evaluate}[args.etapa](cfg, output)
