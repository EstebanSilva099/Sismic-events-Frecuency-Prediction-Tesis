"""Ejecuta suites sinteticas aisladas; no consulta datos ni reentrena la tesis."""
from pathlib import Path
import argparse
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SUITES = [
    'tests', 'modelos_base/tests', 'transformer/tests', 'ampliacion/tests',
    'experimentos/transformer_contextual/tests',
    'experimentos/busqueda_senales/tests',
    'experimentos/fusion_residual/tests',
    'experimentos/evaluacion_final/tests',
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--transferencia', action='store_true',
                        help='Incluye la suite que requiere el paquete externo SeisLM.')
    args = parser.parse_args()
    suites = SUITES + (['experimentos/seislm_transferencia/tests'] if args.transferencia else [])
    failed = []
    for suite in suites:
        print(f'\nPruebas: {suite}', flush=True)
        # Procesos separados evitan colisiones entre modulos historicos homonimos.
        result = subprocess.run([sys.executable, '-m', 'unittest', 'discover',
                                 '-s', suite, '-v'], cwd=ROOT)
        if result.returncode:
            failed.append(suite)
    if failed:
        print('Suites fallidas: ' + ', '.join(failed), file=sys.stderr)
        return 1
    print(f'\nCorrecto: {len(suites)} suites sinteticas. Test sismologico no ejecutado.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
