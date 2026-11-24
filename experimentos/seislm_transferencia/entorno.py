"""Dependencias de transferencia aisladas de los experimentos ya congelados."""
from pathlib import Path
import sys
import os
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(ROOT/'ampliacion/.gpu'))
sys.path.insert(0, str(HERE/'.deps'))
sys.path.insert(0, str(HERE/'.official'))
for p in [ROOT/'ampliacion/src']:
    sys.path.insert(0, str(p))


def versions():
    import numpy, pandas, scipy, torch, seisLM
    return {'numpy': numpy.__version__, 'pandas': pandas.__version__, 'scipy': scipy.__version__,
        'torch': str(torch.__version__), 'seislm': seisLM.__version__}
