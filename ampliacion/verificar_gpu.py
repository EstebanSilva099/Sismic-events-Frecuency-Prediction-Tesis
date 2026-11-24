"""Comprobar la copia CUDA local antes de utilizarla en entrenamiento."""
import json
import sys
from pathlib import Path
BASE = Path(__file__).resolve().parent
sys.path.insert(0,str(BASE / '.gpu'))
import numpy as np
import torch
if not torch.cuda.is_available():
    raise RuntimeError('CUDA no esta disponible en esta instalacion de PyTorch')
x = torch.ones((16,16),device='cuda')
assert float((x @ x).mean()) == 16
assert np.array_equal(torch.ones(3).numpy(),np.ones(3))
info = {'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'tensor_test_passed':True}
(BASE / '.gpu/instalacion_verificada.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
print(json.dumps(info,indent=2))
