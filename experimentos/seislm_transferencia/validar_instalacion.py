"""Comprobacion tecnica sintetica; no estima rendimiento sismologico."""
import entorno
from entorno import HERE, versions
import json
import time
import torch
from seisLM import load_pretrained, encode

if __name__ == '__main__':
    assert str(torch.__version__) == '2.11.0+cu128' and torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.55)
    model = load_pretrained(HERE/'artefactos/seislm-base', device='cuda')
    x = torch.randn(2, 3, 3000, device='cuda', dtype=torch.float32)
    x = (x-x.mean(-1,keepdim=True))/(x.std(-1,correction=0,keepdim=True)+1e-10)
    started = time.perf_counter()
    z = encode(model, x)
    torch.cuda.synchronize()
    assert z.shape == (2, 749, 240) and torch.isfinite(z).all()
    report = {'passed': True, 'synthetic_only': True, 'versions': versions(),
        'parameters': sum(p.numel() for p in model.parameters()), 'features_shape': list(z.shape),
        'seconds_two_halves': time.perf_counter()-started,
        'peak_cuda_bytes': torch.cuda.max_memory_allocated(), 'test_accessed': False}
    (HERE/'artefactos/instalacion_verificada.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
