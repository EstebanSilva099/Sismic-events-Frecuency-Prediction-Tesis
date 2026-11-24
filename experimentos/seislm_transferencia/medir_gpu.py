"""Medir lotes sinteticos antes de extraer datos; no selecciona hiperparametros por MAE."""
import entorno
from entorno import HERE
import json,time
import torch
from extraccion import encoder,seed_all
from seisLM import encode

if __name__=='__main__':
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(.55)
    seed_all(20261119)
    model=encoder('pretrained',20261119,'cuda')
    rows=[]
    for batch in [2,8,32]:
        x=torch.randn(batch,3,3000,device='cuda');x=(x-x.mean(-1,keepdim=True))/(x.std(-1,correction=0,keepdim=True)+1e-10)
        first=encode(model,x);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter();second=encode(model,x);torch.cuda.synchronize()
        torch.testing.assert_close(first,second,rtol=1e-5,atol=1e-5)
        rows.append({'halves_batch':batch,'seconds':time.perf_counter()-start,'seconds_per_window':2*(time.perf_counter()-start)/batch,
                     'peak_bytes':torch.cuda.max_memory_allocated(),'repeat_close':True})
        del x,first,second
    (HERE/'artefactos/lotes_gpu.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps(rows,indent=2))
