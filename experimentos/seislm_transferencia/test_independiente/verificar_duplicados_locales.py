"""Hashes de ventanas: contexto/test nuevo frente a desarrollo local, sin etiquetas."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
from registrar_test import ROOT,OUT


def table(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def hashes(rows):
    current=None;array=None
    for r in rows:
        if current!=r['samples_path']:
            if array is not None:array._mmap.close()
            current=r['samples_path'];array=np.load(ROOT/current,mmap_mode='r',allow_pickle=False)
        x=np.asarray(array[int(r['shard_index'])],dtype='<i4')
        yield hashlib.sha256(x.tobytes(order='C')).digest(),r['window_id']
    if array is not None:array._mmap.close()


if __name__=='__main__':
    lock=json.loads((OUT/'congelacion_ejecucion.json').read_text(encoding='utf-8'))
    old=[r for r in table(ROOT/'datos/procesados/CI_GSC_2019Q1/ventanas.csv')
         if r['end_exclusive_utc']<'2019-03-16T00:00:00' and r['quality_flat'].lower()=='false']
    allnew=table(ROOT/'datos/procesados/CI_GSC_TEST_202501/ventanas.csv')
    new=[allnew[i] for i in lock['grid_ids']]
    lookup={digest:wid for digest,wid in hashes(old)}
    collisions=[{'new_window_id':wid,'development_window_id':lookup[digest]} for digest,wid in hashes(new) if digest in lookup]
    result={'passed':not collisions,'development_windows_hashed':len(old),'new_context_windows_hashed':len(new),
        'exact_sample_duplicates':len(collisions),'examples':collisions[:10],
        'dtype_order':'int32 little-endian, ENZ, C order, complete 3x2400 window',
        'old_final_test_evaluated':False,'catalog_targets_used':False,
        'scope':'Local development only; not a deduplication of all external pretraining traces.'}
    (OUT/'auditoria_duplicados_locales.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))
