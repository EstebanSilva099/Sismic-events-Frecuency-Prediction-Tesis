"""Hash del archivo oficial original, sin cargar ni ejecutar pickle."""
from pathlib import Path
import sys,json,hashlib,time
import urllib.request
from consultar_fuentes import DEST,fetch

EXPECTED='6e97c53c562e9ba6bc96df85d8d208b89ff84e80a25468825f29bb5bace5eacb'
URL='https://drive.usercontent.google.com/download?id=12L2Js1DIXCIxacQJ4K0hRKJ6qHFrQ7K-&export=download&confirm=t'
TARGET=DEST/'checkpoint_original_base.ckpt'


if __name__=='__main__':
    records=[]
    records.append(fetch('https://drive.google.com/drive/folders/1p9qpf7dJ6_cAHp86yKsBAqfE4B0E-C14','base_folder_drive.html'))
    if TARGET.exists():
        with TARGET.open('rb') as f: actual=hashlib.file_digest(f,'sha256').hexdigest()
        assert actual==EXPECTED
        size=TARGET.stat().st_size
    else:
        request=urllib.request.Request(URL,headers={'User-Agent':'USFQ-thesis-provenance-audit/1.0'})
        tmp=TARGET.with_suffix('.ckpt.part');digest=hashlib.sha256();size=0;start=time.perf_counter()
        with urllib.request.urlopen(request,timeout=90) as response,tmp.open('wb') as out:
            headers={k:response.headers.get(k) for k in ['Content-Length','Last-Modified','Content-Type','Content-Disposition']}
            for block in iter(lambda:response.read(1024*1024),b''):
                size+=len(block)
                assert size<=200_000_000,'Original excede el presupuesto de 200MB'
                digest.update(block);out.write(block)
                if size%(20*1024*1024)==0:print(f'Original oficial: {size//1048576} MiB recibidos',flush=True)
        actual=digest.hexdigest()
        if actual!=EXPECTED:
            (DEST/'checkpoint_hash_fallido.json').write_text(json.dumps({'actual':actual,'expected':EXPECTED,'bytes':size,'headers':headers},indent=2)+'\n')
            raise ValueError('El archivo no coincide con el checkpoint oficial; no se deserializa ni se usa.')
        tmp.replace(TARGET)
    record={'sha256':actual,'expected_sha256':EXPECTED,'matches_official_export_source':actual==EXPECTED,
        'bytes':size,'url':URL,'legacy_pickle_loaded':False,'new_weights_used':False,'supplementary_sources':records}
    (DEST/'checkpoint_original_verificado.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(record,indent=2))
