"""Congela protocolo, checkpoints y originales antes de adquirir el nuevo test."""
from pathlib import Path
import csv
import hashlib
import json
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT/'transformer/resultados/test_independiente/test_202501_v1'


def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def register():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT/'registro_previo.json'
    if path.exists():
        record=read(path)
        for entry in record['files']:
            assert sha(ROOT/entry['path'])==entry['sha256'],entry['path']
        print('Registro previo intacto; no se cambia la seleccion.')
        return
    new=ROOT/'transformer/resultados/transferencia_seislm/transferencia_v1'
    old=ROOT/'transformer/resultados/ampliados/comparacion_completa'
    assert read(new/'estado.json')['status']=='completado'
    assert read(new/'auditoria_entrega.json')['passed']
    assert read(new/'seleccion.json')['primary_model']=='historia_1h__pretrained'
    jobs=[j for j in read(new/'trabajos.json') if j['fold']=='marzo_inicial' and
          j['model'] in ['historia_1h__pretrained','historia_1h__random']]
    references=[j for j in read(old/'trabajos.json') if j['fold']=='marzo_inicial' and
                j['model'] in ['ssl_transformer','supervised_transformer','lstm_reference','lstm_matched']]
    assert len(jobs)==6 and len(references)==36
    checkpoints=jobs+references
    files=[HERE/'PROTOCOLO_TEST_202501.md',HERE/'datos_test_202501.json',new/'seleccion.json',
           new/'configuracion_utilizada.json',old/'configuracion_utilizada.json',
           new/'particiones_marzo_inicial.csv',old/'particiones_marzo_inicial.csv',
           ROOT/'datos/procesados/CI_GSC_2019Q1/test_utilizado.json',
           ROOT/'datos/procesados/CI_GSC_2019Q1/ventanas.csv']
    for j in checkpoints:
        p=ROOT/j['checkpoint'];assert sha(p)==j['checkpoint_sha256'];files.append(p)
    with (new/'particiones_marzo_inicial.csv').open(encoding='utf-8-sig',newline='') as f:
        ids={r['window_id'] for r in csv.DictReader(f) if r['split']=='train'}
    with (ROOT/'datos/procesados/CI_GSC_2019Q1/ventanas.csv').open(encoding='utf-8-sig',newline='') as f:
        labels=[[float(r[f'n_{h}h']) for h in [1,6,24]] for r in csv.DictReader(f) if r['window_id'] in ids]
    import statistics
    means=[statistics.mean(v[i] for v in labels) for i in range(3)]
    medians=[statistics.median(v[i] for v in labels) for i in range(3)]
    record={'registered_utc':datetime.now(timezone.utc).isoformat(),
        'authorization':'Explicit user request: execute new independent test and audit external pretraining overlap.',
        'evaluation_start':'2025-01-01T00:00:00Z','evaluation_end_exclusive':'2025-02-01T00:00:00Z',
        'development_fold':'marzo_inicial','new_test_downloaded_at_registration':False,
        'checkpoints':checkpoints,'training_means':means,'training_medians':medians,
        'training_origin_count':len(labels),'files':[
            {'path':str(p.relative_to(ROOT)).replace('\\','/'),'sha256':sha(p)} for p in files]}
    path.write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(f'Registrados {len(checkpoints)} checkpoints y protocolo; train={len(labels)}. Test no descargado.')


if __name__=='__main__': register()
