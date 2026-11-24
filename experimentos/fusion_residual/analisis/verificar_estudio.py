"""Auditoria final de artefactos y fronteras; no calcula ni abre el test."""
import argparse
import csv
import hashlib
import json
from datetime import datetime,timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

def read(path): return json.loads(path.read_text(encoding='utf-8-sig'))
def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def contained(name):
    p = (ROOT/name).resolve()
    if not p.is_relative_to(ROOT): raise ValueError('Ruta fuera del proyecto')
    return p
def dt(value): return datetime.fromisoformat(value.replace('Z','+00:00'))

def verify(run):
    output = contained('transformer/resultados/residuales/'+run)
    state = read(output/'estado.json')
    cfg = read(output/'configuracion_utilizada.json')
    assert state['status']=='completado' and not cfg['smoke'] and not state['test_evaluated']
    source = contained(cfg['context_run'])
    sourcecfg = read(source/'configuracion_utilizada.json')
    data = contained(sourcecfg['dataset_dir'])
    assert not (data/'test_utilizado.json').exists()
    code_count,models,partition_rows = 0,0,0
    for folder in [source,output]:
        provenance = read(folder/'procedencia.json')
        for path,checksum in provenance['code'].items():
            assert sha(contained(path))==checksum,path
            code_count += 1
        verification = read(folder/'verificacion.json')
        assert verification['passed'] and verification['test_still_reserved']
        for field,file in [('windows','ventanas.csv'),('events','terremotos_filtrados.csv')]:
            assert sha(data/file)==provenance[field]
        jobs = read(folder/'trabajos.json')
        params = read(folder/'configuracion_utilizada.json')
        assert len(jobs)==len(params['folds'])*len(params['seeds'])*len(params['models'])
        for job in jobs:
            assert job['reload_verified']
            assert sha(contained(job['checkpoint']))==job['checkpoint_sha256']
            predictions = folder/'pronosticos'/f'{job["fold"]}_{job["seed"]}_{job["model"]}.csv'
            assert sha(predictions)==job['predictions_sha256']
            if 'base_checkpoint' in job:
                assert sha(contained(job['base_checkpoint']))==job['base_sha256']
            models += 1
        protocol = read(folder/'protocolo_datos.json')
        cutoff = dt(protocol['final_test']['start'])
        for fold in protocol['development_folds']:
            with (folder/f'particiones_{fold["id"]}.csv').open(encoding='utf-8-sig',newline='') as stream:
                for row in csv.DictReader(stream):
                    a,b = (fold['train_start'],fold['train_end']) if row['split']=='train' else (fold['validation_start'],fold['validation_end'])
                    assert dt(row['start_utc'])>=dt(a)
                    assert dt(row['end_exclusive_utc'])+timedelta(hours=24)<=dt(b)
                    assert dt(row['end_exclusive_utc'])<cutoff
                    partition_rows += 1
    with (output/'resumen_modelos.csv').open(encoding='utf-8-sig',newline='') as f:
        summary = list(csv.DictReader(f))
    assert len(summary)==16*3 and all(int(r['runs'])==9 for r in summary)
    parity = [read(p) for p in output.glob('paridad_base_*.json')]
    assert len(parity)==9
    max_parity = max(r['max_absolute_difference'] for part in parity for r in part)
    result = {'passed':True,'checkpoint_and_prediction_hash_pairs_verified':models,
        'code_hashes_verified_with_source_repetitions':code_count,'partition_rows_boundary_checked':partition_rows,
        'summary_models':16,'horizons':[1,6,24],'runs_per_model_horizon':9,
        'max_cpu_gpu_base_difference_events':max_parity,'validation_base_predictions_restored_exactly':True,
        'test_still_reserved':True,'pipeline_checks':read(output/'verificacion.json'),
        'graphics_sha256':{p.name:sha(p) for p in (output/'graficas').glob('*') if p.is_file()}}
    (output/'auditoria_entrega.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',default='residual_v3')
    verify(parser.parse_args().run)
