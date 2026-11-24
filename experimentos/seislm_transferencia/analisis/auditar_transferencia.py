"""Verifica la ronda acabada sin inferir ni acceder a fechas nuevas."""
import argparse,csv,hashlib,json,math
from collections import defaultdict
from datetime import datetime,timedelta
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]


def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def dt(s):return datetime.fromisoformat(s.replace('Z','+00:00'))
def contained(name):
    p=(ROOT/name).resolve()
    if not p.is_relative_to(ROOT):raise ValueError('Ruta fuera del proyecto')
    return p


def verify(name):
    folder=contained('transformer/resultados/transferencia_seislm/'+name)
    state=read(folder/'estado.json');assert state['status']=='completado'
    identity=read(folder/'procedencia.json');cfg=identity['config']
    registration=read(folder/'preregistro.json')
    assert sha(folder/'PROTOCOLO_REGISTRADO.md')==registration['protocol_sha256']
    assert sha(contained('experimentos/seislm_transferencia/PROTOCOLO.md'))==registration['protocol_sha256']
    assert sha(contained('experimentos/seislm_transferencia/configuracion.json'))==registration['config_sha256']
    assert not cfg['integration'],'No usar prueba tecnica como resultado cientifico'
    assert not state['old_test_reused'] and not state['new_final_test_evaluated']
    for p,checksum in identity['code'].items():assert sha(contained(p))==checksum,p
    data=contained(cfg['dataset_dir'])
    assert sha(data/'test_utilizado.json')==identity['old_test_marker']
    assert sha(data/'ventanas.csv')==identity['windows']
    assert sha(data/'terremotos_filtrados.csv')==identity['events']
    protocol=read(folder/'protocolo_datos.json');source={r['window_id']:r for r in rows(data/'ventanas.csv')}
    partitions={};checked=0
    for fold in protocol['development_folds']:
        if fold['id'] not in cfg['folds']:continue
        parts=rows(folder/f'particiones_{fold["id"]}.csv')
        groups=defaultdict(set)
        for r in parts:
            a,b=(fold['train_start'],fold['train_end']) if r['split']=='train' else (fold['validation_start'],fold['validation_end'])
            assert dt(r['start_utc'])>=dt(a)
            assert dt(r['end_exclusive_utc'])+timedelta(hours=24)<=dt(b)
            assert dt(r['end_exclusive_utc'])<dt(protocol['final_test']['start'])
            assert r['window_id'] in source and r['sample_index']==source[r['window_id']]['sample_index']
            groups[r['split']].add(r['window_id']);checked+=1
        assert groups['train'].isdisjoint(groups['validation'])
        partitions[fold['id']]=groups
    jobs=read(folder/'trabajos.json');selection=read(folder/'seleccion.json')
    n_candidates=len(cfg['candidates']);n_chosen=len(selection['confirmation_candidates'])
    expected=n_candidates*len(cfg['arms'])*len(cfg['folds'])+n_chosen*len(cfg['arms'])*len(cfg['folds'])*(len(cfg['seeds'])-1)
    assert len(jobs)==expected<=42
    assert len({(j['fold'],j['seed'],j['model']) for j in jobs})==len(jobs)
    metrics=defaultdict(list);prediction_rows=0;score_differences=[]
    for job in jobs:
        assert job['reload_verified'] and job['input_modality']=='waveforms_only'
        assert sha(contained(job['checkpoint']))==job['checkpoint_sha256']
        p=folder/'pronosticos'/f'{job["fold"]}_{job["seed"]}_{job["model"]}.csv'
        assert sha(p)==job['predictions_sha256']
        forecasts=rows(p);prediction_rows+=len(forecasts)
        assert len(forecasts)==3*len(partitions[job['fold']]['validation'])
        maes=[]
        for h in [1,6,24]:
            take=[r for r in forecasts if int(r['horizon_hours'])==h]
            assert {r['window_id'] for r in take}==partitions[job['fold']]['validation']
            err=[]
            for r in take:
                assert float(r['observed'])==float(source[r['window_id']][f'n_{h}h'])
                assert math.isfinite(float(r['predicted'])) and float(r['predicted'])>0
                err.append(float(r['predicted'])-float(r['observed']))
            values=(math.fsum(abs(e) for e in err)/len(err),
                    math.sqrt(math.fsum(e*e for e in err)/len(err)),math.fsum(err)/len(err))
            metrics[(job['model'],h)].append(values);maes.append(values[0])
        score=math.fsum(m/max(mu,.1) for m,mu in zip(maes,job['training_means']))/3
        assert math.isclose(score,job['selected_score'],rel_tol=1e-5,abs_tol=1e-5)
        score_differences.append(abs(score-job['selected_score']))
        cache=folder.parent/'.cache_encoder'/job['encoder_cache_key']
        cachemeta=read(cache/'completado.json')
        assert sha(cache/'embeddings.npy')==cachemeta['sha256']
    for r in rows(folder/'resumen_modelos.csv'):
        key=(r['model'],int(r['horizon_hours']))
        if key not in metrics:continue
        values=metrics[key];assert len(values)==int(r['runs'])
        for i,field in enumerate(['mae','rmse','bias']):
            assert math.isclose(float(r[field]),math.fsum(v[i] for v in values)/len(values),rel_tol=1e-10,abs_tol=1e-10)
    for arm in cfg['arms']:
        best=None
        for c in cfg['candidates']:
            values=[j['selected_score'] for j in jobs if j['seed']==cfg['seeds'][0] and j['candidate']==c['id'] and j['arm']==arm]
            assert len(values)==len(cfg['folds'])
            score=math.fsum(values)/len(values)
            if best is None or score<best[1]-cfg['min_delta']:best=(c['id'],score)
        assert selection['winners_by_arm'][arm]==best[0]
    for reference in read(folder/'procedencia_referencias.json'):
        assert sha(contained(reference['source']))==reference['sha256']
        assert sha(contained(reference['output']))==reference['output_sha256']
    result={'passed':True,'scientific_count_fits':len(jobs),'prediction_rows_checked':prediction_rows,
        'partition_rows_boundary_checked':checked,'source_code_files_checked':len(identity['code']),
        'max_independent_selection_score_difference':max(score_differences),
        'selection_reproduced':True,'old_test_marker_unchanged':True,'new_test_evaluated':False,
        'external_pretraining_overlap_not_ruled_out':True,
        'registered_protocol_and_config_unchanged':True,
        'comparison_scope':'exploratory development only; new final period not evaluated'}
    (folder/'auditoria_entrega.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',default='transferencia_v1');verify(p.parse_args().run)
