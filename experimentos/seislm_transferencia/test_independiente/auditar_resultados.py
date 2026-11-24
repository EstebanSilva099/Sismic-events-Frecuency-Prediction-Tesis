"""Recalcula catalogo y errores con stdlib, sin reutilizar el parser del constructor."""
import bisect,csv,hashlib,json,math
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime,timedelta,timezone
from pathlib import Path
from registrar_test import ROOT,OUT


def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def dt(value):
    parsed=datetime.fromisoformat(value.replace('Z','+00:00'))
    # SCEDC QuakeML may omit the suffix; its origin times are UTC.
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed
def stamp():return datetime.now(timezone.utc).isoformat()


def raw_catalog(sources,cfg):
    ns={'b':'http://quakeml.org/xmlns/bed/1.2'}
    events={};raw=0
    intervals=[(dt(q['start_utc']),dt(q['end_exclusive_utc'])) for q in sources['catalog_queries'] if q['complete']]
    for query in sources['catalog_queries']:
        if query['status']==204:continue
        tree=ET.parse(ROOT/query['file'])
        for event in tree.findall('.//b:event',ns):
            raw+=1;key=event.attrib['publicID']
            origins=event.findall('b:origin',ns);mags=event.findall('b:magnitude',ns)
            preferred_o=event.findtext('b:preferredOriginID',namespaces=ns)
            preferred_m=event.findtext('b:preferredMagnitudeID',namespaces=ns)
            origin=next((o for o in origins if o.attrib.get('publicID')==preferred_o),origins[0] if origins else None)
            mag=next((m for m in mags if m.attrib.get('publicID')==preferred_m),mags[0] if mags else None)
            if origin is None or mag is None:continue
            value=lambda parent,path:parent.findtext(path,namespaces=ns)
            fields=[value(origin,'b:time/b:value'),value(origin,'b:latitude/b:value'),
                    value(origin,'b:longitude/b:value'),value(mag,'b:mag/b:value')]
            if any(v is None for v in fields):continue
            t=dt(fields[0]);lat,lon,magnitude=map(float,fields[1:])
            if not math.isfinite(magnitude):continue
            record=(t,lat,lon,magnitude,event.findtext('b:type',default='None',namespaces=ns))
            if key in events:assert events[key]==record,('Versiones contradictorias',key)
            events[key]=record
    r=cfg['region']
    selected={key:v for key,v in events.items() if v[4]==cfg['event_type'] and v[3]>=cfg['minimum_magnitude'] and
        r['min_latitude']<=v[1]<=r['max_latitude'] and r['min_longitude']<=v[2]<=r['max_longitude'] and
        any(a<=v[0]<b for a,b in intervals)}
    return selected,raw


def verify():
    state=read(OUT/'estado.json');assert state['status'] in ['pronosticos_completados','completado']
    lock=read(OUT/'congelacion_ejecucion.json');registration=read(OUT/'registro_previo.json')
    cfg=read(Path(__file__).resolve().parent/'datos_test_202501.json')
    assert not state['new_training'] and not state['model_selection_on_test']
    assert sha(OUT/'registro_previo.json')==lock['registration_sha256']
    for name,digest in lock['sources'].items():assert sha(ROOT/name)==digest,name
    for item in registration['files']:assert sha(ROOT/item['path'])==item['sha256'],item['path']
    dataset=ROOT/cfg['dataset_dir'];meta=read(dataset/'dataset.json')
    assert sha(dataset/'dataset.json')==lock['dataset_sha256']
    assert sha(dataset/'ventanas.csv')==lock['windows'] and sha(dataset/'terremotos_filtrados.csv')==lock['events']
    raw=ROOT/cfg['raw_dir'];sources=read(raw/'fuentes.json');manifest=read(raw/'descargas.json')
    assert dt(registration['registered_utc'])<min(dt(a['started_utc']) for a in manifest['attempts'])
    for name,record in manifest['files'].items():assert sha(ROOT/name)==record['sha256'],name
    for day in meta['days']:
        if day['accepted_windows']:assert sha(dataset/'dias'/day['day']/'muestras.npy')==day['npy_sha256']
    events,raw_count=raw_catalog(sources,cfg)
    normalized={r['event_id']:r for r in rows(dataset/'terremotos_filtrados.csv')}
    assert set(events)==set(normalized),'Filtro de catalogo diferente en parser independiente'
    for key,value in events.items():
        row=normalized[key]
        assert dt(row['origin_utc'])==value[0] and float(row['magnitude'])==value[3]
        assert float(row['latitude'])==value[1] and float(row['longitude'])==value[2]
    times=sorted(v[0] for v in events.values())
    window_list=rows(dataset/'ventanas.csv');windows={r['window_id']:r for r in window_list}
    origins=rows(OUT/'origenes_test.csv');origin_ids={r['window_id'] for r in origins}
    assert len(origins)==len(origin_ids)==state['origins']
    assert [int(r['sample_index']) for r in origins]==lock['ids']
    assert all(dt(r['start_utc'])>=dt(cfg['final_test']['start']) and
               dt(r['end_exclusive_utc'])+timedelta(hours=24)<=dt(cfg['final_test']['end']) for r in origins)
    labels={};persistence={};checked=0
    for r in origins:
        end=dt(r['end_exclusive_utc'])
        for h in [1,6,24]:
            expected=bisect.bisect_left(times,end+timedelta(hours=h))-bisect.bisect_left(times,end)
            assert int(r[f'n_{h}h'])==expected
            labels[(r['window_id'],h)]=expected
            persistence[(r['window_id'],h)]=bisect.bisect_left(times,end)-bisect.bisect_left(times,end-timedelta(hours=h))
            checked+=1
    tasks=read(OUT/'tareas.json');assert len(tasks)==51
    assert len({(t['name'],t['seed']) for t in tasks})==51
    groups=defaultdict(list);seen=set();total=0
    for task in tasks:
        path=ROOT/task['path'];assert sha(path)==task['sha256']
        forecasts=rows(path);assert len(forecasts)==task['rows']
        for row in forecasts:
            h=int(row['horizon_hours']);seed=int(row['seed']);model=row['model'];wid=row['window_id']
            key=(model,seed,h,wid);assert key not in seen;seen.add(key)
            assert row['split']=='test' and row['fold']=='independent_202501'
            assert float(row['observed'])==labels[(wid,h)]
            p=float(row['predicted']);y=float(row['observed'])
            assert math.isfinite(p) and p>=0 and wid in origin_ids
            assert row['end_exclusive_utc']==windows[wid]['end_exclusive_utc']
            if model=='persistence':assert p==persistence[(wid,h)]
            if model=='same_train_mean':assert math.isclose(p,registration['training_means'][[1,6,24].index(h)],abs_tol=1e-12)
            if model=='same_train_median':assert p==registration['training_medians'][[1,6,24].index(h)]
            groups[(model,seed,h)].append((wid,y,p));total+=1
    assert len(groups)==81 and total==81*len(origins)
    metric=[]
    for (model,seed,h),values in sorted(groups.items()):
        assert {v[0] for v in values}==origin_ids and len(values)==len(origin_ids)
        e=[p-y for _,y,p in values];n=len(e)
        dev=[max(p,1e-8)-y+(y*math.log(y/max(p,1e-8)) if y>0 else 0.) for _,y,p in values]
        metric.append({'model':model,'seed':seed,'horizon_hours':h,'n':n,
            'mae':math.fsum(abs(x) for x in e)/n,'rmse':math.sqrt(math.fsum(x*x for x in e)/n),
            'bias':math.fsum(e)/n,'poisson_deviance':2*math.fsum(dev)/n,
            'observed_mean':math.fsum(y for _,y,p in values)/n,'predicted_mean':math.fsum(p for _,y,p in values)/n})
    with (OUT/'metricas_independientes.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(metric[0]));writer.writeheader();writer.writerows(metric)
    # Independently derive the eligible calendar membership, without using select_block.
    expected_ids=[]
    for r in window_list:
        start=dt(r['start_utc']);end=dt(r['end_exclusive_utc'])
        if start<dt(cfg['final_test']['start']) or end+timedelta(hours=24)>dt(cfg['final_test']['end']):continue
        if start.minute%10 or start.second or start.microsecond:continue
        if r['quality_flat'].lower()=='true':continue
        expected_ids.append(r['window_id'])
    assert set(expected_ids)==origin_ids
    assert sha(ROOT/'datos/procesados/CI_GSC_2019Q1/test_utilizado.json')==lock['old_test_marker']
    duplicates=read(OUT/'auditoria_duplicados_locales.json')
    assert duplicates['passed'] and duplicates['exact_sample_duplicates']==0
    first=read(OUT/'primer_acceso_test.json');marker=read(dataset/'test_utilizado.json')
    assert first['signature']==marker['signature']==state['signature']==lock['signature']
    result={'passed':True,'verified_utc':stamp(),'test_origins':len(origins),'expected_calendar_origins':lock['expected_origins'],
        'coverage_fraction':lock['coverage_fraction'],'prediction_rows_checked':total,'model_seed_horizon_groups':len(groups),
        'raw_quakeml_records_parsed':raw_count,'unique_filtered_events_verified':len(events),
        'future_labels_independently_recounted_from_raw_quakeml':checked,
        'persistent_counts_independently_recounted':checked,'catalog_parser':'xml.etree; no ObsPy or pipeline normalization helper',
        'checkpoint_count':len(registration['checkpoints']),'all_models_use_same_origins':True,
        'frozen_protocol_and_sources_unchanged':True,'old_test_marker_unchanged':True,
        'new_model_fitting':False,'model_selection_on_test':False,
        'test_temporal_pretraining_overlap_excluded_by_documentary_chain':True,
        'development_2019_pretraining_overlap_excluded':False}
    result['local_development_new_context_exact_duplicates']=duplicates['exact_sample_duplicates']
    result['utc_assumption']='SCEDC QuakeML origin timestamps without offset are interpreted as UTC.'
    (OUT/'auditoria_resultados.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    state.update(status='completado',audited_utc=stamp(),independent_audit_passed=True)
    (OUT/'estado.json').write_text(json.dumps(state,indent=2)+'\n',encoding='utf-8')
    marker.update(status='completado',first_access_utc=first['first_access_utc'],audited_utc=stamp())
    (dataset/'test_utilizado.json').write_text(json.dumps(marker,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':verify()
