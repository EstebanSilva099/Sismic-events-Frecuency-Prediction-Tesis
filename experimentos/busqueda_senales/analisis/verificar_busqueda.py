"""Verifica artefactos y agrega una media con el mismo periodo de entrenamiento."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from collections import defaultdict
from datetime import datetime,timedelta

ROOT=Path(__file__).resolve().parents[3]
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def path(p):
    result=(ROOT/p).resolve()
    if not result.is_relative_to(ROOT): raise ValueError('Ruta fuera del proyecto')
    return result
def dt(s): return datetime.fromisoformat(s.replace('Z','+00:00'))
def csvrows(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def verify(name):
    folder=path('transformer/resultados/busqueda_senales/'+name)
    state=read(folder/'estado.json')
    jobs=read(folder/'trabajos.json') if (folder/'trabajos.json').exists() else []
    print(f'{name}: {state["status"]}; trabajos terminados={len(jobs)}')
    if state['status']!='completado': return
    cfg=read(folder/'configuracion_utilizada.json')
    assert not cfg['smoke'] and not state['test_evaluated']
    provenance=read(folder/'procedencia.json')
    data=path(cfg['dataset_dir'])
    assert not (data/'test_utilizado.json').exists()
    for p,checksum in provenance['code'].items(): assert sha(path(p))==checksum,p
    assert sha(data/'ventanas.csv')==provenance['windows']
    assert sha(data/'terremotos_filtrados.csv')==provenance['events']
    for key,checksum in provenance['encoders'].items():
        fold,seed=key.split('/')
        assert sha(path(cfg['encoder_source'])/'trabajos'/fold/f'seed_{seed}_ssl/mejor.pt')==checksum
    for job in jobs:
        assert job['reload_verified'] and job['modality']=='waveforms_only'
        assert sha(path(job['checkpoint']))==job['checkpoint_sha256']
        p=folder/'pronosticos'/f'{job["fold"]}_{job["seed"]}_{job["model"]}.csv'
        assert sha(p)==job['predictions_sha256']
    protocol=read(folder/'protocolo_datos.json');checked=0
    for fold in protocol['development_folds']:
        if fold['id'] not in cfg['folds']: continue
        for row in csvrows(folder/f'particiones_{fold["id"]}.csv'):
            assert row['split'] in ['train','validation']
            a,b=(fold['train_start'],fold['train_end']) if row['split']=='train' else (fold['validation_start'],fold['validation_end'])
            assert dt(row['start_utc'])>=dt(a)
            assert dt(row['end_exclusive_utc'])+timedelta(hours=24)<=dt(b)
            checked+=1
    selection=read(folder/'seleccion.json');primary=selection['primary_model']
    primary_jobs=[j for j in jobs if j['model']==primary]
    assert len(primary_jobs)==len(cfg['folds'])*len(cfg['seeds'])
    baseline=defaultdict(list)
    for job in primary_jobs:
        frame=csvrows(folder/'pronosticos'/f'{job["fold"]}_{job["seed"]}_{primary}.csv')
        for h,mu in zip([1,6,24],job['training_means']):
            rows=[r for r in frame if int(r['horizon_hours'])==h]
            errors=[float(mu)-float(r['observed']) for r in rows]
            baseline[h].append((math.fsum(abs(v) for v in errors)/len(errors),
                math.sqrt(math.fsum(v*v for v in errors)/len(errors)),math.fsum(errors)/len(errors)))
    matched=[]
    for h,values in sorted(baseline.items()):
        matched.append({'horizon_hours':h,'mae':math.fsum(v[0] for v in values)/len(values),
            'rmse':math.fsum(v[1] for v in values)/len(values),'bias':math.fsum(v[2] for v in values)/len(values),
            'runs':len(values),'model':'same_split_training_mean'})
    with (folder/'control_media_mismo_train.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(matched[0]));writer.writeheader();writer.writerows(matched)
    summary=csvrows(folder/'resumen_modelos.csv')
    index={(r['model'],int(r['horizon_hours'])):r for r in summary}
    lines=['# Interpretacion ajustada al objetivo de la tesis','',
        'Los predictores nuevos usan solo senales; el catalogo no proporciona conteos historicos como entrada. ',
        'Las mejoras multimodales de rondas anteriores pertenecen a otro conjunto de entradas y no prueban esta hipotesis.','',
        f'Modelo elegido para el brazo temporal SSL: {primary}. Se probaron {len(cfg["candidates"])} configuraciones y se completaron {len(jobs)} ajustes.',
        f'El modelo retuvo epoca cero en {sum(j["best_epoch"]==0 for j in primary_jobs)}/{len(primary_jobs)} corridas. ',
        'Esos casos son pronosticos de media de entrenamiento, no evidencia de informacion predictiva aprendida.','',
        '| Horizonte | Temporal SSL | Media del mismo train | SSL anterior | LSTM comparable |','|---|---:|---:|---:|---:|']
    for h in [1,6,24]:
        mean=next(r['mae'] for r in matched if r['horizon_hours']==h)
        lines.append(f'| {h} h | {float(index[(primary,h)]["mae"]):.4f} | {mean:.4f} | {float(index[("ssl_transformer",h)]["mae"]):.4f} | {float(index[("lstm_matched",h)]["mae"]):.4f} |')
    lines+=['','La referencia de media del mismo train importa porque los modelos historicos necesitan un dia previo de senales; ',
        'los baselines originales entrenaron tambien con el primer dia. Este control evita atribuir a la arquitectura una diferencia debida solamente a esa media.',
        'La exploracion eligio configuraciones con la primera semilla. estabilidad_otras_semillas.csv muestra las otras dos; siguen usando las mismas fechas.',
        'Comparar brazos coincidentes y ajustados individualmente. Una mejora de la perdida de reconstruccion no implica necesariamente mejorar el pronostico.',
        'Todos son resultados de desarrollo con validacion reutilizada; el test final sigue reservado.']
    # Resumen posterior a la busqueda: no sustituye la seleccion registrada.
    groups=defaultdict(list)
    for job in jobs:
        groups[job['model']].append(job)
    expected={(fold,seed) for fold in cfg['folds'] for seed in cfg['seeds']}
    ranking=[]
    for model,model_jobs in groups.items():
        if {(j['fold'],j['seed']) for j in model_jobs}!=expected or len(model_jobs)!=len(expected):
            continue
        extra=[float(j['selected_score']) for j in model_jobs if j['seed']!=selection['selection_seed']]
        ranking.append({'model':model,'runs':len(model_jobs),
            'normalized_mae':math.fsum(float(j['selected_score']) for j in model_jobs)/len(model_jobs),
            'other_seeds_normalized_mae':math.fsum(extra)/len(extra),
            'epoch_zero_runs':sum(j['best_epoch']==0 for j in model_jobs)})
    ranking.sort(key=lambda r:r['normalized_mae'])
    with (folder/'ranking_corridas_completas.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(ranking[0]));writer.writeheader();writer.writerows(ranking)
    best=ranking[0]['model']
    lines+=['','## Mejor resultado observado y controles','',
        'Este ranking descriptivo agrega todas las configuraciones con los nueve pares fold/semilla completos. '
        'No cambia retrospectivamente seleccion.json ni representa una nueva confirmacion independiente.',
        f'El menor criterio agregado corresponde a {best}. '
        'En la exploracion con la primera semilla, el ganador preseleccionado del brazo random fue h24_d32; '
        'h24_d64 tambien se ejecuto como control coincidente de los brazos SSL.','',
        '| Modelo | Criterio normalizado | Otras dos semillas | Epoca cero |',
        '|---|---:|---:|---:|']
    for r in ranking:
        lines.append(f'| {r["model"]} | {r["normalized_mae"]:.6f} | {r["other_seeds_normalized_mae"]:.6f} | {r["epoch_zero_runs"]}/{r["runs"]} |')
    lines+=['','El criterio es el promedio de MAE dividido por la media de entrenamiento por horizonte, '
        'promediado sobre fechas y semillas. Las otras semillas comparten las fechas de validacion; no son un conjunto temporal nuevo.',
        'random designa un encoder de waveform aleatorio y congelado; el Transformer temporal y la cabeza de conteos si se entrenan con etiquetas. '
        'No significa que el pronostico completo sea aleatorio. wave_ssl agrega preentrenamiento del encoder de waveform; '
        'temporal_ssl agrega tambien reconstruccion temporal enmascarada.','',
        '| Modelo | MAE 1 h | MAE 6 h | MAE 24 h | RMSE 24 h | Sesgo 24 h |',
        '|---|---:|---:|---:|---:|---:|']
    for model in [best,primary,'ssl_transformer','lstm_reference','lstm_matched','persistence']:
        values=[float(index[(model,h)]['mae']) for h in [1,6,24]]
        r24=index[(model,24)]
        lines.append(f'| {model} | {values[0]:.4f} | {values[1]:.4f} | {values[2]:.4f} | {float(r24["rmse"]):.4f} | {float(r24["bias"]):+.4f} |')
    lines+=['','El control sin SSL supera al brazo temporal SSL en el MAE global de los tres horizontes. '
        'La ronda no demuestra que SSL sea la causa de una mejora del pronostico. '
        'El LSTM comparable conserva menor MAE a 6 y 24 h. '
        'El control sin SSL presenta menor RMSE y menor sesgo absoluto a 24 h que ese LSTM: '
        'son resultados secundarios, no un reemplazo del criterio principal para declarar una victoria.','',
        '## Actividad elevada: analisis secundario','',
        'Se conservan los intervalos de actividad fijados previamente. Se agregan los errores con peso por numero de origenes '
        'dentro del grupo con objetivo de 24 h superior a 20 eventos. Los mismos origenes aparecen en las tres semillas; '
        'su repeticion no aumenta el numero de realizaciones sismicas independientes.','',
        '| Modelo | MAE | RMSE | Sesgo | Origenes por semilla |',
        '|---|---:|---:|---:|---:|']
    activity=csvrows(folder/'metricas_por_actividad.csv')
    high=[]
    for model in [best,primary,'ssl_transformer','lstm_matched','lstm_reference','persistence']:
        rows=[r for r in activity if r['model']==model and int(r['horizon_hours'])==24 and r['activity']=='>20']
        n=sum(int(r['n']) for r in rows)
        assert n and len({r['seed'] for r in rows})==len(cfg['seeds'])
        item={'model':model,'horizon_hours':24,'activity':'>20','forecast_seed_pairs':n,
            'origins_per_seed':n//len(cfg['seeds']),
            'mae':math.fsum(int(r['n'])*float(r['mae']) for r in rows)/n,
            'rmse':math.sqrt(math.fsum(int(r['n'])*float(r['rmse'])**2 for r in rows)/n),
            'bias':math.fsum(int(r['n'])*float(r['bias']) for r in rows)/n}
        high.append(item)
        lines.append(f'| {model} | {item["mae"]:.4f} | {item["rmse"]:.4f} | {item["bias"]:+.4f} | {item["origins_per_seed"]} |')
    with (folder/'actividad_elevada_24h.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(high[0]));writer.writeheader();writer.writerows(high)
    lines+=['','El SSL temporal reduce el error en este grupo frente al SSL anterior y al LSTM comparable, '
        'pero mantiene una subestimacion considerable. El control random resulta mejor globalmente y el SSL temporal '
        'resulta mejor en este subgrupo; este intercambio debe reportarse completo, sin seleccionar solamente el caso favorable.','',
        '## Conclusion que permiten estos experimentos','',
        'La historia de senales y la regularizacion producen mejoras parciales respecto al Transformer anterior. '
        'No se respalda una superioridad general del metodo SSL sobre el LSTM ni una contribucion positiva general del preentrenamiento. '
        'El resultado defendible es la comparacion controlada, con limitaciones y fallos conservados, y no una mejora garantizada. '
        'Antes de una conclusion final debe fijarse una configuracion y un procedimiento de inferencia compatible, '
        'y evaluarse una sola vez sobre el periodo reservado. El lanzador antiguo ampliacion/ENTRENAR.ps1 '
        'no evalua estos modelos de historia temporal. No se ha invocado el test ni modificado main.tex.']
    (folder/'INTERPRETACION_TESIS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    result={'passed':True,'checkpoints_and_prediction_hash_pairs_verified':len(jobs),'partition_rows_checked':checked,
        'code_files_checked':len(provenance['code']),'encoder_sources_checked':len(provenance['encoders']),
        'primary_epoch_zero_count':sum(j['best_epoch']==0 for j in primary_jobs),'primary_runs':len(primary_jobs),
        'test_still_reserved':True,'matched_training_mean_control':matched,
        'descriptive_best_complete_model':best,'complete_model_ranking':ranking,
        'high_activity_secondary_analysis':high,'pipeline':read(folder/'verificacion.json')}
    (folder/'auditoria_entrega.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',default='senales_temporales_v1')
    verify(p.parse_args().run)
