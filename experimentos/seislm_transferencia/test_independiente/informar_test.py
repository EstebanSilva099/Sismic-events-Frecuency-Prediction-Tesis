"""Informe del test ya auditado, sin seleccion ni modificaciones de modelos."""
from pathlib import Path
import sys,json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import entorno
from entorno import ROOT
import numpy as np
import pandas as pd
from comun import read_json,write_json,sha256
from evaluacion import metric_tables
from registrar_test import OUT

PRIMARY='historia_1h__pretrained'
RANDOM='historia_1h__random'
ORDER=[PRIMARY,RANDOM,'ssl_transformer','supervised_transformer','lstm_reference',
       'lstm_matched','persistence','same_train_mean','same_train_median']
LABELS={PRIMARY:'SeisLM oficial + contexto 1 h (SSL)',RANDOM:'Misma arquitectura sin preentrenamiento',
    'ssl_transformer':'Transformer compacto anterior (SSL)','supervised_transformer':'Transformer compacto sin SSL',
    'lstm_reference':'LSTM original','lstm_matched':'LSTM comparable','persistence':'Persistencia',
    'same_train_mean':'Media de entrenamiento','same_train_median':'Mediana de entrenamiento'}


def uncertainty(predictions,means):
    p=predictions.copy()
    p['abs_error']=np.abs(p.predicted-p.observed)
    averaged=p.groupby(['model','horizon_hours','window_id','end_exclusive_utc'],as_index=False).agg(
        ae=('abs_error','mean'),seeds=('seed','nunique'))
    assert averaged.seeds.eq(3).all()
    averaged['day']=pd.to_datetime(averaged.end_exclusive_utc,utc=True).dt.floor('D')
    all_days=pd.date_range(averaged.day.min(),averaged.day.max(),freq='D')
    dailies={}
    for name in ORDER:
        columns=[]
        for h in [1,6,24]:
            q=averaged[(averaged.model==name)&(averaged.horizon_hours==h)]
            grouped=q.groupby('day').ae.agg(['sum','count']).reindex(all_days,fill_value=0)
            columns.append(grouped[['sum','count']].to_numpy(float))
        dailies[name]=np.stack(columns,axis=1) # [day,horizon,sum/count]
    comparisons=[]
    for name in ORDER:
        if name==PRIMARY:continue
        a=dailies[PRIMARY];b=dailies[name];n=len(a)
        np.testing.assert_array_equal(a[:,:,1],b[:,:,1])
        for block_days in [2,3]:
            rng=np.random.default_rng(20261119)
            starts=rng.integers(0,n,size=(5000,int(np.ceil(n/block_days))))
            ids=((starts[...,None]+np.arange(block_days))%n).reshape(5000,-1)[:,:n]
            ca=a[ids].sum(1);cb=b[ids].sum(1)
            mae_a=ca[:,:,0]/ca[:,:,1];mae_b=cb[:,:,0]/cb[:,:,1]
            reductions=100*(mae_b-mae_a)/mae_b
            totals_a=a.sum(0);totals_b=b.sum(0)
            observed_a=totals_a[:,0]/totals_a[:,1];observed_b=totals_b[:,0]/totals_b[:,1]
            for j,h in enumerate([1,6,24]):
                lo,hi=np.quantile(reductions[:,j],[.025,.975])
                comparisons.append({'candidate':PRIMARY,'reference':name,'horizon':str(h),
                    'block_days':block_days,'relative_mae_reduction_percent':100*(observed_b[j]-observed_a[j])/observed_b[j],
                    'interval95_low':float(lo),'interval95_high':float(hi),'repetitions':5000,'calendar_days':n})
            ga=(mae_a/means).mean(1);gb=(mae_b/means).mean(1)
            lo,hi=np.quantile(100*(gb-ga)/gb,[.025,.975])
            oa=float((observed_a/means).mean());ob=float((observed_b/means).mean())
            comparisons.append({'candidate':PRIMARY,'reference':name,'horizon':'global_normalized',
                'block_days':block_days,'relative_mae_reduction_percent':100*(ob-oa)/ob,
                'interval95_low':float(lo),'interval95_high':float(hi),'repetitions':5000,'calendar_days':n})
    return pd.DataFrame(comparisons)


def draw(summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    short=['SeisLM + SSL','Mismo encoder aleatorio','Transformer compacto SSL','Transformer compacto sin SSL',
           'LSTM original','LSTM comparable','Persistencia','Media train','Mediana train']
    fig,axes=plt.subplots(1,3,figsize=(16,7),constrained_layout=True)
    colors=['#237b83','#bd954d']+['#a4b5be']*7
    for ax,h in zip(axes,[1,6,24]):
        values=[float(summary.loc[(m,h),'mae']) for m in ORDER]
        ax.barh(range(len(ORDER)),values,color=colors)
        ax.set_yticks(range(len(ORDER)),short,fontsize=8);ax.invert_yaxis()
        ax.set_xlim(0,max(values)*1.22);ax.set_xlabel('MAE (eventos)');ax.set_title(f'{h} h')
        ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
        ax.margins(x=.18)
        for i,value in enumerate(values):ax.text(value,i,f' {value:.4f}',va='center',fontsize=7)
    fig.suptitle('Test independiente de enero de 2025 — mismos origenes, modelos congelados\nPromedio de errores entre 3 semillas; menor MAE es mejor',fontsize=13)
    folder=OUT/'graficas';folder.mkdir(exist_ok=True)
    fig.savefig(folder/'mae_test_202501.png',dpi=160);plt.close(fig)


def instrument_audit():
    import xml.etree.ElementTree as ET
    from datetime import datetime
    ns={'s':'http://www.fdsn.org/xml/station/1'}
    result={}
    for period,date in [('2019Q1','2019-01-01'),('TEST_202501','2025-01-01')]:
        path=ROOT/f'datos/originales/CI_GSC_{period}/metadatos/CI_GSC.xml'
        root=ET.parse(path);records=[]
        for channel in root.findall('.//s:Channel',ns):
            name=channel.attrib['code'];begin=channel.attrib.get('startDate','');end=channel.attrib.get('endDate','9999')
            if name not in ['BHE','BHN','BHZ'] or not (begin[:10]<=date<end[:10]):continue
            records.append({'channel':name,'location':channel.attrib.get('locationCode',''),
                'epoch_start':begin,'epoch_end':end,
                'sample_rate_hz':channel.findtext('s:SampleRate',namespaces=ns),
                'azimuth':channel.findtext('s:Azimuth',namespaces=ns),
                'dip':channel.findtext('s:Dip',namespaces=ns),
                'sensitivity':channel.findtext('s:Response/s:InstrumentSensitivity/s:Value',namespaces=ns),
                'input_units':channel.findtext('s:Response/s:InstrumentSensitivity/s:InputUnits/s:Name',namespaces=ns)})
        result[period]={'source':str(path.relative_to(ROOT)),'sha256':sha256(path),'channels':records}
    write_json(OUT/'instrumentacion_2019_2025.json',result)
    return result


def report():
    audit=read_json(OUT/'auditoria_resultados.json');assert audit['passed']
    state=read_json(OUT/'estado.json');assert state['status']=='completado'
    registration=read_json(OUT/'registro_previo.json')
    tasks=read_json(OUT/'tareas.json')
    predictions=pd.concat([pd.read_csv(ROOT/t['path']) for t in tasks],ignore_index=True)
    metric,daily,activity=metric_tables(predictions)
    metric.to_csv(OUT/'metricas.csv',index=False);daily.to_csv(OUT/'metricas_por_dia.csv',index=False)
    activity.to_csv(OUT/'metricas_por_actividad.csv',index=False)
    independent=pd.read_csv(OUT/'metricas_independientes.csv')
    common=metric[metric.subset=='todas'].merge(independent,on=['model','seed','horizon_hours'],
        suffixes=('_pipeline','_audit'),validate='one_to_one')
    assert len(common)==81
    for field in ['mae','rmse','bias','poisson_deviance']:
        np.testing.assert_allclose(common[field+'_pipeline'],common[field+'_audit'],rtol=1e-10,atol=1e-10)
    summary=independent.groupby(['model','horizon_hours'],as_index=False).agg(
        mae=('mae','mean'),mae_seed_sd=('mae','std'),rmse=('rmse','mean'),bias=('bias','mean'),
        poisson_deviance=('poisson_deviance','mean'),observed_mean=('observed_mean','mean'),
        predicted_mean=('predicted_mean','mean'),seeds=('seed','size'))
    assert summary.seeds.eq(3).all()
    summary.to_csv(OUT/'resumen_modelos.csv',index=False)
    index=summary.set_index(['model','horizon_hours'])
    intervals=uncertainty(predictions,np.asarray(registration['training_means']))
    intervals.to_csv(OUT/'comparaciones_bloques.csv',index=False)
    globalrows=[]
    for name in ORDER:
        value=float(np.mean([index.loc[(name,h),'mae']/mu for h,mu in zip([1,6,24],registration['training_means'])]))
        globalrows.append({'model':name,'criterion_global_normalized_mae':value})
    pd.DataFrame(globalrows).to_csv(OUT/'criterio_global.csv',index=False)
    instrument=instrument_audit()
    before={c['channel']:c for c in instrument['2019Q1']['channels']}
    after={c['channel']:c for c in instrument['TEST_202501']['channels']}
    gains=[]
    for channel in ['BHE','BHN','BHZ']:
        if channel in before and channel in after:
            gains.append((channel,before[channel]['sensitivity'],after[channel]['sensitivity']))
    lines=['# Resultado del nuevo test independiente: enero de 2025','',
        f'**Evaluacion terminada y auditada: {audit["test_origins"]:,} origenes comunes, '
        f'{audit["coverage_fraction"]:.2%} de cobertura del calendario evaluable, '
        f'{audit["prediction_rows_checked"]:,} predicciones comprobadas.**','',
        'Se usaron los checkpoints ya fijados del ultimo fold de desarrollo, con etiquetas de entrenamiento de enero/febrero de 2019 '
        'y seleccion previa con la primera mitad de marzo de 2019. No hubo reentrenamiento, calibracion ni seleccion con enero de 2025. '
        'El promedio corresponde a errores de tres semillas, no al mejor modelo de una semilla ni a un ensemble ajustado.','',
        '## MAE: menor es mejor','',
        '| Modelo | 1 h | 6 h | 24 h |','|---|---:|---:|---:|']
    for name in ORDER:
        lines.append(f'| {LABELS[name]} | '+ ' | '.join(f'{index.loc[(name,h),"mae"]:.4f}' for h in [1,6,24])+' |')
    lines+=['','## Diferencias del candidato principal','',
        '| Referencia | Horizonte | Reduccion relativa de MAE | Intervalo descriptivo 95%, bloques 2 dias |',
        '|---|---:|---:|---:|']
    for ref in ['lstm_matched',RANDOM,'same_train_median','same_train_mean','persistence']:
        for h in ['1','6','24','global_normalized']:
            row=intervals[(intervals.reference==ref)&(intervals.horizon==h)&(intervals.block_days==2)].iloc[0]
            lines.append(f'| {LABELS[ref]} | {h} | {row.relative_mae_reduction_percent:+.2f}% | '
                         f'[{row.interval95_low:+.2f}%, {row.interval95_high:+.2f}%] |')
    refs=['lstm_reference','lstm_matched','persistence','same_train_mean','same_train_median']
    wins=[h for h in [1,6,24] if all(index.loc[(PRIMARY,h),'mae']<index.loc[(r,h),'mae'] for r in refs)]
    lines+=['','Una reduccion positiva favorece al candidato. El criterio global normaliza cada MAE por su media '
        'de entrenamiento de 2019 y promedia los tres horizontes; no se cambio despues del test. '
        'Los intervalos son descriptivos, con 5.000 replicas y semillas promediadas por origen. '
        'Se incluyen bloques de tres dias como sensibilidad en comparaciones_bloques.csv; un mes no asegura independencia sismica.','',
        'El candidato supera numericamente a todas las referencias constantes y baselines neuronales listados en: '
        +(', '.join(f'{h} h' for h in wins) if wins else 'ningun horizonte')+'. '
        'Las comparaciones frente al control aleatorio son las que examinan el aporte del preentrenamiento; '
        'las diferencias frente al prototipo compacto incluyen arquitectura, capacidad y preprocesamiento.','',
        '## Independencia y procedencia del preentrenamiento','',
        'La auditoria documental vinculo el bundle usado con el archivo original enlazado en el repositorio de octubre de 2024. '
        'El archivo original conserva una fecha de modificacion en 2024, su checksum coincide y los 121 tensores portables '
        'tienen correspondencia exacta de bytes en sus storages. Se descarta por esa cadena el solapamiento temporal con '
        'las senales del contexto de diciembre de 2024 y el test de enero de 2025. No se deserializo pickle.',
        'Esta exclusion no demuestra que el desarrollo de 2019 carezca de trazas coincidentes con las colecciones externas. '
        'No se dispone de un manifiesto individual completo de ese preentrenamiento. La evidencia y sus limites estan en '
        '[AUDITORIA_SOLAPAMIENTO.md](AUDITORIA_SOLAPAMIENTO.md) y auditoria_solapamiento.json.','',
        'Como comprobacion local adicional, se compararon hashes de 8.318 ventanas del contexto nuevo con 105.113 '
        'ventanas no planas de desarrollo de 2019: cero duplicados exactos. Esta comprobacion no incluye todas '
        'las trazas externas y no debe presentarse como una deduplicacion exhaustiva de las ocho colecciones.','',
        '## Condiciones que afectan la interpretacion','',
        '- Los 32 dias descargados incluyen diciembre 31 solo para historia. La purga comun de 24 h deja origenes '
        'de enero 1--30; los tres horizontes comparten exactamente los mismos origenes. Los descartes de integridad '
        'y ventanas planas no se sustituyeron por dias mas favorables.',
        '- Es una estacion y un salto temporal de aproximadamente seis anos. Cambios de sismicidad, ruido, '
        'instrumentacion y catalogo pueden afectar la transferencia. Las epocas, sensibilidad y orientaciones '
        'se documentan en instrumentacion_2019_2025.json; no se ajustaron correcciones mirando el test.',
        '- Los baselines antiguos conservan su preprocesamiento y seis horas iniciales adicionales de entrenamiento. '
        'Los dos brazos nuevos si coinciden en arquitectura, cabeza y presupuesto de desarrollo. Las constantes '
        'usan las etiquetas exactas del nuevo train fijado.',
        '- La sensibilidad instrumental cambio respecto a 2019. Esto puede afectar especialmente al LSTM original, '
        'cuya normalizacion usa estadisticas globales de cuentas de 2019. Para valorar la mejora se debe '
        'priorizar tambien LSTM comparable y control aleatorio, que normalizan por ventana y canal. '
        'Esa normalizacion reduce diferencias de ganancia constante; no corrige toda la respuesta espectral '
        'ni demuestra que la instrumentacion sea equivalente.',
        '- Catalogo retrospectivo con filtros M>=1 y region fija: se verificaron las consultas y conteos, '
        'sin demostrar completitud de deteccion ni disponibilidad en tiempo real. Persistencia asume que los eventos '
        'anteriores ya estaban reportados.',
        '- Los objetivos vecinos comparten terremotos. metricas.csv tambien conserva una evaluacion descriptiva '
        'con objetivos no solapados. Las semillas no se cuentan como tres meses nuevos.',
        '- El test anterior no se modifico. Enero de 2025 ya esta consumido y no debe usarse para elegir nuevas '
        'variantes y seguir llamandolo test intacto.','',
        'Sensibilidades registradas (cuentas por unidad de entrada, segun StationXML):','',
        '| Canal | Epoca de 2019 | Epoca de 2025 |','|---|---:|---:|',
        *[f'| {channel} | {a} | {b} |' for channel,a,b in gains],'',
        '## Comprobaciones','',
        f'La auditoria independiente leyo {audit["raw_quakeml_records_parsed"]:,} registros QuakeML con un parser XML distinto '
        f'y verifico {audit["unique_filtered_events_verified"]:,} eventos unicos tras filtros. '
        f'Recalculo {audit["future_labels_independently_recounted_from_raw_quakeml"]:,} etiquetas futuras y el mismo numero '
        'de conteos de persistencia desde esos XML; comprobo pertenencia de origenes, hashes de datos y checkpoints '
        'y MAE/RMSE/sesgo/desviancia desde las predicciones. Antes del test, los 42 checkpoints reprodujeron '
        '1.728 predicciones antiguas con error absoluto maximo 4,1e-6.','',
        'Fuentes locales: registro_previo.json, congelacion_ejecucion.json, origenes_test.csv, tareas.json, '
        'pronosticos/, auditoria_resultados.json, metricas_independientes.csv, resumen_modelos.csv, '
        'comparaciones_bloques.csv y auditoria_solapamiento.json.','']
    (OUT/'RESULTADOS_TEST.md').write_text('\n'.join(lines),encoding='utf-8')
    draw(index)
    print(summary[['model','horizon_hours','mae']].to_string(index=False))
    print('Informe y figura generados a partir del test auditado; ninguna configuracion fue seleccionada con estos resultados.')


if __name__=='__main__':report()
