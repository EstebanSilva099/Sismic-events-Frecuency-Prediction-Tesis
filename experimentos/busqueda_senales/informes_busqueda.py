"""Todas las pruebas y seleccion visibles; no convierte validacion en test."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from comun import read_json,require
from evaluacion import metric_tables,paired_block_comparison

def reports(folder,cfg,jobs,winners):
    predictions=pd.concat([pd.read_csv(p) for p in sorted((folder/'pronosticos').glob('*.csv'))],ignore_index=True)
    metric,daily,activity=metric_tables(predictions)
    for name,table in [('metricas',metric),('metricas_por_dia',daily),('metricas_por_actividad',activity)]:
        table.to_csv(folder/(name+'.csv'),index=False)
    main=metric[metric.subset=='todas']
    summary=main.groupby(['model','horizon_hours']).agg(mae=('mae','mean'),mae_sd=('mae','std'),
        rmse=('rmse','mean'),bias=('bias','mean'),poisson_deviance=('poisson_deviance','mean'),runs=('mae','size')).reset_index()
    summary.to_csv(folder/'resumen_modelos.csv',index=False)
    stability=main[main.seed!=cfg['seeds'][0]].groupby(['model','horizon_hours']).agg(mae=('mae','mean'),
        rmse=('rmse','mean'),bias=('bias','mean'),runs=('mae','size')).reset_index()
    stability.to_csv(folder/'estabilidad_otras_semillas.csv',index=False)
    primary=winners['temporal_ssl']+'__temporal_ssl'
    refs=[winners['random']+'__random',winners['wave_ssl']+'__wave_ssl',winners['temporal_ssl']+'__random',
        winners['temporal_ssl']+'__wave_ssl',winners['temporal_ssl']+'__wave_ssl__mlp',
        'ssl_transformer','supervised_transformer','lstm_reference','lstm_matched','persistence','mean','training_median']
    refs=list(dict.fromkeys(refs))
    comparisons=[]
    for reference in refs:
        pair=predictions[predictions.model.isin([primary,reference])].copy()
        pair['model']=pair.model.map({primary:'ssl_transformer',reference:'supervised_transformer'})
        table=paired_block_comparison(pair,**cfg['bootstrap'])
        if len(table):
            table['candidate'],table['reference']=primary,reference
            comparisons.append(table)
    if comparisons: pd.concat(comparisons,ignore_index=True).to_csv(folder/'comparaciones_pareadas.csv',index=False)
    table=summary.set_index(['model','horizon_hours'])
    show=['mean','training_median','persistence','lstm_reference','lstm_matched','ssl_transformer','supervised_transformer',
        winners['random']+'__random',winners['wave_ssl']+'__wave_ssl',primary,
        winners['temporal_ssl']+'__random',winners['temporal_ssl']+'__wave_ssl',
        winners['temporal_ssl']+'__random__mlp',winners['temporal_ssl']+'__wave_ssl__mlp']
    show=list(dict.fromkeys(show))
    lines=['# Busqueda de parametros: pronosticos con senales solamente','',
        '**Integracion tecnica; no usar para conclusiones.**' if cfg['smoke'] else
        '**Resultados exploratorios de desarrollo. El test final no fue examinado.**','',
        'El catalogo se uso para etiquetas y persistencia de referencia. Ningun candidato recibe sus conteos pasados.',
        'Las variantes hibridas de rondas anteriores usan entradas adicionales y no compiten por la seleccion principal de esta ronda.','',
        '## Seleccion y presupuesto','',f'Se completaron {len(jobs)} ajustes de conteos.',
        'Cada control tuvo el mismo conjunto de cinco configuraciones en exploracion. Los ganadores se eligieron con la primera ',
        'semilla y las tres fechas, antes de usar las otras dos semillas. Es estabilidad sobre fechas conocidas, no validacion independiente.','']
    for arm,candidate in winners.items(): lines.append(f'- {arm}: {candidate}.')
    lines+=['','## MAE promedio (menor es mejor)','','| Modelo | 1 h | 6 h | 24 h | Corridas por horizonte |','|---|---:|---:|---:|---:|']
    for name in show:
        values=[table.loc[(name,h),'mae'] for h in [1,6,24]]
        runs=int(table.loc[(name,1),'runs'])
        lines.append('| '+name+' | '+' | '.join(f'{v:.4f}' for v in values)+f' | {runs} |')
    lines+=['','## Diferencias del candidato temporal SSL','','| Referencia | Horizonte | Reduccion relativa MAE |','|---|---:|---:|']
    for name in ['ssl_transformer','lstm_matched',winners['temporal_ssl']+'__random',winners['temporal_ssl']+'__wave_ssl']:
        for h in [1,6,24]:
            value,base=table.loc[(primary,h),'mae'],table.loc[(name,h),'mae']
            lines.append(f'| {name} | {h} h | {100*(base-value)/base:+.2f}% |')
    lines+=['','Una reduccion negativa significa deterioro. Consultar RMSE, sesgo y desviancia, no solo MAE.',
        'Los hiperparametros de los controles tambien se seleccionaron con validacion; se muestran controles coincidentes y ajustados individualmente.','',
        '## Como interpretar el resultado','',
        'La busqueda elige el menor criterio medio de MAE dividido por medias de entrenamiento, no la mejor semilla ni el mejor dia. ',
        'Los cuadros completos de ranking_exploracion.csv y trabajos.json conservan todos los intentos, incluidos los desfavorables.',
        'Epoch 0 indica que se retuvo la media inicial; ese caso no demuestra una contribucion predictiva aprendida.',
        'random frente a wave_ssl estudia el preentrenamiento del encoder de un minuto; wave_ssl frente a temporal_ssl estudia el SSL temporal.',
        'Los MLP usan las mismas entradas y presupuesto, agregadas sin atencion temporal. La binomial negativa estima dispersion solo en train y sigue prediciendo una media.',
        'Una mejora en esta validacion reutilizada puede ser optimista. Las semillas comparten fechas, los objetivos se solapan y los intervalos por bloques son descriptivos.',
        'El test del 16 de marzo al 1 de abril permanece reservado. Una estacion y tres meses no establecen generalizacion ni completitud del catalogo.',
        'No se modifican los resultados anteriores ni main.tex para presentar una mejora todavia no confirmada.']
    (folder/'LEER_RESULTADOS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    checked=0
    for keys,part in predictions.groupby(['fold','seed','horizon_hours','model','split']):
        row=main[(main.fold==keys[0])&(main.seed==keys[1])&(main.horizon_hours==keys[2])&(main.model==keys[3])&(main.split==keys[4])].iloc[0]
        errors=[float(p)-float(y) for p,y in zip(part.predicted,part.observed)]
        np.testing.assert_allclose([row.mae,row.rmse,row.bias],[sum(abs(e) for e in errors)/len(errors),
            (sum(e*e for e in errors)/len(errors))**.5,sum(errors)/len(errors)],rtol=1e-10,atol=1e-10)
        checked+=3
    draw(folder,summary,show,cfg)
    return {'prediction_rows':len(predictions),'metrics_independently_recomputed':checked}

def draw(folder,summary,names,cfg):
    os.environ.setdefault('MPLCONFIGDIR',str(folder/'.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=[n for n in names if n!='persistence']
    labels={'mean':'Media','training_median':'Mediana','lstm_reference':'LSTM 40 Hz','lstm_matched':'LSTM 100 Hz',
            'ssl_transformer':'SSL minuto original','supervised_transformer':'Sin SSL original'}
    graphs=folder/'graficas';graphs.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(20,7))
    for ax,h in zip(axes,[1,6,24]):
        d=summary[summary.horizon_hours==h].set_index('model').loc[names]
        ax.bar(range(len(d)),d.mae,color=['#a9b5c1' if n in labels else '#247b87' for n in names])
        ax.errorbar(range(len(d)),d.mae,yerr=d.mae_sd.fillna(0),fmt='none',color='#24313b',capsize=2)
        ax.set_xticks(range(len(d)),[labels.get(n,n.replace('__','\n')) for n in names],rotation=50,ha='right',fontsize=8)
        ax.set(title=f'{h} h',ylabel='MAE (eventos)',ylim=(0,None));ax.grid(axis='y',alpha=.2)
    fig.suptitle('Desarrollo con entradas de senales: busqueda acotada\nBarras: DE entre folds/semillas, no intervalos de confianza')
    fig.tight_layout();fig.savefig(graphs/'comparacion_senales.png',dpi=170);fig.savefig(graphs/'comparacion_senales.pdf');plt.close(fig)
