"""Comparacion completa de desarrollo; las fechas reservadas nuevas no se abren."""
import entorno
from entorno import ROOT
import math
import numpy as np
import pandas as pd
from comun import read_json,write_json,sha256,project_path,relative,require
from evaluacion import metric_tables


def references(output,cfg,store,partitions):
    source=project_path(cfg['reference_run']);source_cfg=read_json(source/'configuracion_utilizada.json')
    sources=[]
    for fold,(train,val) in partitions.items():
        ids=store.windows.iloc[val].window_id
        expected=store.windows.iloc[val].set_index('window_id')
        for seed_index,seed in enumerate(cfg['seeds']):
            oldseed=source_cfg['seeds'][seed_index]
            for model in source_cfg['models']:
                for h in [1,6,24]:
                    path=source/'pronosticos'/f'{fold}_seed_{oldseed}_h{h}_{model}.csv'
                    part=pd.read_csv(path)
                    part=part.set_index('window_id').loc[ids].reset_index()
                    np.testing.assert_array_equal(part.observed.to_numpy(),expected.loc[ids,f'n_{h}h'].to_numpy())
                    part['source_seed']=oldseed;part['seed']=seed
                    destination=output/'pronosticos'/f'referencia_{fold}_{seed}_h{h}_{model}.csv'
                    part.to_csv(destination,index=False)
                    sources.append({'source':relative(path),'sha256':sha256(path),
                        'output':relative(destination),'output_sha256':sha256(destination)})
            for name,fn in [('same_train_mean',np.mean),('same_train_median',np.median)]:
                frames=[]
                for h in [1,6,24]:
                    y=store.windows[f'n_{h}h'].to_numpy(float)
                    frames.append(pd.DataFrame({'window_id':ids.to_numpy(),
                        'end_exclusive_utc':store.windows.iloc[val].end_exclusive_utc.to_numpy(),
                        'fold':fold,'seed':seed,'horizon_hours':h,'model':name,'split':'validation',
                        'observed':y[val],'predicted':np.full(len(val),fn(y[train]))}))
                pd.concat(frames,ignore_index=True).to_csv(output/'pronosticos'/f'referencia_{fold}_{seed}_{name}.csv',index=False)
    write_json(output/'procedencia_referencias.json',sources)


def reports(output,cfg,store,partitions,jobs):
    references(output,cfg,store,partitions)
    predictions=pd.concat([pd.read_csv(p) for p in sorted((output/'pronosticos').glob('*.csv'))],ignore_index=True)
    metric,daily,activity=metric_tables(predictions)
    metric.to_csv(output/'metricas.csv',index=False);daily.to_csv(output/'metricas_por_dia.csv',index=False)
    activity.to_csv(output/'metricas_por_actividad.csv',index=False)
    checked=0
    for key,part in predictions.groupby(['fold','seed','horizon_hours','model']):
        selected=metric[(metric.fold==key[0])&(metric.seed==key[1])&(metric.horizon_hours==key[2])&
            (metric.model==key[3])&(metric.subset=='todas')].iloc[0]
        errors=[float(p)-float(y) for p,y in zip(part.predicted,part.observed)]
        n=len(errors);expected=[math.fsum(abs(e) for e in errors)/n,
            math.sqrt(math.fsum(e*e for e in errors)/n),math.fsum(errors)/n]
        np.testing.assert_allclose([selected.mae,selected.rmse,selected.bias],expected,rtol=1e-10,atol=1e-10)
        checked+=3
    summary=metric[metric.subset=='todas'].groupby(['model','horizon_hours'],as_index=False).agg(
        mae=('mae','mean'),mae_sd=('mae','std'),rmse=('rmse','mean'),bias=('bias','mean'),
        poisson_deviance=('poisson_deviance','mean'),runs=('mae','size'))
    summary.to_csv(output/'resumen_modelos.csv',index=False)
    selection=read_json(output/'seleccion.json');primary=selection['primary_model']
    complete=summary[summary.runs==len(cfg['seeds'])*len(cfg['folds'])]
    index=summary.set_index(['model','horizon_hours'])
    controls=selection['winners_by_arm']['random']+'__random'
    matched=selection['winners_by_arm']['pretrained']+'__random'
    names=['same_train_mean','same_train_median','mean','persistence','lstm_reference','lstm_matched',
           'ssl_transformer','supervised_transformer']
    names+=list(dict.fromkeys([controls,matched,primary]))
    comparisons=[]
    for reference in list(dict.fromkeys(names)):
        if reference==primary:continue
        for h in [1,6,24]:
            a,b=float(index.loc[(primary,h),'mae']),float(index.loc[(reference,h),'mae'])
            comparisons.append({'candidate':primary,'reference':reference,'horizon_hours':h,
                'mae_candidate':a,'mae_reference':b,'relative_reduction_percent':100*(b-a)/b,'delta_mae':a-b})
    pd.DataFrame(comparisons).to_csv(output/'comparaciones_medias.csv',index=False)
    lines=['# Transferencia oficial de SeisLM: resultados de desarrollo','',
        '**Prueba tecnica: no usar para conclusiones.**' if cfg['integration'] else
        '**Desarrollo exploratorio. No se evaluo un nuevo test independiente.**','',
        f'Se completaron {len(jobs)} ajustes de conteos. El candidato preentrenado seleccionado es {primary}.',
        f'Control aleatorio ajustado: {controls}. Control de la misma configuracion: {matched}.',
        'El encoder oficial Base permanece congelado. Los adaptadores temporales se entrenan con etiquetas. '
        'Todos los predictores son senales; el catalogo proporciona etiquetas y persistencia de referencia.','',
        '## MAE promedio de modelos con todas las corridas','',
        '| Modelo | 1 h | 6 h | 24 h | Corridas/horizonte |','|---|---:|---:|---:|---:|']
    for model in names:
        values=[index.loc[(model,h)] for h in [1,6,24]]
        lines.append(f'| {model} | {values[0].mae:.4f} | {values[1].mae:.4f} | {values[2].mae:.4f} | {int(values[0].runs)} |')
    lines+=['','Los otros intentos se conservan en resumen_modelos.csv, trabajos.json y ranking_exploracion.csv. '
        'Los candidatos que no pasaron a estabilidad tienen menos corridas y no son una confirmacion comparable.','',
        '## Diferencias del candidato preentrenado','',
        '| Referencia | Horizonte | Reduccion relativa MAE |','|---|---:|---:|']
    for row in comparisons:
        lines.append(f'| {row["reference"]} | {row["horizon_hours"]} h | {row["relative_reduction_percent"]:+.2f}% |')
    zero=sum(j['best_epoch']==0 for j in jobs if j['model']==primary)
    total=sum(j['model']==primary for j in jobs)
    lines+=['','Una reduccion negativa significa deterioro. No se selecciona la mejor semilla o un unico horizonte despues de observar los resultados.',
        f'El candidato principal retuvo epoca cero en {zero}/{total} corridas. Esos casos conservan la media inicial, sin beneficio aprendido.',
        'La configuracion se eligio con la primera semilla y los tres folds; las otras semillas usan las mismas fechas. '
        'No son validacion temporal independiente ni nuevos episodios sismicos.','',
        '## Limites de la comparacion','',
        '- El modelo actual concatena dos embeddings oficiales de 240 valores, uno por mitad de 30 s de cada minuto; conserva su orden. '
        'El contexto de 1/6 h usa ventanas observadas de un minuto cada cinco minutos, no senal continua a todos los segundos de esas horas.',
        '- Se usa el orden ZNE exigido por el bundle. Las amplitudes almacenadas siguen siendo ENZ y 40 Hz.',
        '- Media/mediana same_train usan exactamente el nuevo train. Las referencias originales incluyen las primeras seis horas '
        'que se excluyen ahora para asegurar historia; conservan sus pesos y su preprocesamiento originales.',
        '- Las semillas de referencias antiguas se asignan por posicion (20261109/10/11 a 20261119/20/21). '
        'La comparacion entre los dos brazos nuevos si mantiene la misma inicializacion de la cabeza y presupuesto.',
        '- Los pesos externos combinan ocho datasets. No se ha descartado solapamiento de todas sus trazas con nuestro desarrollo de 2019. '
        'No presentar esta ronda como evidencia estrictamente prospectiva del beneficio de preentrenar.',
        '- El test anterior de marzo ya se uso y no se reabrio para seleccionar esta ronda. Su marcador se conserva.',
        '- La reserva nueva de enero de 2025 no se descargo ni se evaluo. Antes de usarla se necesita verificar cobertura, '
        'compatibilidad y procedencia de los pesos y fijar el protocolo final.',
        '- No se afirma superioridad del SSL por mejorar frente al encoder compacto: hay que superar tambien el control aleatorio de la misma arquitectura.',
        '- Revisar RMSE, sesgo, desviancia y errores por actividad y fecha; no cambiar el criterio principal para fabricar una mejora.','',
        'Fuentes: PROTOCOLO.md del experimento, procedencia.json, procedencia_referencias.json, seleccion.json, '
        'configuracion_utilizada.json, metricas.csv y los pronosticos conservados.']
    (output/'LEER_RESULTADOS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    draw(complete,names,output)
    return checked


def draw(summary,names,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(17,6),constrained_layout=True)
    for ax,h in zip(axes,[1,6,24]):
        values=summary[summary.horizon_hours==h].set_index('model').loc[names]
        colors=['#227b83' if n.endswith('__pretrained') else '#c7a25a' if n.endswith('__random') else '#a8b8c0' for n in names]
        ax.bar(range(len(names)),values.mae,color=colors)
        ax.set_xticks(range(len(names)),names,rotation=65,ha='right',fontsize=7)
        ax.set_title(f'{h} h');ax.set_ylabel('MAE (eventos)');ax.set_ylim(bottom=0)
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('Transferencia de SeisLM: desarrollo con entradas de senales\nValidacion reutilizada; sin nuevo test independiente')
    (output/'graficas').mkdir(exist_ok=True);fig.savefig(output/'graficas/comparacion_mae.png',dpi=170);plt.close(fig)
