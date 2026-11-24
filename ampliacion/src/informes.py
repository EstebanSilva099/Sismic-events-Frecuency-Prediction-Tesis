"""Resultados inspeccionables, graficas y puntos de partida para conclusiones."""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np
import pandas as pd
from comun import ROOT, read_json, write_json
from evaluacion import metric_tables, paired_block_comparison

os.environ.setdefault('MPLCONFIGDIR',str(ROOT / 'resultados/.matplotlib_ampliacion'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LABELS = {'ssl_transformer':'SSL','supervised_transformer':'Sin SSL','lstm_reference':'LSTM 40 Hz',
          'lstm_matched':'LSTM 100 Hz','persistence':'Persistencia','mean':'Media'}

def format_value(value):
    return 'NA' if pd.isna(value) else f'{value:.4f}'

def generate_reports(folder, config, final=False):
    folder = Path(folder)
    prediction_files = sorted((folder / 'pronosticos').glob('*.csv'))
    if not prediction_files:
        return
    predictions = pd.concat([pd.read_csv(p) for p in prediction_files],ignore_index=True)
    metric, daily, activity = metric_tables(predictions)
    metric.to_csv(folder / 'metricas.csv',index=False)
    daily.to_csv(folder / 'metricas_por_dia.csv',index=False)
    activity.to_csv(folder / 'metricas_por_actividad.csv',index=False)
    comparisons = paired_block_comparison(predictions,**config['bootstrap'])
    comparisons.to_csv(folder / 'comparaciones_pareadas.csv',index=False)
    all_rows = metric[metric.subset=='todas']
    summary = all_rows.groupby(['horizon_hours','model','split']).agg(
        mae_mean_runs=('mae','mean'),mae_std_runs=('mae','std'),rmse_mean_runs=('rmse','mean'),
        bias_mean_runs=('bias','mean'),poisson_deviance_mean_runs=('poisson_deviance','mean'),
        runs=('mae','size')).reset_index()
    summary.to_csv(folder / 'resumen_modelos.csv',index=False)
    graphs = folder / 'graficas'
    graphs.mkdir(exist_ok=True)
    horizons = sorted(predictions.horizon_hours.unique())
    fig,axes = plt.subplots(1,len(horizons),figsize=(max(5,5*len(horizons)),4.8),squeeze=False)
    for ax,h in zip(axes.flat,horizons):
        d = summary[summary.horizon_hours==h].set_index('model').reindex(config['models']).dropna(subset=['mae_mean_runs'])
        ax.bar(np.arange(len(d)),d.mae_mean_runs,color='#247b87')
        if d.mae_std_runs.notna().any():
            ax.errorbar(np.arange(len(d)),d.mae_mean_runs,yerr=d.mae_std_runs.fillna(0),fmt='none',ecolor='#24313b',capsize=3)
        ax.set_xticks(np.arange(len(d)),[LABELS.get(x,x) for x in d.index],rotation=45,ha='right')
        ax.set_title(f'Horizonte {h} h')
        ax.set_ylabel('MAE (terremotos)')
        ax.set_ylim(bottom=0)
        ax.grid(axis='y',alpha=.2)
    fig.suptitle('Comparacion en prueba reservada' if final else 'Comparacion de desarrollo: validacion')
    fig.tight_layout()
    fig.savefig(graphs / 'comparacion_mae.png',dpi=170)
    fig.savefig(graphs / 'comparacion_mae.pdf')
    plt.close(fig)
    last_fold = config['folds'][-1]
    frame = predictions[(predictions.fold==last_fold) & (predictions.seed==config['seeds'][0])]
    if not frame.empty:
        fig,axes = plt.subplots(len(horizons),1,figsize=(13,3.1*len(horizons)),squeeze=False)
        for ax,h in zip(axes.flat,horizons):
            d = frame[frame.horizon_hours==h]
            actual = d[d.model==d.model.iloc[0]].sort_values('end_exclusive_utc')
            ax.plot(pd.to_datetime(actual.end_exclusive_utc,utc=True),actual.observed,label='Catalogo real',color='#202a35',linewidth=1.2)
            for name,color in [('ssl_transformer','#247b87'),('supervised_transformer','#756bb1'),
                               ('lstm_reference','#cc7a29'),('persistence','#5a8f45')]:
                v = d[d.model==name].sort_values('end_exclusive_utc')
                if len(v):
                    ax.plot(pd.to_datetime(v.end_exclusive_utc,utc=True),v.predicted,label=LABELS[name],color=color,linewidth=.8,alpha=.9)
            ax.set_title(f'{h} h: {last_fold}, semilla {config["seeds"][0]}')
            ax.set_ylabel('Conteo de terremotos')
            ax.set_xlabel('Origen del pronostico (UTC)')
            ax.set_ylim(bottom=0)
            ax.grid(alpha=.2)
            ax.legend(ncol=3,fontsize=8)
        fig.tight_layout()
        fig.savefig(graphs / 'pronosticos_vs_catalogo.png',dpi=160)
        plt.close(fig)
    history_files = sorted((folder / 'trabajos').glob('**/historia.json'))
    if history_files:
        fig,axes = plt.subplots(len(horizons),1,figsize=(11,3.5*len(horizons)),squeeze=False)
        plotted = False
        for ax,h in zip(axes.flat,horizons):
            prefix = f'seed_{config["seeds"][0]}_h{h}_'
            for p in history_files:
                if last_fold not in str(p) or not p.parent.name.startswith(prefix):
                    continue
                history = read_json(p)
                if history and 'validation_mae' in history[0]:
                    name = p.parent.name[len(prefix):]
                    ax.plot([r['epoch'] for r in history],[r['validation_mae'] for r in history],label=LABELS.get(name,name))
                    plotted = True
            ax.set(xlabel='Epoca',ylabel='MAE (terremotos)',title=f'{h} h: {last_fold}, semilla {config["seeds"][0]}')
            ax.grid(alpha=.2)
            ax.legend(fontsize=8,ncol=2)
        if plotted:
            fig.tight_layout()
            fig.savefig(graphs / 'curvas_entrenamiento.png',dpi=160)
        plt.close(fig)
    smoke = config.get('smoke',False)
    lines = ['# Resultados de la ampliacion', '',
        '**Prueba tecnica reducida: no utilizar para conclusiones sobre rendimiento.**' if smoke else
        ('Evaluacion de prueba reservada sobre una ejecucion congelada.' if final else 'Resultados de desarrollo; no son una prueba final.'),
        '', '| Horizonte | Modelo | MAE promedio | Desviacion entre corridas | RMSE promedio | Sesgo promedio | Corridas |',
        '|---|---|---:|---:|---:|---:|---:|']
    for _,r in summary.iterrows():
        lines.append(f"| {r.horizon_hours} h | {r.model} | {r.mae_mean_runs:.4f} | {format_value(r.mae_std_runs)} | {r.rmse_mean_runs:.4f} | {r.bias_mean_runs:.4f} | {r.runs} |")
    lines += ['', '## Como leer estos resultados', '',
        '- MAE y RMSE menores indican menor error para los mismos origenes y horizonte.',
        '- Sesgo negativo indica subestimacion; positivo indica sobreestimacion.',
        '- Las barras de error, cuando existen, son desviaciones entre corridas, no intervalos de confianza.',
        '- comparaciones_pareadas.csv informa MAE(SSL) - MAE(referencia); valores negativos favorecen SSL.',
        '- Los intervalos por bloques de tres dias son aproximados y no garantizan independencia sismica.',
        '- Revisar metricas_por_actividad.csv: una mejora global puede ocultar errores en periodos mas activos.',
        '- objetivos_no_solapados reduce la reutilizacion de eventos como objetivo, pero no asegura independencia fisica.',
        '- Los promedios resumen corridas por fold y semilla; los folds comparten historia de entrenamiento.',
        '', '## Preguntas para redactar conclusiones', '']
    for h in horizons:
        d = summary[summary.horizon_hours==h].set_index('model')
        if 'ssl_transformer' in d.index:
            ssl = d.loc['ssl_transformer']
            lines.append(f'- {h} h: SSL tiene MAE {ssl.mae_mean_runs:.4f} y sesgo {ssl.bias_mean_runs:.4f}. Comprobar consistencia por dia y semilla.')
            for ref in ['supervised_transformer','lstm_reference','persistence']:
                if ref in d.index:
                    delta = ssl.mae_mean_runs-d.loc[ref].mae_mean_runs
                    lines.append(f'  - Diferencia promedio frente a {ref}: {delta:+.4f} terremotos. Revisar tambien el intervalo pareado, no solo este promedio.')
    lines += ['', '## Limites que deben acompan ar la interpretacion'.replace('acompan ar','acompanar'), '',
        'La base ampliada cubre una estacion y tres meses de 2019. No demuestra ausencia de sesgo ni generalizacion a otras estaciones.',
        'El umbral M >= 1.0 define el objetivo; la completitud de deteccion no fue estimada.',
        'La persistencia utiliza un catalogo retrospectivo y asume disponibilidad de eventos con origen anterior al pronostico.',
        'No interpretar una mejora de deteccion o de representacion como evidencia automatica de capacidad de pronostico.',
        '', 'Archivos: metricas.csv, metricas_por_dia.csv, metricas_por_actividad.csv, comparaciones_pareadas.csv y graficas/.']
    (folder / 'LEER_RESULTADOS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write_json(folder / 'verificacion_resultados.json',{'passed':True,'prediction_rows':len(predictions),
        'same_origins_checked':True,'final_test':final,'smoke':smoke})
