"""Resultados de test con comparaciones fijadas antes de consultar sus etiquetas."""
import math
import numpy as np
import pandas as pd
from inferencia import require
from evaluacion import metric_tables


def paired_test(predictions, candidate, reference, h, config):
    a = predictions[(predictions.model == candidate) & (predictions.horizon_hours == h)]
    b = predictions[(predictions.model == reference) & (predictions.horizon_hours == h)]
    keys = ['seed', 'window_id', 'end_exclusive_utc']
    pair = a.merge(b, on=keys, suffixes=('_candidate', '_reference'), validate='one_to_one')
    require(len(pair) == len(a) == len(b), 'Origenes distintos entre comparadores')
    require(np.array_equal(pair.observed_candidate, pair.observed_reference), 'Etiquetas distintas entre comparadores')
    pair['delta'] = np.abs(pair.predicted_candidate-pair.observed_candidate)-np.abs(pair.predicted_reference-pair.observed_reference)
    # Se promedian perdidas entre semillas; no se promedian pronosticos ni se cuentan semillas como fechas nuevas.
    per_origin = pair.groupby(['window_id', 'end_exclusive_utc']).delta.mean().reset_index()
    per_origin['day'] = pd.to_datetime(per_origin.end_exclusive_utc, utc=True).dt.floor('D')
    days = per_origin.groupby('day').delta.agg(['sum', 'count'])
    days = days.reindex(pd.date_range(days.index.min(), days.index.max(), freq='D'), fill_value=0)
    block = config['block_days']
    low = high = None
    if len(days) >= max(10, 3*block):
        sums, counts = days['sum'].to_numpy(), days['count'].to_numpy()
        rng = np.random.default_rng(config['seed'])
        draws = []
        for _ in range(config['repetitions']):
            starts = rng.integers(0, len(days)-block+1, size=int(np.ceil(len(days)/block)))
            positions = np.concatenate([np.arange(s, s+block) for s in starts])[:len(days)]
            if counts[positions].sum():
                draws.append(sums[positions].sum()/counts[positions].sum())
        low, high = [float(v) for v in np.quantile(draws, [.025, .975])]
    return {'candidate': candidate, 'reference': reference, 'horizon_hours': h,
        'delta_mae': float(per_origin.delta.mean()), 'ci95_low': low, 'ci95_high': high,
        'origins': len(per_origin), 'calendar_days': len(days), 'block_days': block,
        'seed_losses_averaged_before_bootstrap': True}


def reports(output, cfg):
    predictions = pd.concat([pd.read_csv(output/'pronosticos'/f'{s}_{m}.csv')
        for s in cfg['seeds'] for m in cfg['models']], ignore_index=True)
    require(not predictions.duplicated(['seed', 'model', 'horizon_hours', 'window_id']).any(), 'Pronosticos duplicados')
    metrics, daily, activity = metric_tables(predictions)
    checked = 0
    for keys, part in predictions.groupby(['seed', 'model', 'horizon_hours']):
        error = [float(p)-float(y) for p, y in zip(part.predicted, part.observed)]
        row = metrics[(metrics.seed == keys[0]) & (metrics.model == keys[1]) &
            (metrics.horizon_hours == keys[2]) & (metrics.subset == 'todas')].iloc[0]
        independent = [math.fsum(abs(e) for e in error)/len(error),
                       math.sqrt(math.fsum(e*e for e in error)/len(error)), math.fsum(error)/len(error)]
        np.testing.assert_allclose([row.mae, row.rmse, row.bias], independent, rtol=1e-10, atol=1e-10)
        checked += 3
    metrics.to_csv(output/'metricas.csv', index=False)
    daily.to_csv(output/'metricas_por_dia.csv', index=False)
    activity.to_csv(output/'metricas_por_actividad.csv', index=False)
    summary = metrics[metrics.subset == 'todas'].groupby(['model', 'horizon_hours'], as_index=False).agg(
        mae=('mae', 'mean'), mae_sd=('mae', 'std'), rmse=('rmse', 'mean'), bias=('bias', 'mean'),
        poisson_deviance=('poisson_deviance', 'mean'), runs=('seed', 'nunique'), origins_per_seed=('n', 'first'))
    require(summary.runs.eq(len(cfg['seeds'])).all(), 'Faltan semillas en el resumen')
    summary.to_csv(output/'resumen_modelos.csv', index=False)
    pairs = pd.DataFrame([paired_test(predictions, cfg['primary_model'], ref, h, cfg['bootstrap'])
        for ref in cfg['models'] if ref != cfg['primary_model'] for h in cfg['horizons_hours']])
    pairs.to_csv(output/'comparaciones_pareadas.csv', index=False)
    summary_no_overlap = metrics[metrics.subset == 'objetivos_no_solapados'].groupby(['model', 'horizon_hours'], as_index=False).agg(
        mae=('mae', 'mean'), rmse=('rmse', 'mean'), bias=('bias', 'mean'), origins_per_seed=('n', 'first'))
    summary_no_overlap.to_csv(output/'resumen_objetivos_no_solapados.csv', index=False)
    activity_rows = []
    for (model, horizon, level), part in activity.groupby(['model', 'horizon_hours', 'activity']):
        n = int(part.n.sum())
        activity_rows.append({'model': model, 'horizon_hours': int(horizon), 'activity': level,
            'origins_per_seed': n//len(cfg['seeds']), 'mae': float((part.n*part.mae).sum()/n),
            'rmse': float(np.sqrt((part.n*part.rmse**2).sum()/n)), 'bias': float((part.n*part.bias).sum()/n)})
    activity_summary = pd.DataFrame(activity_rows)
    activity_summary.to_csv(output/'resumen_actividad.csv', index=False)
    index = summary.set_index(['model', 'horizon_hours'])
    candidate = cfg['primary_model']
    lines = ['# Evaluacion final de la fusion residual', '',
        '**Periodo reservado evaluado una sola vez, con modelos y comparaciones congelados.**', '',
        'Test nominal: 16 de marzo a 1 de abril de 2019 UTC, extremo final excluido. '
        'Se aplica una purga comun de 24 h y cadencia de diez minutos. '
        'Las etiquetas se recontearon directamente del catalogo antes de calcular metricas. '
        'Se usan los modelos de marzo_inicial y las tres semillas fijadas, sin reentrenamiento ni seleccion por test.', '',
        f'Candidato principal fijado antes de test: {candidate}. '
        'Usa historia de catalogo y senales. Las referencias solo de senales reciben menos informacion; '
        'la diferencia frente a ellas no aisla el aporte del SSL. No se evalua SeisLM oficial.', '',
        '| Modelo | MAE 1 h | MAE 6 h | MAE 24 h |', '|---|---:|---:|---:|']
    for model in cfg['models']:
        values = [float(index.loc[(model, h), 'mae']) for h in cfg['horizons_hours']]
        lines.append(f'| {model} | {values[0]:.4f} | {values[1]:.4f} | {values[2]:.4f} |')
    lines += ['', 'MAE expresado en numero de eventos; se promedian metricas de tres semillas, '
        'sin ensamblar pronosticos. Las semillas comparten los mismos eventos. '
        'Las referencias y controles completos se conservan incluso si superan al candidato principal.', '',
        '## Diferencias frente a las referencias', '',
        '| Referencia | Horizonte | Reduccion relativa de MAE | Diferencia de MAE | Intervalo descriptivo por bloques |',
        '|---|---:|---:|---:|---|']
    for ref in ['ssl_transformer', 'lstm_reference', 'lstm_matched', 'persistence', 'catalog_transformer',
                'residual_catalog', 'residual_amplitude', 'residual_random']:
        for h in cfg['horizons_hours']:
            a, b = float(index.loc[(candidate, h), 'mae']), float(index.loc[(ref, h), 'mae'])
            pair = pairs[(pairs.reference == ref) & (pairs.horizon_hours == h)].iloc[0]
            ci = 'No estimado' if pd.isna(pair.ci95_low) else f'[{pair.ci95_low:+.4f}, {pair.ci95_high:+.4f}]'
            lines.append(f'| {ref} | {h} h | {100*(b-a)/b:+.2f}% | {a-b:+.4f} | {ci} |')
    lines += ['', 'Una reduccion positiva y una diferencia negativa favorecen al candidato. '
        'Los intervalos promedian primero las perdidas de las semillas por origen y remuestrean bloques temporales de tres dias. '
        'Son descriptivos por la corta duracion y dependencia sismica; no demuestran superioridad universal.', '',
        '## Lectura del resultado', '']
    for ref in ['ssl_transformer', 'lstm_matched', 'catalog_transformer', 'residual_random']:
        wins = [str(h)+' h' for h in cfg['horizons_hours'] if index.loc[(candidate, h), 'mae'] < index.loc[(ref, h), 'mae']]
        lines.append(f'- {candidate} obtiene menor MAE promedio que {ref} en: '+(', '.join(wins) if wins else 'ningun horizonte')+'.')
    lines += ['', 'La comparacion con residual_random controla el preentrenamiento; '
        'residual_amplitude controla el embedding y residual_catalog controla la recalibracion. '
        'Conservar sus diferencias y la incertidumbre incluso si el sistema completo mejora frente a referencias originales.', '',
        '## Error, sesgo y actividad', '',
        '| Modelo | RMSE 24 h | Sesgo 24 h | MAE con mas de 20 eventos/24 h |',
        '|---|---:|---:|---:|']
    for model in [candidate, 'residual_random', 'catalog_transformer', 'ssl_transformer', 'lstm_matched']:
        r = index.loc[(model, 24)]
        high = activity_summary[(activity_summary.model == model) & (activity_summary.horizon_hours == 24) & (activity_summary.activity == '>20')]
        value = 'Sin ejemplos' if high.empty else f'{high.iloc[0].mae:.4f}'
        lines.append(f'| {model} | {r.rmse:.4f} | {r.bias:+.4f} | {value} |')
    lines += ['', 'Un sesgo global cercano a cero puede ocultar errores opuestos entre periodos tranquilos y activos. '
        'Ver metricas_por_dia.csv, resumen_actividad.csv y resumen_objetivos_no_solapados.csv. '
        'Los objetivos no solapados tampoco garantizan independencia fisica.', '',
        '## Alcance y reglas despues de esta evaluacion', '',
        'Este periodo deja de ser un test reservado para cualquier ajuste posterior. '
        'Si se cambia la arquitectura, los parametros o la seleccion despues de observarlo, hacen falta nuevas fechas sin examinar '
        'para una nueva evaluacion final. No se vuelve a buscar una configuracion ganadora en este test.', '',
        'El resultado se limita a una estacion, una region, tres meses de datos y un catalogo retrospectivo con umbral M>=1.0. '
        'No establece completitud, disponibilidad inmediata de eventos, generalizacion a otras regiones ni utilidad operacional. '
        'La validacion anterior se reutilizo para desarrollar el metodo; este test aporta evidencia temporal nueva dentro del mismo registro.', '',
        'Fuentes: congelado.json, preflight.json, PROTOCOLO_FINAL.md del codigo, trabajos.json, pronosticos/*.csv, '
        'metricas.csv, comparaciones_pareadas.csv y verificacion.json.']
    (output/'RESULTADOS_FINALES.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    tex = ['% Resultados del test congelado; no son SeisLM oficial.', '\\begin{table}[!ht]',
        '\\caption{Final-test MAE for the frozen models.}', '\\label{tab:final_count_mae}', '\\centering\\small',
        '\\begin{tabular}{lrrr}', '\\hline', 'Model & 1 h & 6 h & 24 h \\\\', '\\hline']
    for model in ['persistence', 'lstm_reference', 'lstm_matched', 'ssl_transformer', 'catalog_transformer', 'residual_random', candidate]:
        values = [float(index.loc[(model, h), 'mae']) for h in cfg['horizons_hours']]
        tex.append(model.replace('_', '\\_')+' & '+' & '.join(f'{v:.4f}' for v in values)+' \\\\')
    tex += ['\\hline', '\\end{tabular}', '\\end{table}', '',
        '% Catalog-based and hybrid models have additional historical catalog inputs.',
        '% Report controls and temporal uncertainty; do not attribute all improvement to SSL.']
    (output/'tabla_resultados_finales.tex').write_text('\n'.join(tex)+'\n', encoding='utf-8')
    draw(summary, output)
    return {'prediction_rows': len(predictions), 'metrics_independently_recomputed': checked,
            'paired_comparisons': len(pairs), 'seeds_treated_as_independent_dates': False}


def draw(summary, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    models = ['lstm_matched', 'ssl_transformer', 'catalog_transformer', 'residual_random', 'residual_ssl']
    labels = ['LSTM comparable', 'SSL compacto anterior', 'Transformer catalogo', 'Residual sin SSL', 'Residual SSL']
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), constrained_layout=True)
    for ax, h in zip(axes, [1, 6, 24]):
        values = summary[summary.horizon_hours == h].set_index('model').loc[models]
        ax.bar(np.arange(len(models)), values.mae, color=['#9babb7']*3+['#deaa57', '#267f89'])
        ax.set_xticks(np.arange(len(models)), labels, rotation=35, ha='right', fontsize=8)
        ax.set_title(f'Horizonte {h} h')
        ax.set_ylabel('MAE (eventos)')
        ax.set_ylim(bottom=0)
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle('Evaluacion final congelada: promedio de tres semillas\nUna estacion; modelos hibridos incluyen historia del catalogo')
    (output/'graficas').mkdir(exist_ok=True)
    fig.savefig(output/'graficas/comparacion_test.png', dpi=180)
    fig.savefig(output/'graficas/comparacion_test.pdf')
    plt.close(fig)
