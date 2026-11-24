"""Interpretacion posterior al test; no cambia modelos, congelacion ni metricas."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def conclusions(name):
    folder = (ROOT/'transformer/resultados/finales'/name).resolve()
    if not folder.is_relative_to(ROOT):
        raise ValueError('Ruta fuera del proyecto')
    state = json.loads((folder/'estado.json').read_text(encoding='utf-8-sig'))
    assert state['status'] == 'completado'
    with (folder/'resumen_modelos.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    idx = {(r['model'], int(r['horizon_hours'])): r for r in rows}
    def mae(model, h): return float(idx[(model, h)]['mae'])
    primary = 'residual_ssl'
    refs = ['mean', 'training_median', 'persistence', 'lstm_reference', 'lstm_matched',
            'ssl_transformer', 'supervised_transformer', 'catalog_mlp', 'catalog_transformer',
            'residual_catalog', 'residual_amplitude', 'residual_random', primary]
    lines = ['# Conclusiones del test para la tesis', '',
        '**El test no confirma superioridad general de la fusion residual ni una mejora atribuible al SSL.**', '',
        'La evaluacion final se completo despues de congelar configuracion, comparadores, codigo y pesos. '
        'Se verificaron 117 comparaciones de recarga en validacion antes de abrir test. '
        'El test contiene 2.158 origenes por modelo/semilla, tres semillas y 13 modelos. '
        'Se conservaron 252.486 predicciones y se recontearon 6.474 etiquetas futuras. '
        'Las semillas no representan nuevos episodios independientes.', '',
        '| Modelo | MAE 1 h | MAE 6 h | MAE 24 h |', '|---|---:|---:|---:|']
    for model in refs:
        lines.append(f'| {model} | {mae(model,1):.4f} | {mae(model,6):.4f} | {mae(model,24):.4f} |')
    lines += ['', '## Que mejora y que no', '']
    for ref in ['ssl_transformer', 'lstm_matched', 'mean', 'residual_random', 'catalog_transformer']:
        reductions = [100*(mae(ref,h)-mae(primary,h))/mae(ref,h) for h in [1,6,24]]
        lines.append(f'- Frente a {ref}, reduccion relativa del MAE a 1/6/24 h: '
                     +'; '.join(f'{v:+.2f}%' for v in reductions)+'. Un valor negativo indica deterioro.')
    lines += ['',
        'La mejora de 24 h frente al Transformer compacto anterior y al LSTM comparable es descriptiva: '
        'sus intervalos por bloques para la diferencia de MAE incluyen cero. '
        'A 1 y 6 h, residual_ssl obtiene mayor MAE que ambas referencias. '
        'No se eligen despues de test solamente el horizonte o la metrica favorables.', '',
        'El control de media de entrenamiento alcanza el menor MAE a 24 h entre los 13 modelos; '
        'la mediana de entrenamiento alcanza el menor MAE a 1 y 6 h. '
        'Por tanto, el sistema propuesto no supera las referencias constantes en este periodo. '
        'MAE favorece una mediana condicional mientras el ajuste Poisson estima una media: '
        'esta diferencia debe discutirse, sin cambiar la metrica principal despues de observar test.', '',
        'El Transformer solo de catalogo mejora sobre la fusion residual en los tres horizontes. '
        'La correccion aprendida en desarrollo no generalizo como mejora de ese control. '
        'A 24 h, residual_ssl obtiene mayor MAE que residual_random; no hay evidencia de un beneficio '
        'general del preentrenamiento SSL en este sistema. '
        'El SeisLM oficial no fue evaluado: todos los encoders de waveform pertenecen al prototipo compacto del proyecto.', '',
        '## Como presentar un resultado defendible', '',
        'La contribucion comprobada consiste en construir y verificar la asociacion entre observaciones y conteos futuros, '
        'formular la adaptacion con contexto causal, separar el aporte de cada entrada mediante controles y '
        'evaluar fuera del periodo usado para desarrollar el metodo. '
        'La hipotesis de superioridad general no quedo respaldada por este test. '
        'Esto debe aparecer expresamente en resultados, discusion y conclusiones; no se debe prometer una mejora garantizada.', '',
        'Los resultados muestran que las mejoras de desarrollo no se trasladaron de manera uniforme al periodo final. '
        'Una sola estacion, aproximadamente quince dias de origenes efectivos, objetivos solapados y catalogo retrospectivo '
        'limitan el alcance. No se puede identificar una causa unica del deterioro a partir de esta comparacion.', '',
        '## Continuacion autorizada y limites', '',
        'Ya puede redactarse la seccion de resultados y discusion a partir de esta evaluacion, '
        'distinguiendo desarrollo y test. El fragmento resultados_para_manuscrito.tex y la tabla completa son borradores '
        'para incorporar de forma coherente con la descripcion del metodo hibrido y la base ampliada. '
        'No se ha reemplazado automaticamente el manuscrito antiguo, que describe el piloto y otro flujo.', '',
        'El test del 16 de marzo al 1 de abril de 2019 ya fue utilizado. '
        'Cualquier nuevo ajuste posterior requiere nuevas fechas sin examinar para otra evaluacion final. '
        'Los modelos, errores y resultados desfavorables se conservan.', '',
        'Fuentes: RESULTADOS_FINALES.md, resumen_modelos.csv, comparaciones_pareadas.csv, '
        'congelado.json, preflight.json, verificacion.json y auditoria_entrega.json.']
    (folder/'CONCLUSIONES_TESIS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    tex = ['% Test final congelado. Revisar junto con la descripcion del metodo hibrido.',
        '\\subsection{Final chronological evaluation of the residual fusion}',
        'The final evaluation used the reserved March 16--April 1, 2019 interval, with the final endpoint excluded. '
        'A common 24-h target-boundary purge and a fixed 10-min sampling cadence yielded 2,158 forecast origins per model and seed. '
        'The models from the last development fold were frozen before the test was accessed, and no parameters were subsequently adjusted. '
        'The reported errors average the three predefined seeds; the seeds share the same forecast origins and do not constitute independent seismic realizations.', '',
        '\\input{tabla_completa_test.tex}', '',
        f'The residual SSL model obtained MAE values of {mae(primary,1):.4f}, {mae(primary,6):.4f}, and {mae(primary,24):.4f} events at 1, 6, and 24 h, respectively. '
        'At 24 h, its MAE was 2.94\\% below the previous compact SSL Transformer and 9.29\\% below the LSTM with comparable preprocessing. '
        'The descriptive temporal-block intervals for these differences included zero. '
        'At 1 and 6 h, the residual model had higher MAE than both references. '
        'Thus, the improvements observed during development did not establish general superiority on the reserved period.', '',
        f'The training-mean reference achieved a 24-h MAE of {mae("mean",24):.4f}, below all learned models, '
        f'while the training-median reference achieved the lowest 1- and 6-h MAE values of {mae("training_median",1):.4f} and {mae("training_median",6):.4f}. '
        'The catalog-only Transformer also had lower MAE than the residual SSL model at all three horizons. '
        f'At 24 h, replacing the pretrained waveform encoder with a frozen random encoder yielded MAE {mae("residual_random",24):.4f}, '
        'which was slightly lower than the SSL counterpart. '
        'These controls do not support a consistent incremental benefit from SSL. '
        'Comparisons with waveform-only references also involve additional historical catalog inputs, and the official pretrained SeisLM model was not evaluated.', '',
        'The findings support a controlled assessment of the proposed adaptation rather than a claim of universal predictive improvement. '
        'Their scope is limited by one station, the short evaluation period, overlapping targets, and retrospective catalog availability. '
        'This test period has now been examined; further model selection would require another previously unexamined evaluation period.']
    (folder/'resultados_para_manuscrito.tex').write_text('\n'.join(tex)+'\n', encoding='utf-8')
    table = ['\\begin{table}[!ht]', '\\caption{Mean MAE over the three predefined seeds on the reserved final period.}',
        '\\label{tab:complete_final_mae}', '\\centering\\scriptsize', '\\begin{tabular}{lrrr}', '\\hline',
        'Model & 1 h & 6 h & 24 h \\\\', '\\hline']
    for model in refs:
        table.append(model.replace('_', '\\_')+' & '+' & '.join(f'{mae(model,h):.4f}' for h in [1,6,24])+' \\\\')
    table += ['\\hline', '\\end{tabular}', '\\end{table}']
    (folder/'tabla_completa_test.tex').write_text('\n'.join(table)+'\n', encoding='utf-8')
    draw_complete(idx, folder)
    print('Conclusiones, fragmento LaTeX y figura con referencias constantes guardados.')


def draw_complete(index, folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    models = ['mean', 'training_median', 'persistence', 'lstm_matched', 'ssl_transformer',
              'catalog_transformer', 'residual_random', 'residual_ssl']
    labels = ['Media train', 'Mediana train', 'Persistencia', 'LSTM comparable', 'SSL compacto anterior',
              'Transformer catalogo', 'Residual sin SSL', 'Residual SSL']
    fig, axes = plt.subplots(1, 3, figsize=(17, 6), constrained_layout=True)
    for ax, h in zip(axes, [1,6,24]):
        values = [float(index[(m,h)]['mae']) for m in models]
        bars = ax.bar(range(len(models)), values, color=['#bdc9d3']*6+['#d7a34e', '#267d87'])
        ax.set_xticks(range(len(models)), labels, rotation=55, ha='right', fontsize=8)
        ax.set_title(f'Horizonte {h} h')
        ax.set_ylabel('MAE (eventos)')
        ax.set_ylim(0, max(values)*1.16)
        ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
        for bar,v in zip(bars,values):
            ax.text(bar.get_x()+bar.get_width()/2, v+max(values)*.015, f'{v:.3f}', ha='center', fontsize=7)
    fig.suptitle('Test final: incluir los controles constantes cambia la conclusion\nPromedio de tres semillas sobre los mismos 2.158 origenes; menor MAE es mejor')
    fig.savefig(folder/'graficas/comparacion_test_completa.png', dpi=180)
    fig.savefig(folder/'graficas/comparacion_test_completa.pdf')
    plt.close(fig)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='fusion_residual_v1')
    conclusions(parser.parse_args().run)
