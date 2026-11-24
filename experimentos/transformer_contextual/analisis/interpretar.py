"""Resumen de estado y notas para tesis, sin cargar ni evaluar el test."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def write(path, text):
    path.write_text(text+'\n',encoding='utf-8')

def interpret(run):
    folder = ROOT/'transformer/resultados/contextuales'/run
    if not folder.is_dir() or folder.parent != (ROOT/'transformer/resultados/contextuales').resolve():
        raise ValueError('Corrida inexistente o ruta fuera del proyecto')
    state = read(folder/'estado.json')
    cfg = read(folder/'configuracion_utilizada.json')
    completed = list((folder/'trabajos').glob('**/completado.json'))
    maximum = len(cfg['folds'])*len(cfg['seeds'])*len(cfg['models'])
    print(f'{run}: {state["status"]}; {len(completed)}/{maximum} modelos; test_evaluated={state["test_evaluated"]}')
    if state['status']!='completado':
        progress = sorted((folder/'trabajos').glob('**/progreso.json'),key=lambda p:p.stat().st_mtime)
        if progress:
            last = read(progress[-1])
            print(f'Ultimo: {progress[-1].parent.name}, epoca {last["epoch"]}, mejor {last["best_epoch"]}')
        return
    verification = read(folder/'verificacion.json')
    if not verification['passed'] or cfg['smoke'] or len(completed)!=maximum:
        raise ValueError('No es una corrida completa verificada para conclusiones')
    with (folder/'resumen_modelos.csv').open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    index = {(r['model'],int(r['horizon_hours'])):r for r in rows}
    comparisons = defaultdict(list)
    with (folder/'comparaciones_pareadas.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            comparisons[(r['candidate'],r['reference'],int(r['horizon_hours']))].append(r)
    lines = ['# Interpretacion para la tesis: estudio contextual', '',
        'Resultados de desarrollo sobre validacion ya conocida. No constituyen la evaluacion final reservada.', '',
        '## Que se cambio y por que', '',
        'El modelo anterior observaba un minuto de senal y normalizaba su amplitud por ventana. Se incorporaron ',
        '24 horas de resumenes de amplitud, cobertura explicita de huecos, representaciones SSL congeladas ',
        'del mismo fold y salidas conjuntas monotonas. Las variantes de fusion agregan ademas el catalogo pasado.',
        'El Transformer temporal usa dimension 32, dos bloques, cuatro cabezas y feedforward 64. La cabeza aprende ',
        'incrementos positivos inicializados en medias de entrenamiento. El objetivo Poisson se equilibra por horizonte.', '',
        f'Se completaron {maximum} modelos conjuntos ({maximum*3} combinaciones modelo-horizonte), con tres particiones y tres semillas. ',
        'Las referencias originales conservaron sus predicciones. La mediana constante se ajusto solo en entrenamiento.', '',
        '## Resultados: MAE por horizonte', '',
        '| Modelo | 1 h | 6 h | 24 h |', '|---|---:|---:|---:|']
    for name in ['mean','training_median','persistence','lstm_reference','lstm_matched','ssl_transformer',
                 'supervised_transformer',*cfg['models']]:
        values = [float(index[(name,h)]['mae']) for h in [1,6,24]]
        lines.append('| '+name+' | '+' | '.join(f'{v:.4f}' for v in values)+' |')
    lines += ['', 'Menor MAE significa menor error en numero de eventos, no mayor porcentaje de exactitud.', '',
        '## Que aportan el contexto y el SSL', '',
        '| Candidato | Referencia | Horizonte | MAE candidato | MAE referencia | Reduccion relativa MAE | Corridas favorables |',
        '|---|---|---:|---:|---:|---:|---:|']
    for candidate,refs in [('waveform_ssl',['ssl_transformer','lstm_matched','training_median']),
            ('fusion_ssl',['ssl_transformer','fusion_random','catalog_transformer','catalog_mlp'])]:
        for reference in refs:
            for h in [1,6,24]:
                c,b = float(index[(candidate,h)]['mae']),float(index[(reference,h)]['mae'])
                delta = (b-c)/b*100 if b else float('nan')
                parts = comparisons[(candidate,reference,h)]
                favorable = sum(float(r['delta_mae_ssl_minus_reference'])<0 for r in parts)
                lines.append(f'| {candidate} | {reference} | {h} h | {c:.4f} | {b:.4f} | {delta:+.2f}% | {favorable}/{len(parts)} |')
    lines += ['', 'La reduccion relativa es 100 x (MAE referencia - MAE candidato) / MAE referencia. ',
        'Un valor negativo indica deterioro. Las nueve corridas comparten historia y no son nueve experimentos independientes.', '',
        'La comparacion fusion_ssl/fusion_random estudia el preentrenamiento de un extractor congelado. ',
        'El control aleatorio no equivale al Transformer original entrenado de extremo a extremo sin SSL. ',
        'La comparacion con catalog_transformer y catalog_mlp impide atribuir al SSL una ganancia explicada por el catalogo.', '',
        '## Afirmaciones que respaldan los promedios', '']
    for candidate,reference in [('waveform_ssl','ssl_transformer'),('fusion_ssl','ssl_transformer'),
                               ('fusion_ssl','fusion_random'),('fusion_ssl','catalog_transformer'),
                               ('catalog_transformer','ssl_transformer')]:
        wins = [h for h in [1,6,24] if float(index[(candidate,h)]['mae'])<float(index[(reference,h)]['mae'])]
        lines.append(f'- {candidate} obtiene menor MAE promedio que {reference} en: '+(', '.join(f'{h} h' for h in wins) if wins else 'ningun horizonte')+'.')
    lines += ['', 'Esto describe estos promedios de validacion; no demuestra superioridad general ni una mejora estadisticamente confirmada.', '',
        '## Como defender el trabajo', '',
        'La contribucion defendible es construir y auditar un problema de conteos futuros con separacion temporal, ',
        'formular una adaptacion con contexto causal y medir cada fuente de informacion contra controles pertinentes. ',
        'Una mejora frente al Transformer anterior no prueba por si sola que las senales o el SSL sean responsables. ',
        'Si un control sencillo iguala o supera la fusion, ese resultado debe formar parte de las conclusiones.', '',
        'MAE, RMSE, sesgo y desviancia deben leerse conjuntamente. Menor MAE puede coexistir con mayor subestimacion. ',
        'Un sesgo global cercano a cero puede ocultar sobreestimacion en dias tranquilos y subestimacion en periodos activos. ',
        'Revisar metricas_por_actividad.csv, metricas_por_dia.csv y el subconjunto de objetivos no solapados.', '',
        '## Alcance y siguiente etapa', '',
        'El test del 16 de marzo al 1 de abril sigue sin examinar. Antes de usarlo debe congelarse la configuracion ',
        'y el conjunto de comparaciones; despues no debe modificarse el metodo en respuesta a sus resultados. ',
        'La actual validacion ya influyo en el diseno: estas cifras son desarrollo exploratorio. ',
        'Una estacion y tres meses no prueban generalizacion, completitud M>=1.0 ni disponibilidad operacional del catalogo. ',
        'Los horizontes solapados y las replicas de semilla no multiplican el numero de episodios sismicos independientes.', '',
        'Fuentes locales: configuracion_utilizada.json, procedencia.json, metricas.csv, comparaciones_pareadas.csv y verificacion.json. ',
        'No se modificaron las etiquetas ni los resultados originales para obtener mejoras.']
    write(folder/'INTERPRETACION_TESIS.md','\n'.join(lines))
    print(folder/'INTERPRETACION_TESIS.md')

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',default='contexto_v1_gpu')
    interpret(parser.parse_args().run)
