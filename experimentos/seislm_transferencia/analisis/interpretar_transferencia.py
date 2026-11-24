"""Lectura de la ronda completa, diferenciando mejora numerica y confirmacion temporal."""
import argparse,csv,json,math
from pathlib import Path
from collections import defaultdict

ROOT=Path(__file__).resolve().parents[3]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def interpret(name):
    folder=(ROOT/'transformer/resultados/transferencia_seislm'/name).resolve()
    assert folder.is_relative_to(ROOT)
    state=read(folder/'estado.json');assert state['status']=='completado' and not state['integration']
    cfg=read(folder/'configuracion_utilizada.json');selection=read(folder/'seleccion.json');jobs=read(folder/'trabajos.json')
    primary=selection['primary_model'];matched=selection['winners_by_arm']['pretrained']+'__random'
    tuned=selection['winners_by_arm']['random']+'__random'
    summary=rows(folder/'resumen_modelos.csv')
    idx={(r['model'],int(r['horizon_hours'])):r for r in summary}
    def metric(model,h,key='mae'):return float(idx[(model,h)][key])
    baselines=['same_train_mean','same_train_median','mean','persistence','lstm_reference','lstm_matched']
    order=baselines+['ssl_transformer','supervised_transformer']+list(dict.fromkeys([matched,tuned,primary]))
    lines=['# Lo que aporta esta ronda a la tesis','',
        '**Desarrollo sobre las fechas conocidas de febrero y primera mitad de marzo de 2019. No es un nuevo test.**','',
        'No comparar directamente estas cifras con las del test anterior: corresponden a fechas distintas. '
        'Las referencias que aparecen aqui fueron medidas en los mismos origenes de validacion que los candidatos nuevos.','',
        '## Cambios evaluados','',
        'Se usaron pesos oficiales de SeisLM Base, congelados, frente a una arquitectura identica aleatoria. '
        'Se probo el minuto actual y secuencias de la ultima hora o seis horas. '
        'Cada minuto conserva dos mitades ordenadas de 30 s. Se corrigio el orden ENZ->ZNE y se retiro el offset DC antes del remuestreo. '
        'Los adaptadores solo reciben senales; no hay conteos historicos del catalogo como entradas.','',
        f'Se completaron {len(jobs)} ajustes. Seleccion del brazo preentrenado: {primary}; control coincidente: {matched}; '
        f'control aleatorio ajustado por el mismo procedimiento: {tuned}.','',
        '| Modelo | MAE 1 h | MAE 6 h | MAE 24 h |','|---|---:|---:|---:|']
    for model in order:
        assert all(int(idx[(model,h)]['runs'])==len(cfg['folds'])*len(cfg['seeds']) for h in [1,6,24])
        lines.append(f'| {model} | {metric(model,1):.4f} | {metric(model,6):.4f} | {metric(model,24):.4f} |')
    lines+=['','## Comparacion con la mejor referencia predefinida por horizonte','',
        '| Horizonte | Candidato SSL | Mejor baseline observado | MAE baseline | Reduccion relativa |',
        '|---|---:|---|---:|---:|']
    wins=[]
    for h in [1,6,24]:
        best=min(baselines,key=lambda m:metric(m,h));a,b=metric(primary,h),metric(best,h)
        if a<b:wins.append(h)
        lines.append(f'| {h} h | {a:.4f} | {best} | {b:.4f} | {100*(b-a)/b:+.2f}% |')
    lines+=['','El candidato mejora numericamente frente a todas esas referencias en: '
        +(', '.join(str(h)+' h' for h in wins) if wins else 'ningun horizonte')+'. '
        'Esto describe promedios de desarrollo y no establece superioridad confirmada.','',
        '## Contribucion del preentrenamiento','',
        '| Horizonte | MAE SSL | MAE control coincidente sin SSL | Reduccion relativa |',
        '|---|---:|---:|---:|']
    for h in [1,6,24]:
        a,b=metric(primary,h),metric(matched,h)
        lines.append(f'| {h} h | {a:.4f} | {b:.4f} | {100*(b-a)/b:+.2f}% |')
    selected=[j for j in jobs if j['model']==primary]
    zero=sum(j['best_epoch']==0 for j in selected)
    lines+=['',f'Se retuvo la epoca cero en {zero}/{len(selected)} corridas del candidato principal. '
        'En esos casos no se selecciono una mejora aprendida sobre las medias iniciales de entrenamiento.','',
        'Una ganancia frente al Transformer compacto anterior combina cambios de pesos, arquitectura, capacidad y preprocesamiento. '
        'El control aleatorio coincidente es la comparacion que estudia el preentrenamiento en este adaptador congelado. '
        'No equivale a entrenar todo SeisLM desde cero con conteos, ni a un ajuste fino de sus bloques oficiales.','',
        '## Estabilidad sobre las otras semillas','',
        'Las configuraciones se eligieron con la primera semilla; las otras dos cambian la inicializacion del adaptador '
        'y del control aleatorio, conservando las fechas. El encoder oficial y sus pesos son los mismos.','',
        '| Modelo completo | Criterio en todas las semillas | Criterio en las otras dos | Epocas cero |',
        '|---|---:|---:|---:|']
    bymodel=defaultdict(list)
    for j in jobs:bymodel[j['model']].append(j)
    for model,items in sorted(bymodel.items()):
        if len(items)!=len(cfg['folds'])*len(cfg['seeds']):continue
        extra=[j['selected_score'] for j in items if j['seed']!=cfg['seeds'][0]]
        lines.append(f'| {model} | {math.fsum(j["selected_score"] for j in items)/len(items):.6f} | '
                     f'{math.fsum(extra)/len(extra):.6f} | {sum(j["best_epoch"]==0 for j in items)}/{len(items)} |')
    lines+=['','El criterio es MAE dividido por la media de entrenamiento por horizonte, promediado sobre los tres horizontes. '
        'No se eligio la mejor semilla y no se ocultan candidatos desfavorables. Las otras semillas no constituyen una confirmacion temporal nueva.','',
        '## Que se puede afirmar y que queda pendiente','',
        'Las cifras permiten valorar la transferencia de un encoder oficial y el contexto ordenado de senales frente a controles. '
        'No se puede afirmar una mejora final independiente ni que la tesis asegure un resultado positivo por aniadir capacidad. '
        'Deben conservarse los errores por dia y actividad, las referencias constantes y las corridas que retienen la media.',
        'El preentrenamiento oficial usa colecciones que pueden solaparse con nuestro desarrollo de 2019; no se ha descartado ese solapamiento. '
        'Cualquier afirmacion de generalizacion requiere una nueva evaluacion con procedencia adecuada.',
        'Se consultaron exclusivamente metadatos de CI.GSC para enero de 2025: los tres canales BH figuran a 40 Hz y orientaciones compatibles. '
        'No se descargaron ni examinaron ondas o conteos de ese periodo. La continuidad de senales, latencia y completitud del catalogo siguen pendientes.',
        'El test anterior permanece con su marcador original. No fue reabierto para seleccionar estos candidatos. '
        'No se modificaron los resultados anteriores ni main.tex para declarar una mejora todavia no confirmada.','',
        'Fuentes: LEER_RESULTADOS.md, resumen_modelos.csv, seleccion.json, trabajos.json, procedencia.json, '
        'preregistro.json, PROTOCOLO_REGISTRADO.md, auditoria_entrega.json y artefactos/reserva_202501.json del experimento.']
    (folder/'INTERPRETACION_TESIS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Interpretacion completa escrita sin seleccionar modelos con un nuevo test.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',default='transferencia_v1');interpret(p.parse_args().run)
