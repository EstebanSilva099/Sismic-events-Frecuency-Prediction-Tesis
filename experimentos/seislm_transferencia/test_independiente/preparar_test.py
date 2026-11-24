"""Descarga y construye el periodo ya reservado, sin entrenamiento ni metricas."""
from pathlib import Path
import sys
import json

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import entorno
from entorno import ROOT
from comun import read_json,write_json,sha256,project_path
from registrar_test import OUT,register


def main():
    register()
    cfg=read_json(HERE/'datos_test_202501.json')
    receipt=OUT/'adquisicion_completada.json'
    if receipt.exists():
        saved=read_json(receipt)
        if sha256(project_path(cfg['dataset_dir'])/'dataset.json')!=saved['dataset_sha256']:
            raise ValueError('La base de test existente cambio; no se reconstruye ni se reinicia el marcador.')
        print('La adquisicion ya esta completa e intacta; no se reconstruye el test.',flush=True)
        return
    if (project_path(cfg['dataset_dir'])/'test_utilizado.json').exists():
        raise ValueError('El test ya esta usado; no puede reconstruirse para reiniciar su estado.')
    from adquisicion import acquire
    from construccion import build_dataset
    sources=acquire(cfg)
    sources['scope']='Periodo calendario reservado enero de 2025; diciembre 31 solo historia; sin seleccion por actividad.'
    write_json(project_path(cfg['raw_dir'])/'fuentes.json',sources)
    folder=build_dataset(cfg)
    meta=read_json(folder/'dataset.json')
    meta['independent_test_period']=cfg['final_test']
    meta['limitations'][0]='Una estacion y un mes de test no garantizan ausencia de sesgo; cambio temporal respecto a 2019.'
    write_json(folder/'dataset.json',meta)
    write_json(OUT/'adquisicion_completada.json',{'dataset_dir':cfg['dataset_dir'],
        'dataset_sha256':sha256(folder/'dataset.json'),'accepted_windows':meta['accepted_windows'],
        'expected_windows':meta['expected_windows'],'coverage_fraction':meta['coverage_fraction'],
        'samples_verified':meta['samples_verified'],'labels_independently_recounted':meta['labels_independently_recounted'],
        'models_trained_on_new_data':False,'test_predictions_generated':False})
    print('Adquisicion verificada. Todavia no se generaron pronosticos de test.',flush=True)


if __name__=='__main__':main()
