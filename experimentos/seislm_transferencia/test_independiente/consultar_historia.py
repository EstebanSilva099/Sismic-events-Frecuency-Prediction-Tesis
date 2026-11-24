"""Consulta evidencia historica publica; no carga serializacion de checkpoints."""
import json
from consultar_fuentes import DEST,fetch

if __name__=='__main__':
    commit=json.loads((DEST/'commit_pre2025.json').read_text(encoding='utf-8'))[0]['sha']
    paths={
        'pretrained_models_pre2025.py':'seisLM/model/foundation/pretrained_models.py',
        'pretrain_config_pre2025.json':'seisLM/configs/pretrain/pretrain_config_std_norm_single_ax_8_datasets_sample_pick_false.json',
        'pretrain_loader_pre2025.py':'seisLM/data_pipeline/pretrain_dataloaders.py',
        'features_notebook_pre2025.ipynb':'examples/demo_seislm_visualized_pretrained_features.ipynb',
    }
    records=[fetch(f'https://raw.githubusercontent.com/liutianlin0121/seisLM/{commit}/{path}',name) for name,path in paths.items()]
    extra={
        'base_drive_view.html':'https://drive.google.com/file/d/12L2Js1DIXCIxacQJ4K0hRKJ6qHFrQ7K-/view',
        'folder_drive_view.html':'https://drive.google.com/drive/folders/194vColWfn0utQbHP04PAt2efKO40Z3Os',
        'validation.md':'https://raw.githubusercontent.com/liutianlin0121/seisLM/main/docs/validation.md',
    }
    records += [fetch(url,name) for name,url in extra.items()]
    (DEST/'fuentes_temporales.json').write_text(json.dumps(records,indent=2)+'\n',encoding='utf-8')
    print(json.dumps([{'file':r['file'],'success':r['success'],'bytes':r.get('bytes')} for r in records],indent=2))
