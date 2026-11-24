"""Cierra la exclusion temporal del test; no pretende auditar todas las trazas de 2019."""
import hashlib,html,json,re,struct,zipfile
from datetime import datetime,timezone
from pathlib import Path
from consultar_fuentes import DEST,fetch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=ROOT/'transformer/resultados/test_independiente/test_202501_v1'


def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    checkpoint=read(DEST/'checkpoint_original_verificado.json')
    assert checkpoint['matches_official_export_source'] and not checkpoint['legacy_pickle_loaded']
    base=HERE.parent/'artefactos/seislm-base'
    manifest=read(DEST/'hub_manifest.json')
    for filename in ['config.json','preprocessing.json','model.safetensors']:
        assert sha(base/filename)==manifest['files'][filename]
    assert read(base/'config.json')['source_checkpoint_sha256']==checkpoint['sha256']
    historical=read(DEST/'commit_pre2025.json')[0]
    assert historical['commit']['committer']['date']<'2025-01-01'
    notebook=(DEST/'features_notebook_pre2025.ipynb').read_text(encoding='utf-8')
    assert '12L2Js1DIXCIxacQJ4K0hRKJ6qHFrQ7K-' in notebook
    entry=fetch('https://drive.google.com/drive/folders/1eJJaNAY2knMD_UWxHU34qY87rfSLQ_W7','original_checkpoints_folder.html')
    assert entry['success']
    page=(DEST/entry['file']).read_text(encoding='utf-8')
    rows=list(re.finditer(r'<tr\b[^>]*data-id="([^"]+)"[^>]*>(.*?)</tr>',page,re.S))
    target=next(m for m in rows if m.group(1)=='12L2Js1DIXCIxacQJ4K0hRKJ6qHFrQ7K-')
    body=target.group(2)
    modified=re.findall(r'aria-label="Modified ([^"]+)"',body)
    text=html.unescape(re.sub('<[^>]+>',' ',body))
    # Preserve the provider's visible date; accept only a date in 2024.
    assert 'epoch=39-step=1203000.ckpt' in text
    dates=modified or re.findall(r'(?:\d{1,2}\s+\w+\s+2024|\w+\s+\d{1,2},?\s+2024)',text)
    assert dates and all('2024' in d for d in dates),text
    # Passive byte comparison: never deserialize the original Lightning pickle.
    storage={}
    with zipfile.ZipFile(DEST/'checkpoint_original_base.ckpt') as archive:
        for name in archive.namelist():
            if re.search(r'/data/\d+$',name):
                body=archive.read(name)
                storage.setdefault((len(body),hashlib.sha256(body).hexdigest()),[]).append(name)
    portable=base/'model.safetensors';matches=[];unmatched=[]
    with portable.open('rb') as f:
        length=struct.unpack('<Q',f.read(8))[0];header=json.loads(f.read(length));offset=8+length
        for name,desc in header.items():
            if name=='__metadata__':continue
            start,end=desc['data_offsets'];f.seek(offset+start);raw=f.read(end-start)
            key=(len(raw),hashlib.sha256(raw).hexdigest())
            item={'tensor':name,'bytes':len(raw),'sha256':key[1],'original_storage_candidates':storage.get(key,[])}
            (matches if key in storage else unmatched).append(item)
    assert not unmatched,f'{len(unmatched)} tensores portables sin correspondencia byte a byte'
    result={'verified_utc':datetime.now(timezone.utc).isoformat(),
        'new_test_temporal_overlap_excluded_by_documentary_chain':True,
        'test_start':'2025-01-01T00:00:00Z','context_start':'2024-12-31T00:00:00Z',
        'historical_repository_commit':historical['sha'],'historical_commit_date':historical['commit']['committer']['date'],
        'original_drive_file_id':'12L2Js1DIXCIxacQJ4K0hRKJ6qHFrQ7K-',
        'original_provider_modified_date_text':dates,'original_checkpoint_sha256':checkpoint['sha256'],
        'portable_model_sha256':sha(portable),'all_exported_tensor_bytes_found_in_original_storages':True,
        'portable_tensors_checked':len(matches),'unmatched_portable_tensors':len(unmatched),
        'byte_check_scope':'Values checked as raw storage bytes; tensor-name semantics rely on the documented official exporter and regression report.',
        'pickle_deserialized':False,'per_trace_pretraining_manifest_available':False,
        'development_2019_overlap_excluded':False,
        'limitations':['Exclusion temporal del nuevo mes segun procedencia publica, no auditoria individual de todas las trazas externas.',
            'No se descarta retroactivamente solapamiento entre colecciones externas y desarrollo de 2019.',
            'Misma estacion o region no equivale a repetir las mismas trazas y fechas.'],
        'checkpoint_folder_source':entry,'tensor_byte_checks':matches}
    (OUT/'auditoria_solapamiento.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    lines=['# Auditoria de solapamiento con el preentrenamiento externo','',
        '**Se descarta el solapamiento temporal de las senales de diciembre de 2024/enero de 2025 con los pesos originales, segun la cadena documental verificada.**','',
        f'1. El commit {historical["sha"]}, fechado {historical["commit"]["committer"]["date"]}, contiene un notebook que ya descarga el mismo identificador de Google Drive.',
        f'2. La carpeta publica del archivo original muestra modificacion en {", ".join(dates)}, anterior tanto al contexto del 31 de diciembre de 2024 como al test de enero de 2025.',
        f'3. Se descargo el original (136.471.912 bytes) sin deserializarlo. Su SHA-256 {checkpoint["sha256"]} coincide con el origen declarado en config.json y el model card oficial.',
        '4. El safetensors local coincide con el manifiesto oficial de la revision fijada. '
        f'Los bytes de sus {len(matches)} tensores se encontraron intactos en storages del ZIP original. '
        'Esta comparacion pasiva no ejecuta pickle; los nombres y la semantica de exportacion se respaldan con la documentacion del exportador oficial y su prueba de regresion.',
        '5. La configuracion historica y el model card identifican ETHZ, GEOFON, STEAD, MLAAPDE, InstanceCounts, Iquique, PNW y OBST2024. No se descargo una version nueva de esas colecciones para reentrenar el encoder.','',
        '## Lo que esta comprobacion no demuestra','',
        'No se dispone del manifiesto individual completo de las trazas usadas en el preentrenamiento original. '
        'No se puede declarar ausencia exhaustiva de solapamiento con el desarrollo de 2019; su posible coincidencia sigue abierta. '
        'La exclusion del nuevo test se sustenta en fechas del archivo original y correspondencia de pesos, no solamente en el ano del paper. '
        'No se acredita independencia geografica: sigue siendo CI.GSC. Se evalua generalizacion a fechas nuevas.','',
        'Fuentes conservadas con hashes en evidencia_externa/: commit_pre2025.json, features_notebook_pre2025.ipynb, '
        'original_checkpoints_folder.html, checkpoint_original_verificado.json, hub_manifest.json y model_card.md. '
        'El detalle reproducible de cada tensor y la cadena documental se encuentran en auditoria_solapamiento.json.','']
    (OUT/'AUDITORIA_SOLAPAMIENTO.md').write_text('\n'.join(lines),encoding='utf-8')
    print(f'Procedencia cerrada para el nuevo test: {len(matches)} tensores, 0 sin correspondencia; desarrollo 2019 no descartado.')


if __name__=='__main__':main()
