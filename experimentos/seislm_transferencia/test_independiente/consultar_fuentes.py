"""Guarda fuentes publicas primarias acotadas para la auditoria temporal."""
import json
import urllib.request
import hashlib
from datetime import datetime,timezone
from pathlib import Path

HERE=Path(__file__).resolve().parent
DEST=HERE/'evidencia_externa'
DEST.mkdir(exist_ok=True)
SOURCES={
    'docs_huggingface.md':'https://raw.githubusercontent.com/liutianlin0121/seisLM/main/docs/huggingface.md',
    'docs_installation.md':'https://raw.githubusercontent.com/liutianlin0121/seisLM/main/docs/installation.md',
    'docs_regression.md':'https://raw.githubusercontent.com/liutianlin0121/seisLM/main/docs/regression-validation.md',
    'model_card.md':'https://huggingface.co/ltlltl2006/seislm-base/resolve/a9e9f79af940a3ea28a49ef9fa495ae89b48d576/README.md',
    'hub_manifest.json':'https://huggingface.co/ltlltl2006/seislm-base/resolve/a9e9f79af940a3ea28a49ef9fa495ae89b48d576/manifest.json',
    'commit_pre2025.json':'https://api.github.com/repos/liutianlin0121/seisLM/commits?until=2024-12-31T23:59:59Z&per_page=1',
}


def fetch(url,name):
    request=urllib.request.Request(url,headers={'User-Agent':'USFQ-thesis-provenance-audit/1.0'})
    try:
        with urllib.request.urlopen(request,timeout=45) as r:
            body=r.read(4_000_001)
        assert len(body)<=4_000_000
        (DEST/name).write_bytes(body)
        return {'url':url,'file':name,'sha256':hashlib.sha256(body).hexdigest(),'bytes':len(body),'success':True}
    except Exception as exc:return {'url':url,'file':name,'success':False,'error':str(exc)}


if __name__=='__main__':
    records=[fetch(url,name) for name,url in SOURCES.items()]
    pre=DEST/'commit_pre2025.json'
    if pre.exists():
        commits=json.loads(pre.read_text(encoding='utf-8'))
        if commits:
            commit=commits[0]['sha']
            records.append(fetch(f'https://raw.githubusercontent.com/liutianlin0121/seisLM/{commit}/README.md','README_pre2025.md'))
            records.append(fetch(f'https://api.github.com/repos/liutianlin0121/seisLM/git/trees/{commit}?recursive=1','tree_pre2025.json'))
    (DEST/'fuentes.json').write_text(json.dumps({'retrieved_utc':datetime.now(timezone.utc).isoformat(),
        'sources':records},indent=2)+'\n',encoding='utf-8')
    print(json.dumps([{'file':r['file'],'success':r['success'],'bytes':r.get('bytes')} for r in records],indent=2))
