"""Descarga publica, acotada y versionada; no transmite archivos de la tesis."""
from pathlib import Path
import hashlib
import json
import urllib.request

HERE = Path(__file__).resolve().parent
DEST = HERE/'artefactos'
REV = 'a9e9f79af940a3ea28a49ef9fa495ae89b48d576'
WHEEL_REV = '13a3dcd6ae56c39f5b0750b817c8788a7fc3c99b'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def download(url, path, limit=100_000_000, expected=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if expected and sha(path) != expected:
            raise ValueError('Artefacto existente con checksum incorrecto: '+path.name)
        return sha(path)
    temporary = path.with_suffix(path.suffix+'.part')
    request = urllib.request.Request(url, headers={'User-Agent': 'Thesis-SeisLM-transfer/1.0'})
    total = 0
    with urllib.request.urlopen(request, timeout=90) as response, temporary.open('wb') as f:
        length = response.headers.get('Content-Length')
        if length and int(length) > limit:
            raise ValueError('Artefacto excede el presupuesto de descarga')
        while block := response.read(1024*1024):
            total += len(block)
            if total > limit:
                raise ValueError('Descarga excede limite')
            f.write(block)
    actual = sha(temporary)
    if expected and actual != expected:
        raise ValueError('Checksum descargado incompatible: '+path.name)
    temporary.replace(path)
    print(f'Descargado {path.name}: {total} bytes', flush=True)
    return actual


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    info_url = f'https://huggingface.co/api/models/ltlltl2006/seislm-base/revision/{REV}?blobs=true'
    with urllib.request.urlopen(info_url, timeout=45) as response:
        info = json.load(response)
    assert info['sha'] == REV
    bundle = DEST/'seislm-base'
    entries = []
    by_name = {r['rfilename']: r for r in info['siblings']}
    for name in ['config.json', 'preprocessing.json', 'model.safetensors']:
        record = by_name[name]
        expected = record.get('lfs', {}).get('sha256')
        url = f'https://huggingface.co/ltlltl2006/seislm-base/resolve/{REV}/{name}?download=true'
        checksum = download(url, bundle/name, expected=expected)
        entries.append({'file': name, 'sha256': checksum, 'upstream_sha256': expected, 'url': url})
    wheel = 'seislm-0.2.1-py3-none-any.whl'
    url = f'https://huggingface.co/ltlltl2006/seislm-base/resolve/{WHEEL_REV}/{wheel}?download=true'
    checksum = download(url, DEST/wheel, limit=10_000_000)
    (DEST/'procedencia.json').write_text(json.dumps({'model_revision': REV, 'wheel_revision': WHEEL_REV,
        'bundle': entries, 'wheel': {'file': wheel, 'sha256': checksum, 'url': url},
        'format': 'safetensors', 'legacy_pickle_loaded': False}, indent=2)+'\n', encoding='utf-8')
    print('Artefactos oficiales preparados; hashes registrados. Ningun archivo de la tesis fue subido.', flush=True)


if __name__ == '__main__':
    main()
