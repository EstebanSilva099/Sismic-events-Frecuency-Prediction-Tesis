"""Rutas, procedencia y serializacion del experimento ampliado."""
from __future__ import annotations
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'ampliacion'

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')

def project_path(value):
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('La ruta debe permanecer dentro de tesis-sismos-piloto')
    return path

def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()

def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def now():
    return datetime.now(timezone.utc).isoformat()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def load_config(path):
    cfg = read_json(path)
    require(len(cfg['channels']) == 3 and cfg['future_hours'], 'Se requieren tres canales y horizontes')
    require(all(int(h) == h and h > 0 for h in cfg['future_hours']), 'Horizontes enteros positivos requeridos')
    require(cfg['window_seconds'] == 60 and cfg['stride_seconds'] == 60, 'El contrato actual utiliza ventanas de un minuto')
    require(1 <= cfg['download_workers'] <= 2, 'Como maximo dos descargas simultaneas')
    for key in ['raw_dir', 'dataset_dir']:
        project_path(cfg[key])
    return cfg
