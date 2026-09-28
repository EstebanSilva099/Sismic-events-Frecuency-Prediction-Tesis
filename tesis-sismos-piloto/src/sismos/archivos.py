"""Rutas portables y descargas acotadas, con originales y procedencia."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def project_path(value):
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("La ruta debe quedar dentro del proyecto")
    return path


class Downloader:
    """Límite persistente de bytes recibidos; reutiliza sin alterar originales."""

    def __init__(self, raw_dir, max_bytes=500_000_000):
        self.raw_dir = project_path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.raw_dir / "descargas.json"
        self.manifest = read_json(self.manifest_path) if self.manifest_path.exists() else {
            "bytes_received": 0, "files": {}, "attempts": []
        }
        self.max_bytes = min(int(max_bytes), 500_000_000)
        # Presupuesto del proyecto, incluso si se crea otra selección en otra carpeta.
        self.other_bytes = sum(read_json(p).get("bytes_received", 0)
                               for p in (ROOT / "datos").rglob("descargas.json")
                               if p.resolve() != self.manifest_path.resolve())

    def save(self):
        write_json(self.manifest_path, self.manifest)

    def get(self, url, name, params=None):
        path = (self.raw_dir / name).resolve()
        if not path.is_relative_to(self.raw_dir):
            raise ValueError("Destino fuera de la carpeta de originales")
        request_url = requests.Request("GET", url, params=params).prepare().url
        key = relative(path)
        if path.exists():
            item = self.manifest["files"].get(key)
            if not item or item["url"] != request_url or item["sha256"] != sha256(path):
                raise ValueError(f"Original existente diferente; use otra carpeta de entrada: {key}")
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        attempt = {"url": request_url, "started_utc": utc_now(), "bytes": 0}
        self.manifest["attempts"].append(attempt)
        self.save()
        remaining = self.max_bytes - self.other_bytes - self.manifest["bytes_received"]
        if remaining <= 0:
            raise RuntimeError("Límite acumulado de descarga alcanzado")
        partial = path.with_name(path.name + ".part")
        try:
            with requests.get(request_url, stream=True, timeout=(15, 60),
                              headers={"User-Agent": "tesis-sismos-piloto/1.0", "Accept-Encoding": "identity"}) as response:
                attempt["status"] = response.status_code
                response.raise_for_status()
                size = int(response.headers.get("Content-Length", 0))
                if size > remaining:
                    raise RuntimeError(f"Descarga excedería 500 MB: {size} bytes")
                with partial.open("wb") as output:
                    received = 0
                    while True:
                        remaining = self.max_bytes - self.other_bytes - self.manifest["bytes_received"]
                        if size and received == size:
                            break
                        if remaining <= 0:
                            raise RuntimeError("Presupuesto agotado antes de confirmar fin de descarga")
                        block = response.raw.read(min(65536, remaining), decode_content=False)
                        if not block:
                            break
                        output.write(block)
                        received += len(block)
                        self.manifest["bytes_received"] += len(block)
                        attempt["bytes"] += len(block)
                        self.save()
                    if size and received != size:
                        raise IOError("Respuesta HTTP truncada")
                partial.replace(path)
                self.manifest["files"][key] = {
                    "url": request_url, "status": response.status_code,
                    "retrieved_utc": utc_now(), "bytes": path.stat().st_size,
                    "sha256": sha256(path), "etag": response.headers.get("ETag"),
                    "last_modified": response.headers.get("Last-Modified")
                }
                attempt["complete"] = True
        except Exception as error:
            attempt["error"] = str(error)
            raise
        finally:
            self.save()
        return path
