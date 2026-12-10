"""Pobiera aktualne dane z serwera kursu do katalogu data/.

    python -m transit.download

Paczka jest odświeżana co noc (nowy dzień danych). Uruchom ponownie, żeby mieć najnowsze dni.
"""
from __future__ import annotations

import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import PurePosixPath

from . import config


def main() -> int:
    url = sys.argv[1] if len(sys.argv) > 1 else config.DATA_URL
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = config.DATA_DIR / "_download.zip"
    print(f"Pobieram {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "tramwaje-course-client"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:5.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    with zipfile.ZipFile(tmp) as z:
        for name in z.namelist():
            parts = PurePosixPath(name).parts
            if parts[0] != "data" or ".." in parts:
                raise SystemExit(f"Nieoczekiwany plik w paczce: {name}")
            target = config.DATA_DIR.joinpath(*parts[1:])
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
    tmp.unlink()
    m = json.loads((config.DATA_DIR / "manifest.json").read_text())
    print(f"Gotowe: {m['n_days']} dni ({m['days'][0]} … {m['days'][-1]}) w {config.DATA_DIR}")
    print("Dalej:  python -m transit.check --full   albo   python -m transit.run")
    return 0


if __name__ == "__main__":
    sys.exit(main())
