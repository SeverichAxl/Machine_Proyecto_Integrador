"""Descarga MovieLens 25M y registra fuente, versión, fecha y hash (rúbrica: fuente trazable)."""
import datetime
import hashlib
import shutil
import urllib.request
import zipfile
from .common import load_config, ROOT

URL = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"

def main():
    cfg = load_config()
    raw = ROOT / cfg["paths"]["raw"]
    if (raw / "ratings.csv").exists():
        print("Ya descargado:", raw); return
    raw.parent.mkdir(parents=True, exist_ok=True)
    zpath = raw.parent / "ml-25m.zip"
    print("Descargando", URL)
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0 (MovieLens25M-SIS351)"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(zpath, "wb") as out_f:
        shutil.copyfileobj(resp, out_f, length=1 << 20)
    h = hashlib.sha256()
    with open(zpath, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    sha = h.hexdigest()
    with zipfile.ZipFile(zpath) as z:
        z.extractall(raw.parent)
    (raw.parent / "SOURCE.md").write_text(
        f"# Fuente\n- Dataset: MovieLens 25M (GroupLens)\n- URL: {URL}\n"
        f"- Fecha de descarga: {datetime.date.today()}\n- SHA256 del zip: {sha}\n", encoding="utf-8")
    zpath.unlink()
    print("Listo. Registro en", raw.parent / "SOURCE.md")

if __name__ == "__main__":
    main()
