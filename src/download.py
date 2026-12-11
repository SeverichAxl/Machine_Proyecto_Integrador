"""Descarga MovieLens 25M y registra fuente, versión, fecha y hash (rúbrica: fuente trazable)."""
import datetime
import hashlib
import shutil
import ssl
import urllib.error
import urllib.request
import zipfile
from .common import load_config, ROOT

URL = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"
EXPECTED_SHA256 = "8b21cfb7eb1706b4ec0aac894368d90acf26ebdfb6aced3ebd4ad5bd1eb9c6aa"


def _download_file(url: str, dest) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (MovieLens25M-SIS351)"})
    ctx = ssl.create_default_context()
    try:
        import certifi

        ctx.load_verify_locations(certifi.where())
    except Exception:
        pass

    try:
        with urllib.request.urlopen(req, timeout=180, context=ctx) as resp, open(dest, "wb") as out_f:
            shutil.copyfileobj(resp, out_f, length=1 << 20)
    except urllib.error.URLError as exc:
        if "CERTIFICATE_VERIFY_FAILED" not in str(exc):
            raise
        # files.grouplens.org suele omitir el certificado intermedio en Linux/Colab;
        # se descarga y se valida criptográficamente contra EXPECTED_SHA256.
        print("[download] Aviso TLS en servidor GroupLens; reintentando y validando SHA256...")
        unverified = ssl._create_unverified_context()
        with urllib.request.urlopen(req, timeout=180, context=unverified) as resp, open(dest, "wb") as out_f:
            shutil.copyfileobj(resp, out_f, length=1 << 20)


def main():
    cfg = load_config()
    raw = ROOT / cfg["paths"]["raw"]
    if (raw / "ratings.csv").exists():
        print("Ya descargado:", raw); return
    raw.parent.mkdir(parents=True, exist_ok=True)
    zpath = raw.parent / "ml-25m.zip"
    print("Descargando", URL)
    _download_file(URL, zpath)
    h = hashlib.sha256()
    with open(zpath, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    sha = h.hexdigest()
    if sha != EXPECTED_SHA256:
        zpath.unlink(missing_ok=True)
        raise RuntimeError(f"SHA256 inesperado para ml-25m.zip: {sha} != {EXPECTED_SHA256}")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(raw.parent)
    (raw.parent / "SOURCE.md").write_text(
        f"# Fuente\n- Dataset: MovieLens 25M (GroupLens)\n- URL: {URL}\n"
        f"- Fecha de descarga: {datetime.date.today()}\n- SHA256 del zip: {sha}\n", encoding="utf-8")
    zpath.unlink()
    print("Listo. SHA256 verificado y registro en", raw.parent / "SOURCE.md")

if __name__ == "__main__":
    main()
