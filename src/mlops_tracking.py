"""Tracking de experimentos (MLflow) y registro versionado de modelos (MLOps).

Registra parámetros, métricas de validación, tiempo de ajuste, hardware y hashes
SHA256 de artefactos. Si MLflow no está instalado en un entorno mínimo, degrada
con elegancia al registro JSON portable (`models/model_registry.json`).
"""
from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

from .common import ROOT, path


def file_sha256(file_path: Path) -> str:
    if not file_path.exists():
        return ""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def hardware_info() -> dict:
    info = {"python": platform.python_version(), "os": platform.system(), "device": "cpu"}
    try:
        import torch

        if torch.cuda.is_available():
            info["device"] = f"cuda:{torch.cuda.get_device_name(0)}"
    except Exception:
        pass
    return info


def log_experiment(
    cfg: dict,
    run_name: str,
    params: dict,
    metrics: dict,
    tags: dict | None = None,
    artifact_paths: list[Path] | None = None,
) -> dict:
    """Registra una corrida en MLflow (si existe) y devuelve el resumen estructurado."""
    ml_cfg = cfg.get("mlops", {})
    tracking_dir = ROOT / ml_cfg.get("tracking_uri", "mlruns")
    exp_name = ml_cfg.get("experiment_name", "movielens25m_part2")
    hw = hardware_info()
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "params": params,
        "metrics": {k: float(v) for k, v in metrics.items() if v == v},
        "tags": {**(tags or {}), **hw, "seed": str(cfg.get("seed", 42))},
        "mlflow_run_id": None,
    }

    try:
        import mlflow

        mlflow.set_tracking_uri(tracking_dir.resolve().as_uri())
        mlflow.set_experiment(exp_name)
        with mlflow.start_run(run_name=run_name) as run:
            for k, v in params.items():
                mlflow.log_param(k, str(v))
            for k, v in record["metrics"].items():
                mlflow.log_metric(k, v)
            mlflow.set_tags(record["tags"])
            for ap in artifact_paths or []:
                if ap.exists() and ap.is_file() and ap.stat().st_size < 50_000_000:
                    mlflow.log_artifact(str(ap))
            record["mlflow_run_id"] = run.info.run_id
    except Exception as exc:
        record["mlflow_note"] = f"fallback_json_only: {exc}"

    return record


def update_model_registry(
    cfg: dict,
    model_name: str,
    version: str,
    artifact_path: Path,
    val_metrics: dict,
    stage: str = "staging",
    notes: str = "",
) -> dict:
    """Actualiza el registro versionado `models/model_registry.json` y copia a `reports/results/`."""
    models_dir = path(cfg, "models")
    res_dir = path(cfg, "results")
    reg_path = models_dir / "model_registry.json"
    if reg_path.exists():
        registry = json.loads(reg_path.read_text(encoding="utf-8"))
    else:
        registry = {"updated_at": "", "production_model": None, "models": []}

    entry = {
        "model_name": model_name,
        "version": version,
        "stage": stage,
        "role": "champion" if stage == "production" else "challenger",
        "artifact": str(artifact_path.relative_to(ROOT)) if artifact_path.is_relative_to(ROOT) else str(artifact_path),
        "sha256_16": file_sha256(artifact_path),
        "signature": {
            "inputs": {"userId": "int64", "movieId": "int64", "timestamp": "int64"},
            "outputs": {"predicted_rating": "float32 [0.5, 5.0]"},
        },
        "val_metrics": {k: round(float(v), 5) for k, v in val_metrics.items() if v == v},
        "registered_at": datetime.now(timezone.utc).isoformat(),
        "hardware": hardware_info(),
        "notes": notes,
    }

    # Reemplazar si ya existe mismo model_name + version
    registry["models"] = [
        m for m in registry["models"] if not (m["model_name"] == model_name and m["version"] == version)
    ]
    if stage == "production":
        for m in registry["models"]:
            if m.get("stage") == "production":
                m["stage"] = "archived"
        registry["production_model"] = f"{model_name}:{version}"
    registry["models"].append(entry)
    registry["updated_at"] = entry["registered_at"]

    payload = json.dumps(registry, indent=2, ensure_ascii=False)
    reg_path.write_text(payload, encoding="utf-8")
    (res_dir / "mlops_registry.json").write_text(payload, encoding="utf-8")
    return registry
