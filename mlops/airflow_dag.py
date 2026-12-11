"""DAG de referencia en Apache Airflow 3 (TaskFlow) para reentrenamiento continuo (CT).

Sigue las reglas de oro de MLOps (Clase 06 · SIS-351):
- Encapsulamiento: cada tarea ejecuta un módulo desacoplado de `src/`.
- Idempotencia: reejecutar el DAG con la misma semilla produce artefactos consistentes.
- XComs ligeros: solo se intercambian metadatos JSON (rutas/estados), nunca DataFrames.
- Separación inner loop (experimentación) vs outer loop (orquestación y monitoreo).
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run_module(module: str) -> dict:
    res = subprocess.run(
        [sys.executable, "-m", module],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    return {"module": module, "returncode": res.returncode, "tail": res.stdout[-300:]}


try:
    from airflow.decorators import dag, task

    @dag(
        dag_id="movielens25m_part2_retraining",
        description="Pipeline MLOps mensual/reactivo: datos -> embeddings/FAISS -> DL + MLflow -> monitoreo -> promoción",
        schedule="@monthly",
        start_date=datetime(2026, 1, 1),
        catchup=False,
        default_args={"retries": 1, "retry_delay": timedelta(minutes=5)},
        tags=["sis351", "movielens25m", "mlops", "parte2"],
    )
    def movielens_retraining_dag():
        @task
        def prepare_temporal_splits() -> dict:
            _run_module("src.make_subset")
            return _run_module("src.split")

        @task
        def check_drift(split_meta: dict) -> dict:
            _run_module("src.monitoring")
            rep = json.loads((ROOT / "reports/results/monitoring_report.json").read_text(encoding="utf-8"))
            return {"overall_status": rep["overall_status"], "split_ok": split_meta["returncode"] == 0}

        @task
        def refresh_embeddings_and_rag(drift_meta: dict) -> dict:
            _run_module("src.embeddings")
            return _run_module("src.semantic_rag")

        @task
        def train_dl_and_register(rag_meta: dict) -> dict:
            return _run_module("src.run_dl")

        @task
        def validate_champion_challenger(train_meta: dict) -> dict:
            _run_module("src.final_eval")
            _run_module("src.error_analysis")
            reg = json.loads((ROOT / "models/model_registry.json").read_text(encoding="utf-8"))
            return {"production_model": reg.get("production_model"), "status": "ready_for_canary"}

        s = prepare_temporal_splits()
        d = check_drift(s)
        r = refresh_embeddings_and_rag(d)
        t = train_dl_and_register(r)
        validate_champion_challenger(t)

    movielens_dag = movielens_retraining_dag()

except ImportError:
    # Permite importar/compilar el archivo en entornos sin Apache Airflow instalado
    movielens_dag = None
