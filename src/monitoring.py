"""Monitoreo de deriva de datos (PSI), deriva temporal y degradación de desempeño.

Compara la ventana de referencia (`train`) contra la ventana reciente (`val`) y
verifica los umbrales de la política de actualización (`config/config.yaml`).
Solo consume `load_train_val` y reportes agregados para respetar la regla anti-leakage.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import load_config, load_train_val, path


def compute_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """Population Stability Index (PSI) entre distribución de referencia y actual."""
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0
    quantiles = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        edges = np.linspace(min(ref.min(), cur.min()), max(ref.max(), cur.max()) + 1e-6, n_bins + 1)
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_pct = np.histogram(ref, bins=edges)[0] / len(ref)
    cur_pct = np.histogram(cur, bins=edges)[0] / len(cur)
    eps = 1e-6
    ref_pct = np.clip(ref_pct, eps, None)
    cur_pct = np.clip(cur_pct, eps, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def _status(val: float, warn: float, alert: float) -> str:
    if val >= alert:
        return "ALERTA"
    if val >= warn:
        return "PRECAUCION"
    return "OK"


def run_monitoring(cfg: dict) -> dict:
    mc = cfg["monitoring"]
    res_dir = path(cfg, "results")
    fig_dir = path(cfg, "figures")
    train, val = load_train_val(cfg)

    # 1. PSI en distribución de ratings, actividad de usuario y popularidad de películas
    psi_rating = compute_psi(train.rating.to_numpy(), val.rating.to_numpy(), mc["psi_bins"])
    uc_tr = train.userId.value_counts()
    mc_tr = train.movieId.value_counts()
    psi_user_act = compute_psi(
        train.userId.map(uc_tr).to_numpy(),
        val.userId.map(uc_tr).fillna(0).to_numpy(),
        mc["psi_bins"],
    )
    psi_movie_pop = compute_psi(
        train.movieId.map(mc_tr).to_numpy(),
        val.movieId.map(mc_tr).fillna(0).to_numpy(),
        mc["psi_bins"],
    )

    # 2. Tasa de ítems fríos y cambio de media de ratings
    cold_movie_rate = float((~val.movieId.isin(mc_tr.index)).mean())
    mean_shift = float(val.rating.mean() - train.rating.mean())

    # 3. Revisión de degradación RMSE desde resultados guardados (si existen)
    rmse_gap_info = {}
    test_csv = res_dir / "test_results.csv"
    if test_csv.exists():
        tdf = pd.read_csv(test_csv)
        valid_rows = tdf.dropna(subset=["test_rmse", "val_rmse"])
        for _, r in valid_rows.iterrows():
            gap = float(r["test_rmse"] - r["val_rmse"])
            rmse_gap_info[str(r["modelo"])] = {
                "val_rmse": round(float(r["val_rmse"]), 4),
                "test_rmse": round(float(r["test_rmse"]), 4),
                "gap": round(gap, 4),
                "status": "ALERTA" if gap > mc["rmse_degradation_alert"] else "OK",
            }

    checks = {
        "psi_rating": {
            "value": round(psi_rating, 4),
            "status": _status(psi_rating, mc["psi_warn_threshold"], mc["psi_alert_threshold"]),
        },
        "psi_user_activity": {
            "value": round(psi_user_act, 4),
            "status": _status(psi_user_act, mc["psi_warn_threshold"], mc["psi_alert_threshold"]),
        },
        "psi_movie_popularity": {
            "value": round(psi_movie_pop, 4),
            "status": _status(psi_movie_pop, mc["psi_warn_threshold"], mc["psi_alert_threshold"]),
        },
        "cold_movie_rate": {
            "value": round(cold_movie_rate, 5),
            "status": "ALERTA" if cold_movie_rate >= mc["cold_movie_rate_alert"] else "OK",
        },
        "rating_mean_shift": {
            "value": round(mean_shift, 4),
            "status": "PRECAUCION" if abs(mean_shift) >= 0.10 else "OK",
        },
    }

    overall = (
        "REENTRENAR"
        if any(c["status"] == "ALERTA" for c in checks.values())
        else ("OBSERVAR" if any(c["status"] == "PRECAUCION" for c in checks.values()) else "ESTABLE")
    )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference_window": {"split": "train", "n_rows": int(len(train))},
        "current_window": {"split": "val", "n_rows": int(len(val))},
        "overall_status": overall,
        "checks": checks,
        "model_generalization_gaps": rmse_gap_info,
    }
    (res_dir / "monitoring_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Figura de monitoreo: distribución de ratings train vs val + media anual
    _, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    bins = np.arange(0.25, 5.5, 0.5)
    ax[0].hist(train.rating, bins=bins, density=True, alpha=0.55, label="Train (referencia)", color="#4c78a8")
    ax[0].hist(val.rating, bins=bins, density=True, alpha=0.55, label="Val (ventana reciente)", color="#f5a00f")
    ax[0].set_title(f"Distribución de ratings (PSI={psi_rating:.4f})")
    ax[0].set_xlabel("Rating")
    ax[0].legend()

    tr_yr = pd.to_datetime(train.timestamp, unit="s").dt.year
    va_yr = pd.to_datetime(val.timestamp, unit="s").dt.year
    tr_by_yr = train.groupby(tr_yr).rating.mean()
    va_by_yr = val.groupby(va_yr).rating.mean()
    ax[1].plot(tr_by_yr.index, tr_by_yr.values, "o-", label="Train", color="#4c78a8")
    ax[1].plot(va_by_yr.index, va_by_yr.values, "s-", label="Val", color="#f5a00f")
    ax[1].set_title("Deriva temporal del rating medio por año")
    ax[1].set_xlabel("Año")
    ax[1].set_ylabel("Rating medio")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "monitoring_drift.png", dpi=130)
    plt.close()

    md = [
        "# Reporte de Monitoreo y Deriva (MLOps)",
        "",
        f"- **Estado general:** `{overall}`",
        f"- **Ventana referencia (`train`):** `{len(train):,}` ratings",
        f"- **Ventana monitoreada (`val`):** `{len(val):,}` ratings",
        "",
        "| Indicador | Valor | Estado |",
        "|---|---:|---|",
    ]
    for k, v in checks.items():
        md.append(f"| `{k}` | {v['value']} | **{v['status']}** |")
    (res_dir / "monitoring_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main():
    cfg = load_config()
    run_monitoring(cfg)


if __name__ == "__main__":
    main()
