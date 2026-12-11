"""Entrenamiento y tuning en validación de modelos de Deep Learning y Ensamble Híbrido.

Regla metodológica: SOLO lee train y val (`load_train_val`). Nunca lee test.
Registra cada corrida en MLflow y actualiza el registro versionado de modelos.
"""
from __future__ import annotations

import itertools
import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import load_config, load_train_val, mae, path, rmse, set_seed
from .dl_models import (
    ContentHybridRecommender,
    HybridEnsembleRecommender,
    NeuMFRecommender,
)
from .embeddings import build_movie_embeddings
from .mlops_tracking import log_experiment, update_model_registry
from .ranking import ranking_eval


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    dlc = cfg["deep_learning"]
    models_dir = path(cfg, "models")
    res_dir = path(cfg, "results")
    fig_dir = path(cfg, "figures")

    train, val = load_train_val(cfg)

    emb_path = models_dir / "movie_embeddings.npy"
    ids_path = models_dir / "movie_ids.npy"
    if not (emb_path.exists() and ids_path.exists()):
        print("[run_dl] Generando embeddings semánticos requeridos por ContentHybridNet...")
        build_movie_embeddings(cfg)
    movie_embeddings = np.load(emb_path)
    movie_ids = np.load(ids_path)

    rows: list[dict] = []
    history_rows: list[dict] = []
    best: dict[str, dict] = {}
    mlops_runs: list[dict] = []

    def evaluate_and_log(family: str, params: dict, model, fit_s: float):
        pred = model.predict(val)
        v_rmse = rmse(val.rating, pred)
        v_mae = mae(val.rating, pred)
        rk = ranking_eval(model, train, val, train, cfg, cfg["seed"])
        row = {
            "family": family,
            "params": json.dumps(params),
            "fit_seconds": round(fit_s, 1),
            "best_epoch": getattr(model, "best_epoch", None),
            "val_rmse": v_rmse,
            "val_mae": v_mae,
            **rk,
        }
        rows.append(row)
        print(row)

        mlops_runs.append(
            log_experiment(
                cfg,
                run_name=f"{family}_{len(rows)}",
                params={**params, "family": family},
                metrics={
                    "val_rmse": v_rmse,
                    "val_mae": v_mae,
                    f"ndcg@{cfg['ranking']['k']}": rk[f"ndcg@{cfg['ranking']['k']}"],
                    f"recall@{cfg['ranking']['k']}": rk[f"recall@{cfg['ranking']['k']}"],
                    "fit_seconds": fit_s,
                },
                tags={"stage": "part2_validation", "family": family},
            )
        )

        if family not in best or v_rmse < best[family]["val_rmse"]:
            best[family] = {
                "model": model,
                "params": params,
                "val_rmse": v_rmse,
                "val_mae": v_mae,
                **rk,
            }

    # 1. Grid NeuMF (Neural Collaborative Filtering)
    ng = dlc["neumf_grid"]
    for emb_dim, mlp_dims, lr, dropout in itertools.product(
        ng["emb_dim"], ng["mlp_dims"], ng["lr"], ng["dropout"]
    ):
        params = {
            "emb_dim": emb_dim,
            "mlp_dims": mlp_dims,
            "lr": lr,
            "dropout": dropout,
            "batch_size": dlc["batch_size"],
            "epochs": dlc["epochs"],
        }
        t0 = time.time()
        model = NeuMFRecommender(
            emb_dim=emb_dim,
            mlp_dims=tuple(mlp_dims),
            dropout=dropout,
            batch_size=dlc["batch_size"],
            epochs=dlc["epochs"],
            lr=lr,
            weight_decay=dlc["weight_decay"],
            patience=dlc["patience"],
            seed=cfg["seed"],
        ).fit(train, val)
        evaluate_and_log("neumf", params, model, time.time() - t0)

    # 2. Grid ContentHybridNet (Colaborativo + Embeddings Semánticos)
    hg = dlc["hybrid_net_grid"]
    for emb_dim, cproj, mlp_dims, lr, dropout in itertools.product(
        hg["emb_dim"], hg["content_proj_dim"], hg["mlp_dims"], hg["lr"], hg["dropout"]
    ):
        params = {
            "emb_dim": emb_dim,
            "content_proj_dim": cproj,
            "mlp_dims": mlp_dims,
            "lr": lr,
            "dropout": dropout,
            "batch_size": dlc["batch_size"],
            "epochs": dlc["epochs"],
        }
        t0 = time.time()
        model = ContentHybridRecommender(
            movie_ids=movie_ids,
            movie_embeddings=movie_embeddings,
            emb_dim=emb_dim,
            content_proj_dim=cproj,
            mlp_dims=tuple(mlp_dims),
            dropout=dropout,
            batch_size=dlc["batch_size"],
            epochs=dlc["epochs"],
            lr=lr,
            weight_decay=dlc["weight_decay"],
            patience=dlc["patience"],
            seed=cfg["seed"],
        ).fit(train, val)
        evaluate_and_log("content_hybrid", params, model, time.time() - t0)

    # Guardar mejores modelos DL y curvas de entrenamiento
    for fam in ("neumf", "content_hybrid"):
        if fam in best:
            joblib.dump(best[fam]["model"], models_dir / f"{fam}_best.joblib")
            for h in best[fam]["model"].history:
                history_rows.append({"family": fam, **h})

    best_dl_family = min(
        [f for f in ("neumf", "content_hybrid") if f in best],
        key=lambda f: best[f]["val_rmse"],
    )

    # 3. Ensamble híbrido: mejor modelo clásico (Item-KNN) + mejor Deep Learning (calibrado SOLO en val)
    item_knn_path = models_dir / "item_knn_best.joblib"
    if item_knn_path.exists():
        item_knn = joblib.load(item_knn_path)
        dl_model = best[best_dl_family]["model"]
        p_knn = item_knn.predict(val)
        p_dl = dl_model.predict(val)
        best_alpha, best_blend_rmse = 0.5, float("inf")
        for alpha in cfg.get("hybrid_ensemble", {}).get("alphas", [0.0, 0.25, 0.5, 0.75, 1.0]):
            pred_b = np.clip(alpha * p_knn + (1.0 - alpha) * p_dl, 0.5, 5.0)
            score = rmse(val.rating, pred_b)
            if score < best_blend_rmse:
                best_blend_rmse = score
                best_alpha = alpha
        t0 = time.time()
        ens = HybridEnsembleRecommender(
            item_knn, dl_model, alpha=best_alpha, name_a="item_knn", name_b=best_dl_family
        )
        evaluate_and_log(
            "hybrid_ensemble",
            {"alpha_knn": best_alpha, "dl_model": best_dl_family},
            ens,
            time.time() - t0,
        )
        joblib.dump(best["hybrid_ensemble"]["model"], models_dir / "hybrid_ensemble_best.joblib")

    # Exportar resultados de validación y curvas
    pd.DataFrame(rows).to_csv(res_dir / "part2_val_results.csv", index=False)
    hist_df = pd.DataFrame(history_rows)
    if not hist_df.empty:
        hist_df.to_csv(res_dir / "dl_training_history.csv", index=False)
        _, ax = plt.subplots(1, 2, figsize=(11, 4))
        for idx, fam in enumerate(("neumf", "content_hybrid")):
            sub = hist_df[hist_df.family == fam]
            if not sub.empty:
                ax[idx].plot(sub.epoch, sub.train_rmse, "o-", label="Train RMSE")
                ax[idx].plot(sub.epoch, sub.val_rmse, "s-", label="Val RMSE")
                ax[idx].set_title(f"Curva de entrenamiento · {fam}")
                ax[idx].set_xlabel("Época")
                ax[idx].set_ylabel("RMSE")
                ax[idx].legend()
                ax[idx].grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(fig_dir / "dl_training_curves.png", dpi=130)
        plt.close()

    # Seleccionar mejor modelo global de Parte II en validación y registrar en Model Registry
    best_part2_family = min(best, key=lambda f: best[f]["val_rmse"])
    summary = {
        fam: {
            "params": b["params"],
            "val_rmse": b["val_rmse"],
            "val_mae": b["val_mae"],
            f"ndcg@{cfg['ranking']['k']}": b[f"ndcg@{cfg['ranking']['k']}"],
            f"recall@{cfg['ranking']['k']}": b[f"recall@{cfg['ranking']['k']}"],
        }
        for fam, b in best.items()
    }
    summary["best_dl"] = best_dl_family
    summary["best_part2"] = best_part2_family
    (res_dir / "part2_best_config.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (res_dir / "mlops_runs.json").write_text(
        json.dumps(mlops_runs, indent=2), encoding="utf-8"
    )

    # Registrar modelos en el Model Registry (promoviendo el ganador en validación)
    for fam, b in best.items():
        stage = "production" if fam == best_part2_family else "staging"
        update_model_registry(
            cfg,
            model_name=fam,
            version="v2.0",
            artifact_path=models_dir / f"{fam}_best.joblib",
            val_metrics={
                "val_rmse": b["val_rmse"],
                "val_mae": b["val_mae"],
                f"ndcg@{cfg['ranking']['k']}": b[f"ndcg@{cfg['ranking']['k']}"],
            },
            stage=stage,
            notes=f"Params: {b['params']}",
        )

    print(
        f"Mejor DL (val): {best_dl_family} | Mejor Parte II (val): {best_part2_family} "
        f"(RMSE val={best[best_part2_family]['val_rmse']:.4f})"
    )


if __name__ == "__main__":
    main()
