"""Servicio de inferencia unificado (Parte I + Parte II: DL, Híbrido y RAG Semántico).

Carga el modelo promovido en `models/model_registry.json` (o fallback al mejor modelo
disponible), el índice vectorial FAISS y el catálogo de películas. Expone métodos
listos para la API REST (FastAPI) y la demo interactiva (Streamlit).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .common import ROOT, load_config, path
from .semantic_rag import SemanticRAGRetriever


def _clean_json_dict(d: dict) -> dict:
    """Convierte NaN/inf/tipos NumPy a tipos Python compatibles con JSON estricto."""
    out = {}
    for k, v in d.items():
        if isinstance(v, (np.floating, float)):
            fv = float(v)
            out[k] = None if not np.isfinite(fv) else fv
        elif isinstance(v, np.integer):
            out[k] = int(v)
        else:
            out[k] = v
    return out


class _CatalogFallbackModel:
    """Fallback ligero basado en media de catálogo cuando no existen artefactos .joblib locales."""

    def __init__(self, catalog: pd.DataFrame):
        self.mu = float(catalog["train_mean_rating"].mean()) if len(catalog) else 3.57
        self.means = dict(zip(catalog["movieId"].to_numpy(), catalog["train_mean_rating"].to_numpy()))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        vals = [self.means.get(int(m), self.mu) for m in df["movieId"].to_numpy()]
        return np.clip(np.asarray(vals, dtype=np.float32), 0.5, 5.0)


class RecommendationService:
    """Motor de inferencia desacoplado para producción y demo."""

    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        self.models_dir = path(self.cfg, "models")
        self.proc_dir = path(self.cfg, "processed")
        self.model = None
        self.model_name = "none"
        self.catalog: pd.DataFrame | None = None
        self.retriever: SemanticRAGRetriever | None = None
        self.train_history: pd.DataFrame | None = None
        self.request_count = 0
        self.latencies_ms: list[float] = []
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        # 1. Cargar modelo promovido en Model Registry (o mejor disponible)
        reg_path = self.models_dir / "model_registry.json"
        candidates: list[tuple[str, Path]] = []
        if reg_path.exists():
            reg = json.loads(reg_path.read_text(encoding="utf-8"))
            prod = reg.get("production_model")
            for m in reg.get("models", []):
                if f"{m['model_name']}:{m['version']}" == prod:
                    candidates.append((m["model_name"], ROOT / m["artifact"]))
        for fallback in (
            "hybrid_ensemble",
            "content_hybrid",
            "neumf",
            "item_knn",
            "funk_svd",
            "bias_baseline",
        ):
            candidates.append((fallback, self.models_dir / f"{fallback}_best.joblib"))

        for name, fpath in candidates:
            if fpath.exists():
                self.model = joblib.load(fpath)
                self.model_name = name
                break

        # 2. Cargar catálogo, embeddings e índice FAISS (o auto-bootstrap desde reports/results/ en despliegue cloud)
        cat_path = self.models_dir / "movie_catalog.parquet"
        emb_path = self.models_dir / "movie_embeddings.npy"
        used_cloud_bootstrap = False
        if not (cat_path.exists() and emb_path.exists()):
            used_cloud_bootstrap = self._bootstrap_catalog_from_reports(cat_path, emb_path)

        if cat_path.exists() and emb_path.exists():
            self.catalog = pd.read_parquet(cat_path)
            embeddings = np.load(emb_path)
            ec = self.cfg.get("embeddings", {})
            self.retriever = SemanticRAGRetriever(
                catalog=self.catalog,
                embeddings=embeddings,
                model_name=ec.get("model_name", "sentence-transformers/all-MiniLM-L6-v2"),
                use_sentence_transformer=(False if used_cloud_bootstrap else ec.get("use_sentence_transformer", True)),
                faiss_index_path=self.models_dir / "faiss_movies.index",
            )

        # 3. Historial de train (solo train.parquet, para excluir vistas y explicar)
        tr_path = self.proc_dir / "train.parquet"
        if tr_path.exists():
            self.train_history = pd.read_parquet(tr_path)[["userId", "movieId", "rating"]]

        # 4. Fallback ligero si no hay modelos .joblib locales (p. ej. demo rápida en laptop sin GPU)
        if self.model is None and self.catalog is not None:
            self.model = _CatalogFallbackModel(self.catalog)
            self.model_name = "catalog_fallback (demo cloud/local)"

    def _bootstrap_catalog_from_reports(self, cat_path: Path, emb_path: Path) -> bool:
        """Construye catálogo y embeddings ligeros desde `reports/results/` si `models/` está vacío (cloud)."""
        res_dir = path(self.cfg, "results")
        ca_path = res_dir / "cluster_assignments.csv"
        cp_path = res_dir / "cluster_profiles.csv"
        if not (ca_path.exists() and cp_path.exists()):
            return False

        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        ca = pd.read_csv(ca_path)
        cp = pd.read_csv(cp_path)
        df = ca.merge(cp, on="cluster", how="left")
        df["year"] = df["title"].str.extract(r"\((\d{4})\)\s*$")[0].astype(float)
        df["genres"] = df["top_genres"].fillna("Drama").str.replace(", ", "|", regex=False)
        df["top_tags"] = df["top_tags"].fillna("")
        df["train_mean_rating"] = df["mean_rating"].fillna(3.57).round(4)
        df["train_count"] = df["median_n_ratings"].fillna(50).astype(int)
        df["description"] = (
            df["title"].astype(str)
            + ". Genres: "
            + df["genres"].str.replace("|", ", ", regex=False)
            + ". Themes: "
            + df["top_tags"].astype(str)
        )
        catalog = df[
            ["movieId", "title", "genres", "year", "top_tags", "description", "train_mean_rating", "train_count", "cluster"]
        ].reset_index(drop=True)
        catalog.to_parquet(cat_path, index=False)

        vec = TfidfVectorizer(max_features=4096, ngram_range=(1, 2), stop_words="english")
        X = vec.fit_transform(catalog["description"])
        Z = TruncatedSVD(n_components=64, random_state=int(self.cfg.get("seed", 42))).fit_transform(X).astype(np.float32)
        norms = np.linalg.norm(Z, axis=1, keepdims=True)
        Z = (Z / np.maximum(norms, 1e-9)).astype(np.float32)
        np.save(emb_path, Z)
        return True

    def _user_seen_and_liked(self, user_id: int) -> tuple[set[int], list[tuple[str, float]]]:
        if self.train_history is None or self.catalog is None:
            return set(), []
        sub = self.train_history[self.train_history.userId == user_id]
        seen = set(sub.movieId.tolist())
        liked = sub[sub.rating >= 4.0].sort_values("rating", ascending=False).head(5)
        title_map = dict(zip(self.catalog.movieId, self.catalog.title))
        liked_titles = [
            (str(title_map.get(int(r.movieId), r.movieId)), float(r.rating))
            for r in liked.itertuples(index=False)
        ]
        return seen, liked_titles

    def predict_rating(self, user_id: int, movie_id: int) -> dict:
        t0 = time.perf_counter()
        if self.model is None:
            raise RuntimeError("No hay ningún modelo entrenado disponible en models/.")
        df = pd.DataFrame(
            [{"userId": int(user_id), "movieId": int(movie_id), "timestamp": int(time.time())}]
        )
        pred = float(self.model.predict(df)[0])
        ms = (time.perf_counter() - t0) * 1000
        self.request_count += 1
        self.latencies_ms.append(ms)
        return {
            "user_id": int(user_id),
            "movie_id": int(movie_id),
            "predicted_rating": round(pred, 4),
            "model": self.model_name,
            "latency_ms": round(ms, 2),
        }

    def semantic_search(self, query: str, top_k: int = 10) -> list[dict]:
        t0 = time.perf_counter()
        if self.retriever is None:
            raise RuntimeError("Índice semántico no disponible. Ejecuta `python -m src.semantic_rag`.")
        hits = self.retriever.search(query, top_k=top_k)
        out = []
        for _, r in hits.iterrows():
            d = _clean_json_dict(r.to_dict())
            d["explanation"] = self.retriever.build_grounded_explanation(d, query=query)
            out.append(d)
        self.request_count += 1
        self.latencies_ms.append((time.perf_counter() - t0) * 1000)
        return out

    def recommend(
        self,
        user_id: int | None = None,
        query: str | None = None,
        liked_movie_ids: list[int] | None = None,
        top_k: int = 10,
    ) -> list[dict]:
        """Recomendación híbrida: recuperación semántica/catálogo + re-ranking con modelo DL/Híbrido."""
        t0 = time.perf_counter()
        if self.catalog is None:
            raise RuntimeError("Catálogo no encontrado. Ejecuta `python -m src.embeddings`.")
        rc = self.cfg.get("rag", {})
        pool_k = max(top_k * 3, rc.get("top_k_retrieve", 30))

        seen, liked_titles = self._user_seen_and_liked(user_id) if user_id is not None else (set(), [])
        if liked_movie_ids:
            seen |= set(liked_movie_ids)

        if query and self.retriever is not None:
            cand = self.retriever.search(query, top_k=pool_k, exclude_ids=seen)
        elif liked_movie_ids and self.retriever is not None:
            cand = self.retriever.search_by_liked_movies(liked_movie_ids, top_k=pool_k)
        else:
            cand = (
                self.catalog[~self.catalog.movieId.isin(seen)]
                .sort_values("train_count", ascending=False)
                .head(max(pool_k, 150))
                .copy()
            )
            cand["semantic_score"] = 0.0

        if cand.empty:
            return []

        if self.model is not None and user_id is not None:
            req_df = pd.DataFrame(
                {
                    "userId": np.full(len(cand), int(user_id), dtype=np.int64),
                    "movieId": cand.movieId.to_numpy(dtype=np.int64),
                    "timestamp": np.full(len(cand), int(time.time()), dtype=np.int64),
                }
            )
            cand["predicted_rating"] = self.model.predict(req_df)
        else:
            cand["predicted_rating"] = cand["train_mean_rating"]

        if query:
            a_sem = rc.get("rerank_alpha_semantic", 0.45)
            a_rat = rc.get("rerank_alpha_rating", 0.55)
            cand["final_score"] = a_sem * cand["semantic_score"] + a_rat * (cand["predicted_rating"] / 5.0)
        else:
            cand["final_score"] = cand["predicted_rating"]

        cand = cand.sort_values("final_score", ascending=False).head(top_k)
        results = []
        for _, r in cand.iterrows():
            d = _clean_json_dict(r.to_dict())
            if self.retriever is not None:
                d["explanation"] = self.retriever.build_grounded_explanation(
                    d,
                    user_liked_titles=liked_titles,
                    predicted_rating=float(d["predicted_rating"]),
                    query=query,
                )
            d["model"] = self.model_name
            results.append(d)

        self.request_count += 1
        self.latencies_ms.append((time.perf_counter() - t0) * 1000)
        return results

    def metrics_summary(self) -> dict:
        arr = np.asarray(self.latencies_ms, dtype=np.float64) if self.latencies_ms else np.array([0.0])
        return {
            "model_in_production": self.model_name,
            "rag_backend": self.retriever._backend if self.retriever else "unavailable",
            "catalog_size": int(len(self.catalog)) if self.catalog is not None else 0,
            "total_requests": self.request_count,
            "latency_p50_ms": round(float(np.percentile(arr, 50)), 2),
            "latency_p95_ms": round(float(np.percentile(arr, 95)), 2),
        }
