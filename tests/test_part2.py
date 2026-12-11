"""Pruebas unitarias y anti-leakage para los módulos de la Parte II sobre datos sintéticos."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.monitoring import compute_psi


def _synthetic_data(n_users: int = 12, n_movies: int = 15, seed: int = 42):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(1, n_users + 1):
        for j in range(12):
            rows.append(
                {
                    "userId": u,
                    "movieId": int(rng.integers(1, n_movies + 1)),
                    "rating": float(rng.choice([1.0, 2.0, 3.0, 3.5, 4.0, 4.5, 5.0])),
                    "timestamp": 1_600_000_000 + u * 1000 + j * 10,
                }
            )
    df = pd.DataFrame(rows).drop_duplicates(["userId", "movieId"]).reset_index(drop=True)
    train = df.iloc[: int(len(df) * 0.75)].copy()
    val = df.iloc[int(len(df) * 0.75) :].copy()
    genres_pool = [
        "Sci-Fi|Thriller",
        "Comedy|Family",
        "Drama|Crime",
        "Horror|Mystery",
        "Romance|Drama",
    ]
    movies = pd.DataFrame(
        {
            "movieId": np.arange(1, n_movies + 1, dtype=np.int64),
            "title": [f"Movie {i} ({1990 + i})" for i in range(1, n_movies + 1)],
            "genres": [genres_pool[i % len(genres_pool)] for i in range(n_movies)],
        }
    )
    return train, val, movies


def test_psi_detects_shift():
    rng = np.random.default_rng(42)
    ref = rng.normal(3.5, 0.8, 1000)
    same = rng.normal(3.5, 0.8, 1000)
    shifted = rng.normal(2.2, 0.8, 1000)
    assert compute_psi(ref, same) < 0.05
    assert compute_psi(ref, shifted) > 0.25


def test_semantic_rag_retriever_search_and_cold_start():
    from src.semantic_rag import SemanticRAGRetriever

    _, _, movies = _synthetic_data()
    movies["description"] = movies["title"] + " " + movies["genres"]
    movies["top_tags"] = "twist, atmospheric"
    movies["train_mean_rating"] = 3.8
    movies["train_count"] = 20
    rng = np.random.default_rng(42)
    emb = rng.normal(size=(len(movies), 16)).astype(np.float32)

    ret = SemanticRAGRetriever(
        catalog=movies, embeddings=emb, use_sentence_transformer=False
    )
    hits = ret.search("sci-fi thriller", top_k=5)
    assert len(hits) == 5
    assert "semantic_score" in hits.columns

    cs = ret.search_by_liked_movies([1, 2], top_k=5)
    assert len(cs) == 5
    assert 1 not in set(cs.movieId) and 2 not in set(cs.movieId)

    expl = ret.build_grounded_explanation(
        hits.iloc[0].to_dict(),
        user_liked_titles=[("Movie 1 (1991)", 4.5)],
        predicted_rating=4.2,
        query="sci-fi thriller",
    )
    assert "4.20/5.0" in expl


def test_dl_models_fit_predict_and_cold_start():
    torch = pytest.importorskip("torch")
    assert torch is not None
    from src.dl_models import (
        ContentHybridRecommender,
        HybridEnsembleRecommender,
        NeuMFRecommender,
    )

    train, val, movies = _synthetic_data()
    neumf = NeuMFRecommender(
        emb_dim=8, mlp_dims=(16, 8), epochs=2, batch_size=32, seed=42
    ).fit(train, val)
    preds = neumf.predict(val)
    assert len(preds) == len(val)
    assert np.all((preds >= 0.5) & (preds <= 5.0))

    # Cold-start user & item fallback
    cold = pd.DataFrame([{"userId": 99999, "movieId": 88888, "timestamp": 1_700_000_000}])
    p_cold = neumf.predict(cold)
    assert np.all((p_cold >= 0.5) & (p_cold <= 5.0))

    rng = np.random.default_rng(42)
    emb = rng.normal(size=(len(movies), 12)).astype(np.float32)
    hybrid = ContentHybridRecommender(
        movie_ids=movies.movieId.to_numpy(),
        movie_embeddings=emb,
        emb_dim=8,
        content_proj_dim=8,
        mlp_dims=(16, 8),
        epochs=2,
        batch_size=32,
        seed=42,
    ).fit(train, val)
    p_h = hybrid.predict(val)
    assert len(p_h) == len(val)
    assert np.all((p_h >= 0.5) & (p_h <= 5.0))

    ens = HybridEnsembleRecommender(neumf, hybrid, alpha=0.5)
    p_e = ens.predict(val)
    assert np.allclose(p_e, np.clip(0.5 * preds + 0.5 * p_h, 0.5, 5.0))
