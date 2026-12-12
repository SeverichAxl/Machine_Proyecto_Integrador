"""Representaciones densas (embeddings semánticos + genome PCA) para películas.

Solo utiliza metadatos estáticos (título, géneros, genome de tags) y estadísticas
descriptivas de train (nunca val ni test). Guarda embeddings L2-normalizados para
el modelo Deep Learning híbrido y para el índice vectorial FAISS (RAG semántico).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .common import ROOT, load_config, load_movies, load_train_val, path, set_seed


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, 1e-9)).astype(np.float32)


def _load_genome_features(
    raw_dir: Path, movie_ids: np.ndarray, top_k_tags: int, pca_dim: int, seed: int
) -> tuple[dict[int, str], np.ndarray | None, float]:
    """Construye top-K tags por película y proyección PCA del genome (solo metadatos)."""
    tags_path = raw_dir / "genome-tags.csv"
    scores_path = raw_dir / "genome-scores.csv"
    if not (tags_path.exists() and scores_path.exists()):
        return {}, None, 0.0

    tags = pd.read_csv(tags_path)
    gs = pd.read_csv(
        scores_path,
        dtype={"movieId": "int32", "tagId": "int16", "relevance": "float32"},
    )
    mid_set = set(movie_ids.tolist())
    gs = gs[gs.movieId.isin(mid_set)]
    if gs.empty:
        return {}, None, 0.0

    tag_map = dict(zip(tags.tagId.to_numpy(), tags.tag.to_numpy()))
    tix = pd.Index(tags.tagId.to_numpy())
    mix = pd.Index(movie_ids)
    M = np.zeros((len(movie_ids), len(tags)), dtype=np.float32)
    M[mix.get_indexer(gs.movieId), tix.get_indexer(gs.tagId)] = gs.relevance.to_numpy()

    top_tags_by_movie: dict[int, str] = {}
    has_genome = M.sum(axis=1) > 0
    for idx in np.where(has_genome)[0]:
        top_idx = np.argpartition(-M[idx], min(top_k_tags, M.shape[1] - 1))[:top_k_tags]
        top_idx = top_idx[np.argsort(-M[idx, top_idx])]
        top_tags_by_movie[int(movie_ids[idx])] = ", ".join(
            str(tag_map[int(tags.tagId.iloc[j])]) for j in top_idx if M[idx, j] > 0.25
        )

    n_comp = min(pca_dim, M.shape[0] - 1, M.shape[1])
    if n_comp < 2:
        return top_tags_by_movie, None, 0.0
    pca = PCA(n_components=n_comp, random_state=seed).fit(M)
    Z = _l2_normalize(pca.transform(M))
    coverage = float(has_genome.mean())
    return top_tags_by_movie, Z, coverage


def _encode_texts(
    texts: list[str], model_name: str, batch_size: int, use_st: bool, seed: int
) -> tuple[np.ndarray, str]:
    """Codifica descripciones con Sentence-Transformers (o fallback TF-IDF+SVD)."""
    if use_st:
        try:
            import torch
            from sentence_transformers import SentenceTransformer

            device = "cuda" if torch.cuda.is_available() else "cpu"
            encoder = SentenceTransformer(model_name, device=device)
            emb = encoder.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            return emb.astype(np.float32), f"{model_name} ({device})"
        except Exception as exc:
            print(f"[embeddings] Fallback a TF-IDF+SVD (motivo: {exc})")

    vec = TfidfVectorizer(max_features=4096, ngram_range=(1, 2), stop_words="english")
    X = vec.fit_transform(texts)
    n_comp = min(128, X.shape[0] - 1, X.shape[1] - 1)
    if n_comp >= 2:
        Z = TruncatedSVD(n_components=n_comp, random_state=seed).fit_transform(X)
    else:
        Z = X.toarray()
    return _l2_normalize(Z), "tfidf_svd_fallback"


def build_movie_embeddings(cfg: dict) -> dict:
    """Genera embeddings densos, catálogo enriquecido, vecinos de control y figura 2D."""
    t0 = time.time()
    set_seed(cfg["seed"])
    ec = cfg["embeddings"]
    raw_dir = ROOT / cfg["paths"]["raw"]
    models_dir = path(cfg, "models")
    res_dir = path(cfg, "results")
    fig_dir = path(cfg, "figures")

    train, _ = load_train_val(cfg)
    movies = load_movies(cfg).sort_values("movieId").reset_index(drop=True)
    movie_ids = movies.movieId.to_numpy(dtype=np.int64)

    top_tags_map, genome_emb, genome_cov = _load_genome_features(
        raw_dir,
        movie_ids,
        ec["top_tags_per_movie"],
        ec["genome_pca_dim"],
        cfg["seed"],
    )

    years = movies.title.str.extract(r"\((\d{4})\)\s*$")[0].astype(float)
    top_tags_col = [top_tags_map.get(int(m), "") for m in movie_ids]
    texts = [
        f"{title}. Genres: {genres.replace('|', ', ')}."
        + (f" Themes: {tags}." if tags else "")
        for title, genres, tags in zip(movies.title, movies.genres, top_tags_col)
    ]

    text_emb, encoder_used = _encode_texts(
        texts,
        ec["model_name"],
        ec["batch_size"],
        ec.get("use_sentence_transformer", True),
        cfg["seed"],
    )

    if genome_emb is not None:
        combined = np.hstack(
            [ec["text_weight"] * text_emb, ec["genome_weight"] * genome_emb]
        )
        embeddings = _l2_normalize(combined)
    else:
        embeddings = _l2_normalize(text_emb)

    # Estadísticas SOLO de train (sin leakage)
    tr_stats = train.groupby("movieId").rating.agg(
        train_mean_rating="mean", train_count="count"
    )
    catalog = pd.DataFrame(
        {
            "movieId": movie_ids,
            "title": movies.title.to_numpy(),
            "genres": movies.genres.to_numpy(),
            "year": years.to_numpy(),
            "top_tags": top_tags_col,
            "description": texts,
        }
    ).merge(tr_stats, on="movieId", how="left")
    catalog["train_count"] = catalog["train_count"].fillna(0).astype(int)
    catalog["train_mean_rating"] = catalog["train_mean_rating"].fillna(
        float(train.rating.mean())
    )

    cluster_file = res_dir / "cluster_assignments.csv"
    if cluster_file.exists():
        ca = pd.read_csv(cluster_file)[["movieId", "cluster"]]
        catalog = catalog.merge(ca, on="movieId", how="left")
        catalog["cluster"] = catalog["cluster"].fillna(-1).astype(int)
    else:
        catalog["cluster"] = -1

    np.save(models_dir / "movie_embeddings.npy", embeddings)
    np.save(models_dir / "movie_ids.npy", movie_ids)
    catalog.to_parquet(models_dir / "movie_catalog.parquet", index=False)

    # Evaluación de coherencia semántica (Jaccard de géneros en top-5 vecinos)
    rng = np.random.default_rng(cfg["seed"])
    sample_idx = rng.choice(len(movie_ids), size=min(500, len(movie_ids)), replace=False)
    sims = embeddings[sample_idx] @ embeddings.T
    genre_sets = [set(str(g).split("|")) for g in catalog.genres]
    jaccards = []
    for row_i, m_idx in enumerate(sample_idx):
        s = sims[row_i].copy()
        s[m_idx] = -2.0
        nbrs = np.argpartition(-s, min(5, len(s) - 1))[:5]
        g0 = genre_sets[m_idx]
        for nb in nbrs:
            g1 = genre_sets[nb]
            jaccards.append(len(g0 & g1) / max(len(g0 | g1), 1))
    mean_genre_jaccard = float(np.mean(jaccards)) if jaccards else 0.0

    # Vecinos cualitativos de películas populares en train
    popular_idx = (
        catalog.sort_values("train_count", ascending=False).head(6).index.to_numpy()
    )
    md_lines = [
        "# Inspección cualitativa de embeddings semánticos",
        "",
        f"- **Encoder:** `{encoder_used}`",
        f"- **Dimensión final:** `{embeddings.shape[1]}` (películas: `{embeddings.shape[0]}`)",
        f"- **Cobertura genome:** `{genome_cov:.1%}`",
        f"- **Coherencia de género (Jaccard@5 en muestra de 500):** `{mean_genre_jaccard:.4f}`",
        "",
    ]
    for idx in popular_idx:
        s = embeddings[idx] @ embeddings.T
        s[idx] = -2.0
        top5 = np.argsort(-s)[:5]
        md_lines.append(
            f"### {catalog.loc[idx, 'title']} (`{catalog.loc[idx, 'genres']}`)"
        )
        for nb in top5:
            md_lines.append(
                f"- {catalog.loc[nb, 'title']} (`{catalog.loc[nb, 'genres']}`) — sim={s[nb]:.3f}"
            )
        md_lines.append("")
    (res_dir / "embedding_neighbors.md").write_text("\n".join(md_lines), encoding="utf-8")

    # Proyección 2D de embeddings
    if len(embeddings) >= 3:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        z2 = PCA(n_components=2, random_state=cfg["seed"]).fit_transform(embeddings)
        _, ax = plt.subplots(figsize=(7.5, 5.2))
        colors = catalog["cluster"].to_numpy()
        sc = ax.scatter(z2[:, 0], z2[:, 1], c=colors, s=5, alpha=0.65, cmap="tab10")
        ax.set_title("Espacio de embeddings semánticos de películas (PCA 2D)")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        if (colors >= 0).any():
            plt.colorbar(sc, ax=ax, label="Cluster (Parte I)")
        plt.tight_layout()
        plt.savefig(fig_dir / "embeddings_space.png", dpi=130)
        plt.close()

    summary = {
        "encoder": encoder_used,
        "n_movies": int(embeddings.shape[0]),
        "embedding_dim": int(embeddings.shape[1]),
        "genome_coverage": round(genome_cov, 4),
        "genre_jaccard_at_5": round(mean_genre_jaccard, 4),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (res_dir / "embeddings_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return summary


def main():
    cfg = load_config()
    build_movie_embeddings(cfg)


if __name__ == "__main__":
    main()
