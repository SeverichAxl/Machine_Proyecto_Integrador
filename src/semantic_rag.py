"""Recuperación semántica (FAISS) y RAG explicable para recomendación de películas.

Construye un índice vectorial sobre los embeddings semánticos de películas (`models/movie_embeddings.npy`)
y permite:
1. Búsqueda semántica en lenguaje natural (p. ej. "dark sci-fi thriller with plot twists").
2. Recuperación híbrida + re-ranking personalizado con el modelo de producción.
3. Generación de explicaciones fundamentadas (RAG) usando tags del genome, géneros y
   películas similares que el usuario calificó >= 4 en train (sin leakage).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import load_config, load_train_val, path
from .embeddings import _l2_normalize, build_movie_embeddings


class SemanticRAGRetriever:
    """Índice vectorial FAISS (con fallback exacto en NumPy) + explicación RAG."""

    def __init__(
        self,
        catalog: pd.DataFrame,
        embeddings: np.ndarray,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        use_sentence_transformer: bool = True,
        faiss_index_path: Path | None = None,
    ):
        self.catalog = catalog.reset_index(drop=True)
        self.embeddings = _l2_normalize(np.asarray(embeddings, dtype=np.float32))
        self.movie_id_to_pos = {
            int(mid): pos for pos, mid in enumerate(self.catalog.movieId.to_numpy())
        }
        self.model_name = model_name
        self.use_sentence_transformer = use_sentence_transformer
        self._encoder = None
        self._tfidf = None
        self._index = None
        self._backend = "numpy"
        self._build_or_load_index(faiss_index_path)

    def _build_or_load_index(self, faiss_index_path: Path | None) -> None:
        try:
            import faiss

            if faiss_index_path and faiss_index_path.exists():
                self._index = faiss.read_index(str(faiss_index_path))
            else:
                dim = self.embeddings.shape[1]
                self._index = faiss.IndexFlatIP(dim)
                self._index.add(self.embeddings)
                if faiss_index_path:
                    faiss.write_index(self._index, str(faiss_index_path))
            self._backend = "faiss"
        except Exception:
            self._index = None
            self._backend = "numpy"

    def _encode_query(self, query: str) -> np.ndarray:
        """Proyecta una consulta de texto al espacio vectorial del catálogo."""
        if self.use_sentence_transformer:
            try:
                if self._encoder is None:
                    import torch
                    from sentence_transformers import SentenceTransformer

                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    self._encoder = SentenceTransformer(self.model_name, device=device)
                q_vec = self._encoder.encode(
                    [query], normalize_embeddings=True, convert_to_numpy=True
                ).astype(np.float32)
                # Si el embedding del catálogo incluye bloque genome concatenado, rellenar con ceros
                target_dim = self.embeddings.shape[1]
                if q_vec.shape[1] < target_dim:
                    pad = np.zeros((1, target_dim - q_vec.shape[1]), dtype=np.float32)
                    q_vec = np.hstack([q_vec, pad])
                elif q_vec.shape[1] > target_dim:
                    q_vec = q_vec[:, :target_dim]
                return _l2_normalize(q_vec)
            except Exception:
                pass

        # Fallback léxico determinista sobre descripciones del catálogo -> vector ponderado
        from sklearn.feature_extraction.text import TfidfVectorizer

        if self._tfidf is None:
            self._tfidf = TfidfVectorizer(max_features=4096, ngram_range=(1, 2))
            self._tfidf_mat = self._tfidf.fit_transform(self.catalog["description"].fillna(""))
        q_tf = self._tfidf.transform([query])
        scores = np.asarray((self._tfidf_mat @ q_tf.T).toarray()).ravel()
        if scores.max() > 0:
            top = np.argsort(-scores)[:10]
            w = scores[top][:, None]
            q_vec = (self.embeddings[top] * w).sum(axis=0, keepdims=True)
            return _l2_normalize(q_vec)
        return _l2_normalize(self.embeddings.mean(axis=0, keepdims=True))

    def search_by_vector(
        self, query_vec: np.ndarray, top_k: int = 10, exclude_ids: set[int] | None = None
    ) -> pd.DataFrame:
        q = _l2_normalize(np.asarray(query_vec, dtype=np.float32).reshape(1, -1))
        fetch_k = min(len(self.catalog), top_k + len(exclude_ids or set()) + 10)
        if self._index is not None:
            sims, idxs = self._index.search(q, fetch_k)
            sims, idxs = sims[0], idxs[0]
        else:
            all_sims = (self.embeddings @ q.T).ravel()
            idxs = np.argsort(-all_sims)[:fetch_k]
            sims = all_sims[idxs]

        excl = exclude_ids or set()
        rows = []
        for idx, sim in zip(idxs, sims):
            if idx < 0:
                continue
            mid = int(self.catalog.iloc[idx]["movieId"])
            if mid in excl:
                continue
            row = self.catalog.iloc[idx].to_dict()
            row["semantic_score"] = round(float(sim), 4)
            rows.append(row)
            if len(rows) >= top_k:
                break
        return pd.DataFrame(rows)

    def search(
        self, query: str, top_k: int = 10, exclude_ids: set[int] | None = None
    ) -> pd.DataFrame:
        return self.search_by_vector(self._encode_query(query), top_k=top_k, exclude_ids=exclude_ids)

    def search_by_liked_movies(
        self, liked_movie_ids: list[int], top_k: int = 10
    ) -> pd.DataFrame:
        """Recomendación cold-start por perfil semántico promedio de películas favoritas."""
        positions = [self.movie_id_to_pos[m] for m in liked_movie_ids if m in self.movie_id_to_pos]
        if not positions:
            return self.catalog.sort_values("train_count", ascending=False).head(top_k).assign(
                semantic_score=0.0
            )
        profile_vec = self.embeddings[positions].mean(axis=0, keepdims=True)
        return self.search_by_vector(profile_vec, top_k=top_k, exclude_ids=set(liked_movie_ids))

    def build_grounded_explanation(
        self,
        movie_row: dict,
        user_liked_titles: list[tuple[str, float]] | None = None,
        predicted_rating: float | None = None,
        query: str | None = None,
    ) -> str:
        """Genera explicación RAG fundamentada exclusivamente en evidencia recuperada."""
        parts = [f"**{movie_row['title']}** ({movie_row['genres'].replace('|', ', ')})"]
        if predicted_rating is not None:
            parts.append(f"Rating estimado: **{predicted_rating:.2f}/5.0**.")
        if query:
            parts.append(
                f"Similitud semántica con tu consulta *'{query}'*: `{movie_row.get('semantic_score', 0.0):.3f}`."
            )
        if movie_row.get("top_tags"):
            tags_short = ", ".join(str(movie_row["top_tags"]).split(", ")[:5])
            parts.append(f"Temas clave (genome): {tags_short}.")
        if user_liked_titles:
            liked_str = "; ".join(f"{t} ({r:.1f}★)" for t, r in user_liked_titles[:3])
            parts.append(f"Coincide con tu historial positivo en train: {liked_str}.")
        return " ".join(parts)


def build_rag_index_and_eval(cfg: dict) -> dict:
    """Construye el índice FAISS persistente y evalúa consultas benchmark de recuperación."""
    t0 = time.time()
    models_dir = path(cfg, "models")
    res_dir = path(cfg, "results")
    ec = cfg["embeddings"]
    rc = cfg["rag"]

    emb_path = models_dir / "movie_embeddings.npy"
    cat_path = models_dir / "movie_catalog.parquet"
    if not (emb_path.exists() and cat_path.exists()):
        build_movie_embeddings(cfg)

    embeddings = np.load(emb_path)
    catalog = pd.read_parquet(cat_path)
    index_path = models_dir / "faiss_movies.index"
    if index_path.exists():
        index_path.unlink()

    retriever = SemanticRAGRetriever(
        catalog=catalog,
        embeddings=embeddings,
        model_name=ec["model_name"],
        use_sentence_transformer=ec.get("use_sentence_transformer", True),
        faiss_index_path=index_path,
    )

    benchmark_queries = [
        ("dark psychological sci-fi thriller with plot twists", {"Sci-Fi", "Thriller", "Mystery"}),
        ("heartwarming animated family comedy adventure", {"Animation", "Children", "Comedy", "Adventure"}),
        ("classic crime mafia drama with high acclaim", {"Crime", "Drama"}),
        ("supernatural horror ghost haunted house", {"Horror", "Thriller"}),
        ("romantic period drama in historical setting", {"Romance", "Drama"}),
    ]

    md_lines = [
        "# Evaluación de Recuperación Semántica & RAG (FAISS)",
        "",
        f"- **Backend índice:** `{retriever._backend}`",
        f"- **Películas indexadas:** `{len(catalog)}` (dimensión `{embeddings.shape[1]}`)",
        "",
    ]
    hit_rates = []
    for query, expected_genres in benchmark_queries:
        hits = retriever.search(query, top_k=rc["top_k_return"])
        genre_match = hits["genres"].apply(
            lambda g: len(set(str(g).split("|")) & expected_genres) > 0
        )
        p_at_k = float(genre_match.mean()) if len(hits) else 0.0
        hit_rates.append(p_at_k)
        md_lines.append(f"## Consulta: *\"{query}\"* (coherencia de género@{rc['top_k_return']}: `{p_at_k:.2f}`)")
        for _, r in hits.head(5).iterrows():
            expl = retriever.build_grounded_explanation(r.to_dict(), query=query)
            md_lines.append(f"- {expl}")
        md_lines.append("")

    mean_precision = float(np.mean(hit_rates)) if hit_rates else 0.0
    md_lines.insert(4, f"- **Coherencia promedio de género@{rc['top_k_return']}:** `{mean_precision:.4f}`")
    (res_dir / "rag_eval.md").write_text("\n".join(md_lines), encoding="utf-8")

    # Verificar que train carga sin tocar test (sanity check para RAG personalizado)
    train, _ = load_train_val(cfg)
    summary = {
        "backend": retriever._backend,
        "indexed_movies": int(len(catalog)),
        "embedding_dim": int(embeddings.shape[1]),
        "benchmark_genre_coherence_at_k": round(mean_precision, 4),
        "train_rows_available_for_profile": int(len(train)),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (res_dir / "rag_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main():
    cfg = load_config()
    build_rag_index_and_eval(cfg)


if __name__ == "__main__":
    main()
