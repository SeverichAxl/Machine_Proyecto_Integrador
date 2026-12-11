"""Demo integrada (Streamlit) · MovieLens 25M · Parte II (Deep Learning, RAG y MLOps).

Ejecución local:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import load_config, path
from src.inference import RecommendationService

st.set_page_config(
    page_title="MovieLens 25M · Sistema Integrado (Parte II)",
    page_icon="🎬",
    layout="wide",
)


@st.cache_resource
def load_service():
    return RecommendationService()


cfg = load_config()
res_dir = path(cfg, "results")
fig_dir = path(cfg, "figures")
svc = load_service()

st.title("🎬 Sistema de Recomendación MovieLens 25M · Parte II")
st.caption(
    "SIS-351 · Grupo 4 · Deep Learning (NeuMF / ContentHybridNet) + Embeddings Semánticos + RAG (FAISS) + MLOps"
)

metrics_now = svc.metrics_summary()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Modelo en producción", metrics_now["model_in_production"])
c2.metric("Índice RAG", metrics_now["rag_backend"])
c3.metric("Películas en catálogo", f"{metrics_now['catalog_size']:,}")
c4.metric("Consultas en sesión", metrics_now["total_requests"])

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🎯 Recomendación Personalizada",
        "🔎 Búsqueda Semántica & RAG",
        "📊 Comparativa Parte I vs Parte II",
        "🛡️ MLOps & Monitoreo",
    ]
)

with tab1:
    st.subheader("Recomendación por usuario o modo Cold-Start")
    mode = st.radio(
        "Modo de entrada",
        ["Usuario existente (ID de train)", "Usuario nuevo (Cold-Start por películas favoritas)"],
        horizontal=True,
    )
    top_k = st.slider("Cantidad de recomendaciones (Top-K)", 5, 20, 10, key="rec_k")
    mood = st.text_input("Filtro semántico opcional (ej. 'dark sci-fi thriller')", "")

    if mode.startswith("Usuario existente"):
        default_uid = int(svc.train_history.userId.iloc[0]) if svc.train_history is not None else 1
        uid = st.number_input("userId", min_value=1, value=default_uid, step=1)
        if st.button("Generar recomendaciones", type="primary"):
            try:
                recs = svc.recommend(user_id=int(uid), query=mood.strip() or None, top_k=top_k)
                for idx, r in enumerate(recs, 1):
                    with st.container(border=True):
                        st.markdown(f"**#{idx} · {r['title']}** — Rating estimado: `{r['predicted_rating']:.2f}`")
                        st.markdown(r.get("explanation", ""))
            except Exception as exc:
                st.error(f"Error en inferencia: {exc}")
    else:
        if svc.catalog is not None:
            popular = svc.catalog.sort_values("train_count", ascending=False).head(300)
            choices = dict(zip(popular.title, popular.movieId))
            picked = st.multiselect("Selecciona 2–5 películas que te gusten", list(choices.keys()))
            if st.button("Recomendar por perfil semántico", type="primary") and picked:
                liked_ids = [int(choices[t]) for t in picked]
                recs = svc.recommend(liked_movie_ids=liked_ids, query=mood.strip() or None, top_k=top_k)
                for idx, r in enumerate(recs, 1):
                    with st.container(border=True):
                        st.markdown(
                            f"**#{idx} · {r['title']}** — Similitud semántica: `{r.get('semantic_score', 0):.3f}`"
                        )
                        st.markdown(r.get("explanation", ""))
        else:
            st.warning("Catálogo no disponible aún. Ejecuta `python -m src.embeddings` en Colab.")

with tab2:
    st.subheader("Recuperación semántica vectorial (FAISS + Sentence-Transformers + Genome)")
    q = st.text_input(
        "Describe el tipo de película que buscas",
        "dark psychological sci-fi thriller with plot twists",
    )
    k_s = st.slider("Resultados", 5, 20, 8, key="search_k")
    if st.button("Buscar semánticamente", type="primary"):
        try:
            hits = svc.semantic_search(q, top_k=k_s)
            for idx, r in enumerate(hits, 1):
                with st.container(border=True):
                    st.markdown(
                        f"**#{idx} · {r['title']}** (`{r['genres']}`) — Score: `{r['semantic_score']:.3f}`"
                    )
                    st.markdown(r.get("explanation", ""))
        except Exception as exc:
            st.error(str(exc))

with tab3:
    st.subheader("Resultados comparativos en Test (mismo split temporal 70/15/15)")
    test_csv = res_dir / "test_results.csv"
    if test_csv.exists():
        st.dataframe(pd.read_csv(test_csv), use_container_width=True)
    else:
        st.info("Ejecuta `python -m src.final_eval` para ver la tabla de test.")

    col_a, col_b = st.columns(2)
    dl_fig = fig_dir / "dl_training_curves.png"
    if dl_fig.exists():
        col_a.image(str(dl_fig), caption="Curvas de entrenamiento Deep Learning (Train vs Val)")
    emb_fig = fig_dir / "embeddings_space.png"
    if emb_fig.exists():
        col_b.image(str(emb_fig), caption="Espacio de embeddings semánticos (PCA 2D)")

    comp_fig = fig_dir / "error_comparison_part1_vs_part2.png"
    if comp_fig.exists():
        st.image(str(comp_fig), caption="Comparativa de RMSE por popularidad · Parte I vs Parte II")

with tab4:
    st.subheader("Registro de Modelos (MLOps) y Monitoreo de Deriva")
    reg_path = res_dir / "mlops_registry.json"
    if reg_path.exists():
        st.json(json.loads(reg_path.read_text(encoding="utf-8")))
    else:
        st.info("Ejecuta `python -m src.run_dl` para poblar el registro de modelos.")

    mon_path = res_dir / "monitoring_report.json"
    if mon_path.exists():
        mon = json.loads(mon_path.read_text(encoding="utf-8"))
        st.markdown(f"**Estado general de monitoreo:** `{mon['overall_status']}`")
        st.json(mon["checks"])
    drift_fig = fig_dir / "monitoring_drift.png"
    if drift_fig.exists():
        st.image(str(drift_fig), caption="Monitoreo de deriva de ratings y deriva temporal")
