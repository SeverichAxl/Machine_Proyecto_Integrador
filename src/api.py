"""API REST de inferencia (FastAPI) para el sistema integrado MovieLens 25M · Parte II.

Ejecución local:
    uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
"""
from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .inference import RecommendationService

app = FastAPI(
    title="MovieLens 25M Recommender & Semantic RAG API",
    version="2.0.0",
    description="Servicio de inferencia Parte II (Deep Learning, Embeddings, FAISS RAG y MLOps).",
)


@lru_cache(maxsize=1)
def get_service() -> RecommendationService:
    return RecommendationService()


class PredictRequest(BaseModel):
    user_id: int
    movie_id: int


class RecommendRequest(BaseModel):
    user_id: int | None = None
    query: str | None = None
    liked_movie_ids: list[int] | None = None
    top_k: int = Field(default=10, ge=1, le=50)


class SearchRequest(BaseModel):
    query: str = Field(min_length=2)
    top_k: int = Field(default=10, ge=1, le=50)


@app.get("/health")
def health():
    svc = get_service()
    return {"status": "ok", **svc.metrics_summary()}


@app.get("/metrics")
def metrics():
    return get_service().metrics_summary()


@app.post("/predict")
def predict(req: PredictRequest):
    try:
        return get_service().predict_rating(req.user_id, req.movie_id)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/recommend")
def recommend(req: RecommendRequest):
    try:
        items = get_service().recommend(
            user_id=req.user_id,
            query=req.query,
            liked_movie_ids=req.liked_movie_ids,
            top_k=req.top_k,
        )
        return {"count": len(items), "recommendations": items}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/search")
def search(req: SearchRequest):
    try:
        items = get_service().semantic_search(req.query, top_k=req.top_k)
        return {"count": len(items), "results": items}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
