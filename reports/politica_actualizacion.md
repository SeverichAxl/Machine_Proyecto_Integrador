# Política de Monitoreo, MLOps y Actualización · Parte II

**Proyecto:** Sistema de Recomendación de Películas (MovieLens 25M · Grupo 4 · SIS-351)  
**Alcance:** Operación continua del sistema integrado (Deep Learning + Embeddings Semánticos + RAG FAISS + API de inferencia).

---

## 1. Versionado y Trazabilidad (MLOps)
- **Código y configuración:** versionado en Git (`config/config.yaml` concentra todos los hiperparámetros y umbrales; semilla fija `seed=42`).
- **Datos:** `data/raw/SOURCE.md` registra URL, fecha y SHA256 del zip; `subset_report.json` y `split_report.json` registran cada filtrado y partición temporal.
- **Experimentos:** cada corrida de Parte II se registra con **MLflow** (`mlruns/`, `src/mlops_tracking.py`) guardando hiperparámetros, métricas de validación (`val_rmse`, `val_mae`, `ndcg@10`, `recall@10`), tiempo de entrenamiento y hardware (GPU/CPU).
- **Registro de modelos:** `models/model_registry.json` (espejado en `reports/results/mlops_registry.json`) versiona los artefactos con hash `sha256_16` y etapa (`staging`, `production`, `archived`).

## 2. Indicadores de Monitoreo Continuo (`src/monitoring.py`)

| Indicador | Qué mide | Umbral Precaución | Umbral Alerta (acción) |
|---|---|---:|---:|
| `psi_rating` | Deriva en distribución de ratings (PSI) | ≥ 0.10 | ≥ 0.20 |
| `psi_user_activity` | Cambio en distribución de actividad de usuarios | ≥ 0.10 | ≥ 0.20 |
| `psi_movie_popularity` | Cambio en concentración de popularidad / cola larga | ≥ 0.10 | ≥ 0.20 |
| `cold_movie_rate` | Fracción de interacciones en películas sin historial en train | ≥ 2% | ≥ 5% |
| `rmse_degradation` | Brecha de RMSE respecto a validación/línea base | +0.01 | +0.02 |
| Latencia P95 (`/metrics`) | Rendimiento del servicio de inferencia FastAPI | > 150 ms | > 300 ms |

## 3. Disparadores y Política de Reentrenamiento
1. **Reentrenamiento programado (calendario):** mensual o al acumular +10% de nuevas interacciones en el catálogo.
2. **Reentrenamiento reactivo (por evento):** cuando `src/monitoring.py` emite estado `REENTRENAR` (PSI ≥ 0.20, degradación RMSE > +0.02 o tasa de películas frías ≥ 5%).
3. **Actualización incremental del índice semántico (FAISS):** al ingresar nuevas películas al catálogo se recalculan solo sus embeddings semánticos (`src/embeddings.py` + `src/semantic_rag.py`), manteniendo cobertura inmediata de *cold start* sin esperar al reentrenamiento completo de la red colaborativa.

## 4. Protocolo de Promoción, Despliegue Seguro y Rollback
1. **Regla anti-leakage en reentrenamiento:** todo nuevo ciclo reconstruye el split temporal por usuario, ejecuta `pytest tests/test_leakage.py tests/test_part2.py` y selecciona hiperparámetros exclusivamente en validación.
2. **Validación Shadow / Canary:** el candidato (`staging`) se compara contra el modelo vigente (`production`) en RMSE global, NDCG@10, latencia P95 y RMSE en segmentos críticos (cuartil bajo de popularidad y géneros difíciles como Horror/Musical).
3. **Criterio de promoción:** solo se promueve a `production` si mejora o empata en RMSE sin degradar NDCG@10 ni superar el límite de latencia P95.
4. **Rollback inmediato:** `models/model_registry.json` conserva la versión anterior (`archived`) y el fallback explícito a `Item-KNN` / `BiasBaseline` para revertir sin caída del servicio.
