# 3.1 Comprensión del problema y solución propuesta (Parte I + Parte II · CRISP-ML(Q))

**Contexto y dolor real del negocio/usuario.** Las plataformas de cine y streaming administran catálogos con decenas de miles de títulos (59,047 películas calificadas en MovieLens 25M), pero cada usuario apenas conoce una fracción mínima (dispersión del **98.50%** en el subconjunto). A esto se suman cuatro problemas críticos observados en los datos: (1) **cola larga de popularidad** (el 1% de las películas concentra el 19.69% de los ratings), (2) **cold-start** de películas nuevas sin historial colaborativo, (3) **deriva temporal** en el comportamiento de calificación (de 3.41 en 2005 a 3.71 en 2019), y (4) **asimetría del error** (recomendar con 5★ una película que el usuario odiará destruye su confianza).

**Problema formulado (en términos de usuario y negocio).** Dado un usuario con historial de calificaciones pasadas (o un usuario nuevo con solo una consulta en lenguaje natural / lista corta de películas favoritas), ¿cómo predecir con precisión su calificación (`0.5` a `5.0`), ordenar recomendaciones relevantes (rating ≥ 4) y explicar por qué se sugiere cada título, manteniendo desempeño estable ante cambios temporales y catálogo creciente?

**Solución propuesta (arquitectura integrada en dos capas · CRISP-ML(Q)).**
- **Capa 1 (Parte I — Base reproducible clásica):** pipeline temporal anti-leakage (70/15/15 por usuario sobre 2,291,670 ratings / 15,000 usuarios), baselines explícitos, 4 familias supervisadas (`Item-KNN`, `Funk SVD`, `Ridge + features`, `HistGB + features`), benchmark AutoML (`FLAML`) y clustering interpretado (`PCA + KMeans k=7`).
- **Capa 2 (Parte II — Deep Learning, Embeddings, RAG y MLOps):**
  1. **Embeddings semánticos densos** (`all-MiniLM-L6-v2` + PCA del genome de tags) para representar contenido y resolver *cold-start*.
  2. **Deep Learning híbrido** en PyTorch (`NeuMF` + `ContentHybridNet` + `HybridEnsemble`) entrenado con early stopping en validación y comparado justamente contra `Item-KNN`.
  3. **RAG y recuperación semántica** con índice vectorial **FAISS** (comparado contra *Sparse TF-IDF* y *Híbrido*), generando recomendaciones por texto libre y explicaciones fundamentadas.
  4. **MLOps completo**: tracking en MLflow, registro versionado con firma y SHA256 (`champion/challenger`), monitoreo de deriva (**PSI 0.1/0.2**), DAG de reentrenamiento en Airflow, API FastAPI y demo interactiva en Streamlit.

**Triángulo Entrada–Transformación–Predicción (E–T–P · Clase 01).**
| Enfoque | Entrada (E) | Transformación (T) | Predicción / Salida (P) |
|---|---|---|---|
| **Item-KNN (Parte I)** | Matriz dispersa usuario–película (residuos de sesgos) | Similitud coseno con contracción (`shrink=50`, `k=50`) | Rating `[0.5, 5.0]` + vecinos explicables |
| **Funk SVD (Parte I)** | Pares `(userId, movieId)` | Factorización latente por SGD (`20` factores, `24` épocas) | Rating `[0.5, 5.0]` |
| **NeuMF / ContentHybridNet (Parte II)** | `(userId, movieId)` + embeddings semánticos de película | Ramas GMF + MLP + proyección de contenido (PyTorch, AdamW, Dropout) | Rating `[0.5, 5.0]` + mitigación de *cold-start* |
| **RAG Semántico (Parte II)** | Consulta en lenguaje natural o perfil de usuario | Embedding denso + búsqueda FAISS (`IndexFlatIP`) + re-ranking híbrido | Top-K películas + explicación fundamentada |

**Variable objetivo.** `rating` (regresión). Evaluación complementaria de ranking: dado el conjunto de películas bien valoradas (rating ≥ 4) por el usuario en el futuro, ¿aparecen entre sus 10 primeras recomendaciones? (NDCG@10, Recall@10).

**Criterios de éxito.**
- *Métricas:* RMSE principal, MAE secundaria; NDCG@10 y Recall@10 como evaluación complementaria; coherencia de género@10 en recuperación semántica (Sparse vs Dense vs Híbrido). El modelo elegido debe superar al baseline de sesgos de forma consistente en validación y test.
- *Interpretabilidad:* explicar por qué se recomienda cada título (vecinos, tags del genome, historial positivo en train) y diagnosticar errores por segmento.
- *Factibilidad y operación:* entrenamiento reproducible en Colab GPU (T4), inferencia portable en CPU vía FastAPI/Streamlit y monitoreo de drift (PSI).

**Conexión con arquitecturas avanzadas (Clases 04 y 05):** `Funk SVD` y `NeuMF` son primos conceptuales de los *autoencoders* de interacciones; el uso de `all-MiniLM-L6-v2` aplica *Transfer Learning* con Transformers (Hugging Face); y como evolución natural de `Item-KNN` + `ContentHybridNet` hacia trabajo futuro se identifica una **GNN sobre grafo heterogéneo** (usuario–película–tag) mediante *message passing*.

**Separación de lo publicado vs. lo propio (Integridad académica · Clase 07).**
| Componente | Origen (publicado / estándar) | Aporte propio del Grupo 4 |
|---|---|---|
| Datos | MovieLens 25M (GroupLens) | Subconjunto reproducible (15K usuarios, 2.29M ratings), filtros auditados y split temporal 70/15/15 |
| Ingeniería y anti-leakage | Metodología CRISP-DM / CRISP-ML(Q) | Features OOF en train, auditoría automatizada AST (`tests/test_leakage.py` 5/5) y `tests/test_part2.py` |
| Modelos Parte I y II | Item-KNN, Funk SVD, FLAML, PyTorch, `all-MiniLM-L6-v2`, FAISS | Implementación unificada, `ContentHybridNet`, ensamble híbrido calibrado en `val`, comparativa justa Parte I vs II |
| RAG, MLOps y Demo | MLflow, FastAPI, Streamlit, Airflow TaskFlow | Benchmark Sparse vs Dense vs Híbrido, explicaciones RAG fundamentadas, monitor PSI, API + Demo integrados |

**Justificación de RMSE.** Penaliza más los errores grandes (predecir 5 cuando es 1), que son los más dañinos para la confianza del usuario; MAE se reporta por ser más fácil de interpretar. Al ser el rating discreto y acotado, ambas métricas son comparables entre modelos. El ranking complementa porque un buen RMSE no garantiza un buen orden de recomendaciones.

**Restricciones y riesgos.**
| Riesgo | Efecto | Mitigación |
|---|---|---|
| Sparsity de la matriz usuario-película | Pocas co-calificaciones para vecinos/factores | Filtros de actividad mínima, contracción (shrinkage) |
| Cold start (usuarios/películas nuevos) | Sin historial en train | Fallback a sesgos; reportar % de ratings en frío y error en ese segmento |
| Sesgo de popularidad | El modelo favorece lo popular | Baseline de popularidad, análisis de error por popularidad |
| Data leakage (medias con todo el dataset, split aleatorio) | Métricas infladas | Split temporal, medias out-of-fold y solo con train |
| Subconjunto vs 25M completos | Resultados no extrapolables | Documentar criterio de muestreo y datos descartados |
| Tiempo y recursos | Imposible iterar con 25M | Muestreo de usuarios completos, grids pequeños |

## Tabla de variables (verificar cifras en el README oficial del dataset)
| Archivo | Variables | Significado |
|---|---|---|
| ratings.csv | userId, movieId, rating, timestamp | Calificación 0.5–5 (pasos de 0.5) de un usuario a una película; timestamp en segundos UTC |
| movies.csv | movieId, title, genres | Título con año entre paréntesis; géneros separados por `\|` |
| tags.csv | userId, movieId, tag, timestamp | Etiquetas libres de usuarios |
| genome-scores.csv | movieId, tagId, relevance | Relevancia (0–1) de cada tag del genoma para una película (cubre solo una parte de las películas) |
| genome-tags.csv | tagId, tag | Nombre de cada tag del genoma |
| links.csv | movieId, imdbId, tmdbId | Enlaces externos |
