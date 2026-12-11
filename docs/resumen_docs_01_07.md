# Resumen integrado de las clases 01–07 (SIS-351)

> **Qué es este documento.** Síntesis en español de las siete presentaciones del curso que están en `docs/` (`01` a `07`), más su conexión explícita con el Proyecto Integrador Parte I (MovieLens 25M, Grupo 4). Está escrito para que **otro agente o una persona** pueda leerlo como contexto único y entender qué se ha visto en el curso, qué se espera en la evaluación y cómo se relaciona con el repositorio.
>
> **Método.** Los siete PDF son **solo imágenes** (sin capa de texto). El contenido se recuperó con OCR local (Windows.Media.Ocr, es-ES) página por página y se reconstruyó en orden de lectura. Se verificó que cada documento está completo: `01` 84 p, `02` 107 p, `03` 107 p, `04` 167 p, `05` 139 p, `06` 177 p, `07` 22 p.
>
> **Advertencia de fidelidad.** Las cifras de laboratorios (siluetas, accuracy, RMSE de ejemplo) provienen de OCR de diapositivas y pueden tener errores de dígito. Si una cifra se va a citar en el informe o en la defensa, **verifíquela en el PDF original**. Las ideas, definiciones, arquitecturas y metodologías sí son fiables.
>
> **Fecha del resumen.** 2026-12-11.

---

## Índice

- [0. Cómo usar este documento](#0-cómo-usar-este-documento)
- [1. Mapa general del curso](#1-mapa-general-del-curso)
- [2. Clase 01 — Introducción a Machine Learning](#2-clase-01--introducción-a-machine-learning)
- [3. Clase 02 — Aprendizaje supervisado](#3-clase-02--aprendizaje-supervisado)
- [4. Clase 03 — Aprendizaje no supervisado](#4-clase-03--aprendizaje-no-supervisado)
- [5. Clase 04 — Deep Learning, parte 1](#5-clase-04--deep-learning-parte-1)
- [6. Clase 05 — Deep Learning, parte 2](#6-clase-05--deep-learning-parte-2)
- [7. Clase 06 — MLOps](#7-clase-06--mlops)
- [8. Clase 07 — Guía de defensa de papers](#8-clase-07--guía-de-defensa-de-papers)
- [9. Síntesis transversal: ideas que reaparecen](#9-síntesis-transversal-ideas-que-reaparecen)
- [10. Conexión con el Proyecto Integrador (MovieLens 25M)](#10-conexión-con-el-proyecto-integrador-movielens-25m)
- [11. Glosario mínimo](#11-glosario-mínimo)
- [12. Limitaciones de este resumen](#12-limitaciones-de-este-resumen)

---

## 0. Cómo usar este documento

1. **Si necesitas el estado del curso en 5 minutos:** lee la sección 1 y la 9.
2. **Si necesitas preparar una defensa o un informe:** lee la clase correspondiente al tema y la sección 10 (trazabilidad clase → entregable).
3. **Si eres un agente que va a escribir código o texto del proyecto:** las secciones 2–7 dan el vocabulario y las reglas metodológicas que el curso exige; la sección 10 dice dónde se aplican en el repo; la sección 12 dice qué no debes asumir.
4. **Si buscas una práctica concreta** (TabPFN, MLflow, splits por grupo, etc.): están al final de cada clase y la clase 07 las consolida.

Convención: **negrita** = término que el curso usa como estándar; `código` = nombre de archivo, comando o API.

---

## 1. Mapa general del curso

| # | Documento | Páginas | Tema central | Bloques |
|---|---|---|---|---|
| 01 | `01-introduccion-a-machine-learning.pdf` | 84 | Qué es ML, proceso y herramientas | Paradigmas, datos, EDA, generalización, CRISP-DM/CRISP-ML(Q), scikit-learn |
| 02 | `02-aprendizaje-supervisado.pdf` | 107 | Modelos supervisados clásicos y gradient boosting | Regresión lineal/logística, árboles, RF, SVM, XGBoost, LightGBM, CatBoost |
| 03 | `03-aprendizaje-no-supervisado.pdf` | 107 | Agrupamiento, reducción de dimensión, embeddings, AutoML/RAG | K-Means, GMM, DBSCAN, jerárquico, PCA, t-SNE, UMAP, autoencoders, vector DBs |
| 04 | `04-deep-learning-parte-1.pdf` | 167 | Fundamentos de redes neuronales y frameworks | Perceptrón, FFNN, backprop, activaciones, PyTorch vs TF/Keras, entrenamiento |
| 05 | `05-deep-learning-parte-2.pdf` | 139 | Arquitecturas modernas y sus aplicaciones | CNN, RNN/LSTM/GRU, Transformers, transfer learning, GAN, autoencoders, GNN |
| 06 | `06-mlops.pdf` | 177 | Llevar modelos a producción y mantenerlos | Ciclo MLOps, drift, MLflow, CLI/FLAML, Airflow, GenAI/RAG, chatbot |
| 07 | `07-guia-defensa-papers-sis351.pdf` | 22 | Cómo leer, aplicar y defender un paper | 7 preguntas, 5 entregables, rúbrica 100 pts, integridad académica, prácticas |

**Hilo conductor del curso.** `01` instala el marco (problema → datos → modelo → evaluación, con foco en generalización y leakage). `02` y `03` cubren el ML "clásico" en sus dos mitades: predicción y estructura. `04` y `05` suben a Deep Learning, primero el mecanismo (neurona, gradiente, entrenamiento) y después el zoo de arquitecturas. `06` saca todo del notebook: pipelines, registro de modelos, monitoreo, drift y orquestación. `07` cierra con la competencia transversal que se evalúa en todo el curso: **leer un paper, reproducirlo parcialmente, analizarlo críticamente y defenderlo con evidencia**.

**Progresión de la exigencia metodológica.** Cada clase añade una capa al mismo mantra: separar train/val/test → ajustar solo en train → medir con la métrica correcta → declarar costos y limitaciones → versionar y monitorear. El proyecto del curso (MovieLens) es la excusa para recorrer ese camino completo.

---

## 2. Clase 01 — Introducción a Machine Learning

**Archivo:** `docs/01-introduccion-a-machine-learning.pdf` · **84 páginas**

### 2.1 Idea central

ML es **programación con datos**: en vez de escribir reglas, se ajusta un modelo que minimiza un error sobre ejemplos. La clase insiste en que el valor no está en el algoritmo sino en el **proceso**: formular bien, mirar los datos, elegir una métrica, validar sin trampa y comunicar límites.

### 2.2 Subtemas

1. **Definición y alcance.** ML como subcampo de la IA; diferencia entre regla programada y modelo aprendido; ejemplos cotidianos (recomendación, spam, pronóstico).
2. **Contexto histórico.** De los sistemas expertos y el invierno de la IA al aprendizaje estadístico y al Deep Learning; por qué el ciclo se repite (datos + cómputo + algoritmos).
3. **El triángulo Entrada–Transformación–Predicción (E-T-P).** Todo modelo se describe como: qué entra (features), qué se transforma (parámetros/representación) y qué sale (predicción). Sirve para comparar modelos heterogéneos con el mismo vocabulario.
4. **Tipos de datos.** Tabulares (numéricos, categóricos, ordinales), texto, imágenes, audio, series temporales, grafos; implicancias de cada tipo en el preprocesamiento.
5. **Herramientas base.** `pandas` para manipulación (DataFrame, indexado, `groupby`, merge), `matplotlib` para visualización; por qué se empieza por EDA antes de modelar.
6. **Gráficos de diagnóstico.** Histogramas (distribución, asimetría, colas), dispersión (relación entre variables, correlación), boxplots (outliers); qué se busca en cada uno.
7. **Generalización y overfitting.** El modelo debe funcionar en datos no vistos; sobreajuste = memorizar ruido; subajuste = no capturar estructura. Se introduce la necesidad de un conjunto de validación.
8. **CRISP-DM.** Las 6 fases: comprensión del negocio, comprensión de los datos, preparación, modelado, evaluación, despliegue. Se presenta como el estándar de facto para ordenar un proyecto.
9. **CRISP-ML(Q).** Extensión de CRISP-DM con **calidad** explícita: requisitos de calidad de datos y de modelo, monitoreo y mantenimiento; puente hacia MLOps (clase 06).
10. **Paradigmas.** Supervisado (etiquetas), no supervisado (estructura), refuerzo (recompensa); ejemplos y cuándo aplica cada uno.
11. **"Receta" de un algoritmo.** Para cada familia: (a) proceso de decisión, (b) función de costo, (c) regla de actualización de parámetros. Es la plantilla que se reutiliza en las clases 02–05.
12. **Normalización y escalado.** Por qué distancia y gradiente dependen de la escala; `StandardScaler`/min-max; cuándo es obligatorio (SVM, KNN, K-Means, redes).
13. **Partición de datos.** Train/validación/test; proporciones típicas 60–80 / 0–20 / 0–20; el test se toca una vez; en datos temporales el split debe respetar el tiempo.
14. **Semilla.** Fijar `seed` (el curso usa 42 como ejemplo) para que todo proceso aleatorio sea reproducible.
15. **scikit-learn.** Estructura (`fit`/`transform`/`predict`), `Pipeline`, `ColumnTransformer`, `train_test_split`, `GridSearchCV`; limitaciones (no es para Deep Learning a gran escala, no orquesta producción).

### 2.3 Conceptos clave

| Concepto | Definición operativa |
|---|---|
| Feature | Variable de entrada construida a partir de los datos |
| Target | Variable a predecir (continua → regresión; discreta → clasificación) |
| Overfitting | Error bajo en train, alto en datos nuevos |
| Generalización | Capacidad de mantener el desempeño fuera de train |
| Leakage | Información del futuro o del test que contamina el entrenamiento |
| Baseline | Modelo trivial de referencia (media, clase mayoritaria, popularidad) |
| Pipeline | Secuencia reproducible de transformaciones + estimador |

### 2.4 Prácticas / laboratorios

- EDA guiado con `pandas` + `matplotlib` sobre un dataset tabular: histogramas, dispersión, valores faltantes, cardinalidad de categóricas.
- Construcción manual de un split train/val/test y comparación de un modelo trivial contra uno ajustado, para visualizar overfitting.

### 2.5 Vínculo con MovieLens

- El proyecto declara **RMSE como métrica principal** y MAE/NDCG@10/Recall@10 como secundarias: exactamente la discusión de "elegir métrica antes de modelar".
- El **split temporal por usuario 70/15/15** del repo es la aplicación estricta de "el test se toca una vez" y de "respetar el tiempo".
- La **semilla en `config/config.yaml`** y el registro de fuente/fecha/hash (`data/raw/SOURCE.md`) son CRISP-DM/CRISP-ML(Q) llevados al repo.
- La "receta" (decisión/costo/actualización) se reconoce en las fichas de modelos del informe.

### 2.6 Reglas para retener

> Sin baseline no hay mérito. Sin split honesto no hay métrica. Sin EDA no hay features.

---

## 3. Clase 02 — Aprendizaje supervisado

**Archivo:** `docs/02-aprendizaje-supervisado.pdf` · **107 páginas**

### 3.1 Idea central

Un recorrido por los modelos supervisados que se usan en la práctica tabular, con la misma estructura para todos: **qué función aprende, qué costo minimiza, qué hiperparámetros la controlan y cuándo falla**. El mensaje de fondo: los modelos lineales son interpretables pero rígidos; los árboles capturan no linealidad pero sobreajustan; el boosting domina en tablas si se controla la regularización.

### 3.2 Subtemas

1. **Regresión lineal.** Hipótesis `y = Xw + b`; **MSE** como costo; solución por mínimos cuadrados / descenso de gradiente; **R²** como proporción de varianza explicada; supuestos (linealidad, independencia, homocedasticidad) y qué pasa cuando se violan; multicolinealidad; regularización L1/L2 como extensión natural.
2. **Regresión logística.** Salida probabilística con **sigmoide**; **entropía cruzada binaria (BCE)**; umbral de decisión; **matriz de confusión** (TP/FP/FN/TN) y **accuracy**; por qué accuracy engaña con clases desbalanceadas (puente a precision/recall y PR-AUC que reaparecen en 06).
3. **Árboles de decisión.** Divisiones por umbral sobre una variable; **impureza Gini** (y alternativamente entropía); **impureza ponderada** de los hijos para elegir el corte; criterios de parada (`max_depth`, `min_samples_split`, `min_samples_leaf`); poda; interpretabilidad y alta varianza.
4. **Random Forest.** Bagging de árboles + submuestreo de features; hiperparámetros `n_estimators`, `max_features`, `max_depth`, `min_samples_split`, `min_samples_leaf`; reducción de varianza; importancia de variables (y su sesgo hacia variables de alta cardinalidad).
5. **SVM.** **Hiperplano** de separación y **margen máximo**; **vectores de soporte**; **kernel trick** (lineal, polinomial, **RBF**); hiperparámetros **C** (trade-off margen/error) y **gamma** (radio de influencia); **SVR** para regresión; **`StandardScaler` obligatorio**; costo cuadrático y dificultad en datasets grandes.
6. **Tabla comparativa de hiperparámetros por modelo.** El deck cierra el bloque con una tabla que mapea cada modelo a sus hiperparámetros críticos; es material de consulta para tuning.
7. **XGBoost.** Boosting **level-wise**; objetivo regularizado (pérdida + complejidad del árbol); tratamiento **sparsity-aware**; estructura `DMatrix`; hiperparámetros `eta`/`learning_rate`, `max_depth`, `subsample`, `colsample_bytree`, `lambda`/`alpha`, `min_child_weight`; **early stopping** con validación; interpretación con **SHAP**.
8. **LightGBM.** Crecimiento **leaf-wise** (más profundo, más eficiente, más riesgo de overfit); **histogramas** para discretizar features; **GOSS** (muestreo por gradiente) y **EFB** (fusión de features dispersas); soporte **nativo de categóricas**; `num_leaves` como hiperparámetro central; velocidad en datasets grandes.
9. **CatBoost.** **Ordered boosting** para reducir el sesgo de target encoding; **árboles simétricos** (oblivious trees) que regularizan y aceleran inferencia; manejo nativo de categóricas; buenos defaults.
10. **Comparativa de los tres.** Ejes: velocidad, precisión en tablas, manejo de categóricas, sensibilidad a hiperparámetros, facilidad de producción. Conclusión práctica del deck: probar los tres con el mismo protocolo y no asumir un ganador.

### 3.3 Conceptos clave

| Concepto | Idea |
|---|---|
| Bagging | Entrenar muchos modelos en paralelo sobre muestras y promediar (reduce varianza) |
| Boosting | Entrenar modelos secuenciales que corrigen el error del anterior (reduce sesgo) |
| Kernel trick | Calcular similitudes en un espacio de mayor dimensión sin materializarlo |
| Margen | Distancia entre el hiperplano y los puntos más cercanos |
| Impureza | Medida de mezcla de clases en un nodo |
| Early stopping | Detener el entrenamiento cuando la métrica de validación deja de mejorar |
| SHAP | Atribución aditiva de la predicción a cada feature |

### 3.4 Prácticas / laboratorios

- Comparación de regresión lineal, árbol y Random Forest sobre el mismo dataset tabular, con tuning en validación.
- SVM con kernel lineal vs RBF, mostrando el efecto de `C` y `gamma` y la necesidad de escalar.
- Benchmark XGBoost / LightGBM / CatBoost con el mismo split y las mismas features.
- Interpretación de un modelo de boosting con SHAP (qué features empujan la predicción y en qué dirección).

### 3.5 Vínculo con MovieLens

- **Ridge + features** en el repo es la versión regularizada de la regresión lineal de esta clase; **HistGB + features** es el pariente de XGBoost/LightGBM.
- **Item-KNN** (mejor modelo manual, RMSE test 0.8450) pertenece a la familia de vecinos, hermana conceptual de SVM/KNN: todo depende de una noción de distancia, y por eso el repo estandariza features antes de los modelos que la usan.
- La discusión de **clases desbalanceadas / accuracy engañosa** reaparece en el laboratorio RANDHIE de la clase 06 (PR-AUC, umbral ajustado, `class_weight`).
- La tabla de hiperparámetros es la referencia para justificar el grid de `src/run_supervised.py`.

### 3.6 Reglas para retener

> Escala antes de distancias. Valida antes de creer. El boosting gana en tablas, pero solo si lo regularizas y lo detienes a tiempo.

---

## 4. Clase 03 — Aprendizaje no supervisado

**Archivo:** `docs/03-aprendizaje-no-supervisado.pdf` · **107 páginas**

### 4.1 Idea central

Sin etiquetas, el objetivo cambia: **describir estructura**. La clase cubre agrupamiento (particional, probabilístico, basado en densidad, jerárquico), reducción de dimensionalidad (lineal y no lineal), autoencoders como reducción aprendida, y el salto a **embeddings** como representación útil para búsqueda y RAG. La advertencia transversal: un cluster no es una categoría real hasta que se interpreta con evidencia externa.

### 4.2 Subtemas

1. **K-Means.** Centroides, asignación alternada, **WCSS/inercia**; elección de `k` por **método del codo** y por **coeficiente de silueta**; supuestos (clusters esféricos, tamaño similar); inicialización (`k-means++`), sensibilidad a escala y outliers.
2. **GMM (Gaussian Mixture Models).** **Soft clustering**: cada punto recibe probabilidad de pertenecer a cada componente; **EM** (expectación–maximización); `covariance_type` (full, tied, diag, spherical); selección por **BIC/AIC**; ventaja sobre K-Means cuando los clusters se solapan o tienen distinta forma.
3. **DBSCAN.** Clusters por densidad; tipos de punto **core / border / noise**; hiperparámetros **eps** y **MinPts**; detecta formas arbitrarias y marca **ruido con etiqueta -1**; falla con densidades muy distintas.
4. **Agrupamiento jerárquico.** **Dendrograma**; criterios de enlace **Ward / average / complete**; complejidad **O(n³)** (limitante en datasets grandes); lectura del corte; **BIRCH** como alternativa escalable.
5. **Matrices de decisión.** Tablas que comparan los métodos por forma de cluster, escalabilidad, necesidad de `k`, robustez a ruido y interpretabilidad. Herramienta de justificación, no de receta.
6. **Laboratorio Online Retail.** Transacciones de retail: transformación **`log1p`** para asimetría, **`RobustScaler`** para outliers, **`ColumnTransformer`** para tratar columnas numéricas y categóricas; comparación de K-Means/DBSCAN/jerárquico/GMM; silueta alta en el espacio reducido (≈0.79 según el deck) y **GMM con `k=12` con silueta negativa (≈-0.06)**, usado como ejemplo de que más clusters no es mejor.
7. **PCA.** Proyección lineal a componentes ortogonales que maximizan varianza; se implementa vía **SVD**; **varianza explicada** y acumulada; en el caso del deck, ~13 componentes bastan para ≈85% de varianza; límites: solo captura estructura lineal, componentes no son features originales.
8. **t-SNE.** Reducción no lineal para visualización; minimiza **divergencia KL** entre distribuciones de vecindad; **perplejidad** como hiperparámetro; **no tiene `transform()`** (no proyecta puntos nuevos) y las distancias globales no son interpretables.
9. **UMAP.** Aproxima la variedad con un grafo de vecinos y optimiza **cross-entropy** con **SGD**; hiperparámetros `n_neighbors` y `min_dist`; más rápido que t-SNE y preserva mejor estructura global, pero sigue siendo principalmente visualización.
10. **Autoencoders como reducción.** **Cuello de botella** que fuerza una representación comprimida; diferencia con PCA (no lineal, aprendida); usos: denoising, detección de anomalías, preentrenamiento.
11. **Laboratorio Bank Marketing.** Dataset tabular de ~47 dimensiones; comparación de **PCA / UMAP / autoencoder** como representación previa a un clasificador; métricas **F1 y PR-AUC**; resultado del deck: PCA casi iguala al baseline, UMAP empeora; conclusión: la reducción de dimensión no mejora automáticamente la predicción.
12. **Embeddings.** Representaciones densas con similitud semántica (**similitud coseno**); comparación **dense vs sparse vs híbrido**; bases de datos vectoriales; uso en búsqueda semántica.
13. **AutoML no supervisado / herramientas.** AutoGluon, H2O, PyCaret como forma de explorar rápido con protocolo controlado.
14. **RAG (introducción).** Recuperar fragmentos por embedding y pasarlos a un LLM; el embedding es el puente entre el clustering y la IA generativa (se retoma en 06).
15. **Laboratorio SentenceTransformers + H2O AutoML.** 300 frases codificadas con `all-MiniLM-L6-v2` (384 dimensiones); agrupamiento/exploración sobre esos vectores; **H2O AutoML** con **Stacked Ensemble** y métrica `mean_per_class_error`; advertencia explícita de **leakage al hacer fine-tuning antes del split**.

### 4.3 Conceptos clave

| Concepto | Idea |
|---|---|
| Inercia / WCSS | Suma de distancias al cuadrado de cada punto a su centroide |
| Silueta | Cohesión vs separación por punto; rango [-1, 1] |
| EM | Alterna asignación probabilística y actualización de parámetros |
| Ruido (-1) | Punto que DBSCAN no asigna a ningún cluster |
| Varianza explicada | Fracción de información conservada por cada componente |
| Cuello de botella | Capa estrecha que obliga a comprimir la información |
| Embedding | Vector denso que codifica similitud semántica |

### 4.4 Prácticas / laboratorios

| Lab | Dataset | Qué se hace | Resultado que el deck destaca |
|---|---|---|---|
| Online Retail | Transacciones retail | `log1p` + `RobustScaler` + `ColumnTransformer`; K-Means, GMM, DBSCAN, jerárquico | Silueta alta en representación reducida; GMM `k=12` con silueta negativa |
| Bank Marketing | Tabular ~47D | PCA vs UMAP vs autoencoder + clasificador; F1/PR-AUC | PCA ≈ baseline; UMAP peor |
| SentenceTransformers + H2O | 300 frases | Embeddings 384D + AutoML (Stacked Ensemble) | Pipeline de embeddings end-to-end y alerta de leakage |

### 4.5 Vínculo con MovieLens

- El repo hace **PCA sobre el genoma de tags + K-Means con `k=7`** (silueta 0.107, PCA 0.662, ARI 0.838): es literalmente el flujo de esta clase, con selección de `k` justificada y **perfiles interpretados** (tags, géneros, rating medio, año, popularidad).
- La regla "un cluster no es una categoría real sin evidencia" se cumple en `notebooks/03_clustering.ipynb` y en el cruce de clusters con el error (`error_by_cluster.png`).
- **Limitación declarada del proyecto** que conecta con esta clase: el clustering cubre 10 158 películas del subconjunto, pero solo el **22.1% del dataset completo**; la cola larga sin genoma queda fuera.
- La advertencia de **leakage en fine-tuning/embedding antes del split** es la misma que sostiene `tests/test_leakage.py`.

### 4.6 Reglas para retener

> El clustering se interpreta o no se reporta. La reducción de dimensión se valida contra un baseline, no se asume útil. La silueta negativa es información, no un fracaso que se esconde.

---

## 5. Clase 04 — Deep Learning, parte 1

**Archivo:** `docs/04-deep-learning-parte-1.pdf` · **167 páginas**

### 5.1 Idea central

Una red neuronal es una **composición de transformaciones lineales y no lineales** cuyos parámetros se ajustan por gradiente. La clase construye esa idea desde la neurona biológica hasta el entrenamiento moderno, y después baja a la práctica con Keras: qué se mira en una curva de pérdida, por qué el accuracy no basta, y cómo se eligen épocas, batch, optimizador y regularización.

### 5.2 Subtemas

1. **De la neurona al perceptrón.** Dendritas/sinapsis como entradas y pesos; suma ponderada + **umbral**; salida binaria; limitación del perceptrón (no resuelve XOR).
2. **Funciones de activación.** **Step** (histórica, no diferenciable), **sigmoide** (probabilística, saturante), **tanh**, **ReLU** (estándar moderno), **softmax** (salida multiclase); efecto en el gradiente y en el aprendizaje.
3. **Arquitectura.** Capas de **entrada / ocultas / salida**; **FFNN** (feed-forward); número de neuronas y capas como capacidad del modelo.
4. **Forward pass.** Cálculo capa a capa hasta la predicción; interpretación geométrica (fronteras cada vez más complejas).
5. **Backpropagation y gradiente.** Regla de la cadena; cálculo del error por capa; descenso de gradiente; intuición de por qué las redes profundas necesitan buenos gradientes.
6. **Salidas según tarea.** Regresión → neurona lineal + MSE/MAE; clasificación binaria → sigmoide + BCE; multiclase → softmax + entropía cruzada categórica.
7. **PyTorch vs TensorFlow.** **Define-by-run** (PyTorch, depuración con Python) vs **grafo estático** (TF histórico, optimización agresiva); `torch.compile` / XLA; **TF Serving / TorchServe** para servir; **TFLite / ExecuTorch** para móvil; **Keras 3 multi-backend**; **ONNX** para interoperar; **matriz de decisión** según equipo, ecosistema y despliegue.
8. **Laboratorio de regresión con Keras.** Una neurona para predecir un valor continuo: **MSE 1.22 → 0.07** al añadir una capa ancha; versión profunda llega a **0.14** y muestra **overfitting** (train mejora, validación no). Lección: capacidad y regularización se ajustan mirando validación.
9. **Laboratorio MNIST.** `Flatten` a 784, `Dense(128, ReLU)`, `Dense(10, softmax)`, `sparse_categorical_crossentropy`, normalización `/255`; resultado del deck: **98.65% train / 97.6% test**.
10. **Laboratorio Fashion-MNIST.** Misma arquitectura, **88.14%**: la caída de desempeño motiva el paso a **CNN** (clase 05).
11. **Entrenamiento en la práctica.** **Épocas y batches**; **loss vs accuracy** (la loss guía, el accuracy informa); curvas de aprendizaje; **dropout**, **early stopping**, **tasa de aprendizaje**; optimizadores **SGD, momentum, Adam, RMSprop** y cuándo cada uno.
12. **Zoo de arquitecturas (panorama).** FFNN, RBF, **CNN**, **RNN/LSTM/GRU**, **AE/VAE**, **GAN**, **Transformers**, **transfer learning**; qué tipo de estructura de datos motiva cada una.
13. **Caso integrador.** Un coche con Arduino y una red **2-3-2 con tanh** que aprende a girar tras **15 000 iteraciones**: ejemplo de que el bucle datos→error→actualización funciona incluso en hardware mínimo.

### 5.3 Conceptos clave

| Concepto | Idea |
|---|---|
| Perceptrón | Suma ponderada + umbral + activación |
| Forward pass | Propagación de la entrada hasta la salida |
| Backprop | Cálculo del gradiente del error respecto a cada peso |
| ReLU | `max(0, x)`; gradiente simple, mitiga el desvanecimiento |
| Softmax | Convierte logits en distribución de probabilidad |
| Batch | Subconjunto de datos usado en una actualización |
| Época | Una pasada completa por el conjunto de entrenamiento |
| Overfitting en DL | Train loss baja, val loss sube; se combate con dropout/early stopping/menos capacidad |

### 5.4 Prácticas / laboratorios

- Regresión con una neurona → comparación de arquitecturas (angosta, ancha, profunda) y diagnóstico de overfitting.
- MNIST: pipeline completo (normalizar, compilar, entrenar, evaluar) y lectura de curvas.
- Fashion-MNIST: mismo pipeline, desempeño menor, discusión de por qué la convolución ayuda.
- Comparación conceptual PyTorch vs TensorFlow/Keras con criterios de despliegue.

### 5.5 Vínculo con MovieLens

- El proyecto **no entrena redes profundas** (decisión de alcance y costo), pero la clase 04 explica por qué: el costo de ajuste y la necesidad de datos/validación no encajan con el presupuesto de la Parte I. El informe puede justificar esa exclusión citando esta lógica.
- **Funk SVD** del repo es un modelo de factores latentes, primo conceptual de un autoencoder de ratings (entrada dispersa → representación densa → reconstrucción). La comparación ayuda a explicar por qué SVD funciona bien en recomendación.
- La disciplina **loss vs métrica** y **curvas de validación** es la misma que se aplica al tuning de `run_supervised.py`.

### 5.6 Reglas para retener

> La red no "entiende": minimiza. Si la validación no mejora, para. La arquitectura se elige por la estructura del dato, no por moda.

---

## 6. Clase 05 — Deep Learning, parte 2

**Archivo:** `docs/05-deep-learning-parte-2.pdf` · **139 páginas**

### 6.1 Idea central

Cada familia de arquitecturas impone un **sesgo inductivo** sobre el tipo de dato: la convolución asume localidad y traslación (imágenes), la recurrencia asume orden (secuencias), la atención asume que cualquier elemento puede relacionarse con cualquier otro (texto, multimodal). La clase recorre ese mapa y termina en los modelos generativos y en grafos.

### 6.2 Subtemas

1. **MLP/FFNN: repaso e historia.** **McCulloch–Pitts (1943)**, **Rosenblatt (1957)**, invierno de la IA por **XOR (1969)**, resurgimiento con **backprop**; no-linealidad como condición para resolver problemas no separables.
2. **Forward/backprop/gradiente (repaso operativo).** Cómo se encadena el cálculo y por qué importa la inicialización y la normalización.
3. **Aplicaciones tabulares.** Churn, **LTV**, scoring de crédito; cuándo un MLP compite con boosting y cuándo no (datos pequeños/heterogéneos suelen favorecer árboles).
4. **Infraestructura de entrenamiento.** GPU/TPU, batches grandes, mixed precision, costo energético; el entrenamiento como problema de ingeniería.
5. **CNN.** Imagen como píxeles; **jerarquía de features** (bordes → texturas → partes → objetos); **convolución** (kernel, stride, padding), **pooling**, mapas de activación; **transfer learning / fine-tuning**; arquitecturas **ResNet-50**, **YOLO** (detección), **MobileNet** (eficiencia), **U-Net** (segmentación); **ViT** como tendencia.
6. **Casos CNN del deck.** COVID en radiografías con **97.75%**; malware visualizado como imagen con **95%**; advertencia implícita: accuracy alta no equivale a validez clínica/operativa (dataset, leakage, generalización).
7. **RNN.** **Tokenización** y **BoW** como representaciones; **estado oculto**; **gradiente que se desvanece**; **LSTM** con **estado de celda** y **3 compuertas** (olvido, entrada, salida); **GRU** como versión simplificada; usos en PLN, **APT**/series temporales y detección de secuencias.
8. **Transformers.** **"Attention Is All You Need" (2017)**; **self-attention**; **multi-head**; **positional encoding**; **encoder (BERT)** vs **decoder (GPT)**; matriz comparativa **CNN / RNN / Transformer** (paralelismo, alcance, costo); **LLMs**; **ViT**; **autosupervisión**; costo **O(n²)** en la longitud de secuencia; multimodalidad.
9. **Transfer learning con Hugging Face Hub.** Reutilizar pesos preentrenados, congelar y reemplazar la cabeza; cuándo hacer fine-tuning completo y cuándo no.
10. **GANs.** Juego **minimax** generador/discriminador; **equilibrio de Nash**; **mode collapse**; usos y riesgos (**deepfakes**, **malware sintético**); caso **Insilico Medicine** (18 meses, USD 2.6M) como ejemplo de descubrimiento de fármacos asistido por generación.
11. **Autoencoders.** Encoder → **cuello de botella** → decoder; **DAE** (denoising); detección de anomalías por **error de reconstrucción**; variantes **CAE, LSTM-AE, VAE, SAE**; riesgos (reconstruir anomalías, fuga de información).
12. **GNNs.** Datos en **grafos**; **matriz de adyacencia**; tareas **node/link/graph classification**; **message passing**; **invarianza a permutación**; **GCN, GAT, MPNN**; **oversmoothing**; aplicaciones en farmacéutica, ciberseguridad, recomendación; **grafos heterogéneos**.

### 6.3 Conceptos clave

| Concepto | Idea |
|---|---|
| Kernel / filtro | Detector local de patrones que se desliza sobre la entrada |
| Stride / padding | Controlan el muestreo y el tamaño de salida de la convolución |
| Estado oculto | Memoria comprimida de la secuencia vista hasta el momento |
| Compuerta | Mecanismo que decide cuánto recordar/olvidar/escribir |
| Self-attention | Cada token pondera a todos los demás para construir su representación |
| Positional encoding | Inyecta orden en un modelo que, por sí solo, es invariante a permutación |
| Mode collapse | El generador produce poca variedad y engaña al discriminador |
| Message passing | Cada nodo actualiza su estado agregando información de sus vecinos |

### 6.4 Prácticas / laboratorios

- CNN con transfer learning sobre un dataset de imágenes pequeño (congelar base, entrenar cabeza).
- Clasificación de secuencias con LSTM/GRU vs un baseline BoW.
- Fine-tuning de un Transformer pequeño con Hugging Face (clasificación o fill-mask).
- Autoencoder para detección de anomalías (error de reconstrucción como score).
- Ejercicio conceptual de GNN: definir nodos/aristas y la tarea antes de elegir arquitectura.

### 6.5 Vínculo con MovieLens

- La **recomendación** aparece explícitamente como aplicación de GNNs (usuarios–películas como grafo bipartito). El repo no llega a GNN, pero el marco sirve para discutir trabajo futuro: modelar usuario–ítem–tag como grafo heterogéneo.
- **Item-KNN** es un método de vecindad puro; un GNN sería su generalización aprendida. Buena línea de "limitaciones y trabajo futuro" del informe.
- Los **embeddings de tags** usados en clustering son el mismo objeto que alimenta un Transformer; la clase conecta ambos mundos.
- La advertencia de los casos CNN (accuracy alta con validez dudosa) es aplicable a cualquier métrica del proyecto: **el número no es la conclusión**.

### 6.6 Reglas para retener

> La arquitectura correcta es la que respeta la geometría del dato. El transfer learning es el default razonable en visión y texto. Toda métrica alta exige preguntar por el dataset.

---

## 7. Clase 06 — MLOps

**Archivo:** `docs/06-mlops.pdf` · **177 páginas**

### 7.1 Idea central

Un modelo no termina cuando alcanza buen RMSE: empieza ahí. MLOps es el conjunto de prácticas que hacen que un modelo sea **reproducible, desplegable, observable y mantenible** cuando los datos cambian. El deck insiste en la **"ilusión del modelo estático"**: el mundo deriva, y sin monitoreo el modelo se degrada en silencio.

### 7.2 Subtemas

#### 7.2.1 Fundamentos

1. **Ilusión del modelo estático.** Un modelo entrenado una vez y nunca actualizado pierde validez; el rendimiento en producción no es el del notebook.
2. **Bucle CI/CD/CM/CT.** Integración continua, entrega continua, **entrenamiento continuo** y **pruebas continuas**; el pipeline como **artefacto inmutable** versionado.
3. **Ventanas de entrenamiento.** **Expanding window** (todo el histórico) vs **sliding window** (solo lo reciente); trade-off entre estabilidad y adaptación.
4. **CML (Continuous Machine Learning).** Reportes automáticos de métricas/figuras en cada PR; el modelo se revisa como código.
5. **ML Test Score.** Checklist de pruebas de datos, modelo, infraestructura y monitoreo; madurez medible, no aspiracional.
6. **Inner loop / outer loop.** Experimentación (notebook, features, tuning) vs operación (despliegue, monitoreo, reentrenamiento); herramientas distintas para cada uno.
7. **Madurez.** Niveles **0–2 de Google** (manual → automatizado → CI/CD completo) y hoja de ruta **1–3**; qué se exige en cada nivel.
8. **Reproducibilidad.** **DVC** para datos y artefactos, **Git** para código, **Docker** para entorno; el trío mínimo.
9. **Model Registry.** Catálogo versionado de modelos; patrón **champion/challenger**; metadata (métricas, datos, firma).
10. **Estrategias de despliegue.** **Shadow** (predice sin afectar), **canary** (porcentaje de tráfico), **blue-green** (cambio atómico con rollback).
11. **Model decay y drift.** **Data drift** (cambia la distribución de X), **concept drift** (cambia la relación X→y), **prior drift** (cambia la prevalencia de clases); **KS**, **KL** y **PSI** con umbrales típicos **0.1 / 0.2** para disparar alertas.
12. **Reentrenamiento.** Triggers por calendario, por volumen de datos nuevos, por drift o por caída de métrica; quién aprueba y cómo se valida antes de promover.
13. **Edge y despliegue móvil.** **TFLite**, **ONNX**, actualizaciones **OTA**, restricciones de latencia/memoria/energía.
14. **Tooling.** **DVC**, **lakeFS**, **GitHub Actions**, **CML**, **Kubeflow**, **MLflow**, **W&B**, **FastAPI**, **Evidently**, **Prometheus**; qué problema resuelve cada uno.

#### 7.2.2 MLflow (laboratorios 1–2)

15. **Cuatro componentes.** **Tracking** (runs, parámetros, métricas, artefactos), **Projects** (empaquetado reproducible), **Models** (formato de serialización con firma), **Registry** (versiones, stages, aliases).
16. **Lab 1 — Cáncer de mama.** Backend **SQLite**; `Pipeline` de scikit-learn; `GridSearchCV`; logging de parámetros/métricas; **`signature`** del modelo; **matriz de confusión como artefacto**; carga del modelo registrado con `models:/.../1`.
17. **Lab 2 — CLI con FLAML y Wine.** Comando con stages `--check-env`, `--stage data|baseline|automl|threshold|compare|infer`; **child runs** por etapa; umbral **0.3** con restricción **recall ≥ 0.80**; resultado: **AutoML no supera al baseline** (lección: AutoML no es magia); aviso **pickle vs skops** (seguridad al deserializar).
18. **Lab 3 — RANDHIE.** Excluir **`mdvis`** por **leakage** (es consecuencia del tratamiento, no causa); target `tuvo_visita_medica`; **`class_weight='balanced'`**; métrica **PR-AUC** por desbalance; selección de **umbral óptimo**; **matriz de decisión** comparando FLAML (0.82) con RF/ET/LR.

#### 7.2.3 Orquestación con Airflow

19. **Apache Airflow 3.** **DAG**, **operator / sensor / task**; arquitectura **scheduler, DAG processor, metadata DB, API/webserver, workers, triggerer**.
20. **TaskFlow.** Decoradores `@dag` y `@task`; paso de datos con **XComs** (solo metadatos, no dataframes grandes).
21. **Airflow vs Dagster.** Comparación de modelos de orquestación (tasks vs assets), **asset partitioning**, soporte **HITL** (human-in-the-loop), **Edge Executor**.
22. **ETL vs ELT.** Dónde ocurre la transformación y por qué importa para el versionado.
23. **Reglas de oro.** **Encapsulamiento** (cada tarea hace una cosa), **idempotencia** (reejecutar no duplica efectos), **separar cómputo** del orquestador, **modularidad**.
24. **Troubleshooting.** `--tail=200` para logs; el archivo `simple_auth_manager_passwords.json.generated` y los problemas de autenticación inicial.
25. **Caso RAG multiagente.** **Kafka** para eventos, **Weaviate** como base vectorial, orquestación de agentes; ejemplo de pipeline moderno fuera del ML tabular.

#### 7.2.4 IA generativa aplicada

26. **Del Transformer al LLM.** Repaso de atención, tokenización, preentrenamiento, instrucciones; **MCP** como protocolo de herramientas.
27. **Fine-tuning vs RAG vs prompting.** Cuándo cada uno; costo y actualización del conocimiento.
28. **Vibe coding vs vibe engineering.** Generar código rápido vs diseñar sistemas verificables; el deck toma partido por lo segundo.
29. **RAG por niveles (1–6).** De "pegar texto en el prompt" a recuperación híbrida con reranking y evaluación; qué se gana en cada nivel.
30. **Laboratorio RAG.** **Streamlit** (UI) + **FastAPI** (servicio) + **Chroma** (vector store) + **Redis** (caché) + **Gemini** (LLM) + **Tesseract** (OCR); **chunking con metadatos**; matriz **OCR local vs Azure** (costo/calidad/privacidad).
31. **Bases vectoriales.** Índices **HNSW** e **IVF**; productos **Pinecone, Qdrant, Milvus, pgvector, Weaviate**; **TCO** y **crossover 60M–100M consultas** donde una solución gestionada deja de ser más cara.
32. **Chatbot de Telegram.** **BotFather**, token, webhook; ejemplo mínimo de producto real.

### 7.3 Conceptos clave

| Concepto | Definición operativa |
|---|---|
| Pipeline inmutable | Cada ejecución produce un artefacto identificable y reconstruible |
| Champion/challenger | Modelo en producción vs candidato evaluado en paralelo |
| Canary | Exposición gradual de tráfico al modelo nuevo |
| PSI | Índice de estabilidad poblacional; >0.2 suele indicar drift relevante |
| Model decay | Pérdida de desempeño por cambio del entorno |
| Child run | Run anidado que registra una etapa del pipeline |
| Firma (signature) | Esquema de entrada/salida que valida el uso del modelo |
| Idempotencia | Reejecutar una tarea produce el mismo estado, no duplica efectos |

### 7.4 Prácticas / laboratorios

| Lab | Herramienta | Qué demuestra |
|---|---|---|
| 1 | MLflow + scikit-learn | Tracking, registry, artefactos, carga por `models:/.../1` |
| 2 | CLI + FLAML + MLflow | Pipeline por stages, child runs, umbral con restricción de recall, AutoML vs baseline |
| 3 | MLflow + FLAML (RANDHIE) | Leakage (`mdvis`), desbalance, PR-AUC, umbral óptimo, matriz de decisión |
| RAG | Streamlit/FastAPI/Chroma/Redis/Gemini/Tesseract | Pipeline generativo con recuperación y metadatos |
| Airflow | DAGs/TaskFlow | Orquestación, idempotencia, XComs, troubleshooting |

### 7.5 Vínculo con MovieLens

- El repo ya implementa la parte "inner loop" de MLOps: **pipeline de 9 pasos**, `requirements.txt` con versiones fijadas, `reports/results/reproducibility.md` y `tests/test_leakage.py`. Es exactamente el nivel 0–1 de madurez que describe el deck.
- Lo que **falta** para subir de nivel (y el informe puede declararlo como trabajo futuro): **model registry**, **monitoreo de drift** (ratings y popularidad cambian con el tiempo: caso ideal para PSI/KS), **reentrenamiento programado** y **despliegue con canary**.
- El **split temporal por usuario** es la versión correcta de "sliding window" para recomendación: entrenar con pasado, evaluar con futuro.
- El **Lab 3 (RANDHIE)** es el mejor espejo metodológico del proyecto: excluir variables que son consecuencia del target, elegir métrica por desbalance y fijar umbral con una restricción de negocio.

### 7.6 Reglas para retener

> Un modelo sin monitoreo es una hipótesis. El drift es silencioso. Si no puedes reconstruir la corrida, no tienes resultado.

---

## 8. Clase 07 — Guía de defensa de papers

**Archivo:** `docs/07-guia-defensa-papers-sis351.pdf` · **22 páginas**

### 8.1 Idea central

La evaluación final del curso no es "repetir un paper": es **investigar, comprender, aplicar y defender**. El deck fija el contrato: 7 preguntas obligatorias, 5 entregables, una rúbrica de 100 puntos y reglas de integridad académica. Todo lo anterior (01–06) es el material con el que se responde.

### 8.2 Subtemas

1. **Las 7 preguntas obligatorias.** Qué problema resuelve el paper, qué propone, cómo lo evalúa, qué baseline usa, cuáles son sus límites, qué replicaste y qué concluyes. (El deck las enumera; la defensa se estructura sobre ellas.)
2. **Los 5 entregables.**
   - Informe de **4–6 páginas**.
   - **8–12 diapositivas**.
   - **Evidencia práctica** (código/notebook reproducible).
   - **README** con instrucciones.
   - **Defensa oral de 15–20 minutos**.
3. **Estructura del informe.** Problema y motivación → estado del arte → método → experimentos → resultados → análisis crítico → límites y trabajo futuro → referencias.
4. **Guion de la defensa (minutos).** **2 / 4 / 3 / 4 / 3 / 2** (contexto, método, experimentos, resultados, crítica, cierre); ritmo total ≈18 min, dentro de la ventana de 15–20.
5. **Rúbrica (100 pts).** **Comprensión 25**, **fundamentos y vínculo 20**, **análisis crítico 20**, **práctica 20**, **comunicación 15**. Implicación: saber explicar vale tanto como ejecutar; la crítica vale tanto como el resultado.
6. **Integridad académica.** Citar todo; **evitar leakage**; **declarar uso de IA**; mantener **trazabilidad**; **separar lo publicado de lo propio** (qué hizo el paper y qué hiciste tú).
7. **Prácticas asignadas por grupo** (ver 8.3).
8. **Bibliografía extra.** **MobileNetV4** (ECCV 2024, arXiv 2404.10518); dos revisiones de **MLOps** (arXiv 2406.09737 y una guía escrita).

### 8.3 Prácticas por grupo (según las diapositivas del deck)

| Práctica | Dataset | Qué se compara / mide |
|---|---|---|
| TabPFN vs Random Forest | Breast Cancer | Accuracy y **F1 macro**; dos matrices de confusión |
| ML clásico vs DL tabular | California Housing | **Ridge, RF, HistGB, MLP**; MAE, RMSE, R² |
| PCA/UMAP/KMeans + autoencoder | Wine | **Silueta por representación**; autoencoder conceptual |
| Splits por grupo | Dataset sintético | RF con **split aleatorio vs split por grupo**; F1 macro (leakage por grupo) |
| Transfer learning | CIFAR-10 (3 clases) | **MobileNetV2 congelado + cabeza nueva** |
| Fill-mask | 6 oraciones | **ModernBERT** |
| MLOps mínimo | Iris | **MLflow**: 2 runs, recarga del modelo, monitoreo |

> **Nota de fidelidad:** los encabezados de práctica y la diapositiva de conexión curricular del deck asignan números de grupo de forma inconsistente. Describe las prácticas **por contenido**, no por número de grupo, o señala la inconsistencia al citarlas.

### 8.4 Vínculo con MovieLens y con la Parte I

- La rúbrica de 07 es el espejo de la rúbrica EC2: **comprensión del problema, fundamentos, análisis crítico, práctica reproducible y comunicación**. El repo ya cubre los cuatro primeros; la defensa oral es lo que queda por preparar.
- El requisito "**separar lo publicado de lo propio**" obliga a que el informe distinga con claridad qué es MovieLens (dataset público), qué es metodología estándar (CRISP-DM, Item-KNN, SVD) y qué es aporte del grupo (subconjunto, features OOF, comparación FLAML, análisis por segmentos).
- El requisito "**declarar IA**" ya está cumplido en `README.md` ("Apoyos declarados") y en el informe.
- **Evitar leakage** es el criterio que el repo audita con `tests/test_leakage.py` (5/5) y documenta en `reports/decisiones.md`.
- La práctica de **splits por grupo** es directamente análoga al **split por usuario** del proyecto: si un usuario aparece en train y test, el modelo lo memoriza. El repo lo evita por diseño (usuarios de val/test contenidos en train, sin usuarios fríos).

### 8.5 Reglas para retener

> Defiende lo que hiciste, no lo que leíste. Declara lo que no pudiste hacer. Un límite bien explicado vale más que una métrica inflada.

---

## 9. Síntesis transversal: ideas que reaparecen

Estas ideas aparecen en varias clases y son el núcleo de lo que el curso evalúa:

| Idea | Dónde aparece | Formulación operativa |
|---|---|---|
| **Leakage** | 01, 03, 06, 07 | Toda estadística se ajusta en train; el test se lee una vez; las variables que son consecuencia del target se excluyen |
| **Generalización** | 01, 02, 04 | El objetivo es el desempeño fuera de train; validación y early stopping son el mecanismo |
| **Baseline primero** | 01, 02, 03, 06 | Sin referencia trivial no se puede afirmar que un modelo aporta |
| **Métrica alineada al problema** | 01, 02, 06 | Accuracy engaña con desbalance; RMSE no captura ranking; se declaran métricas secundarias |
| **Costo** | 02, 03, 04, 06 | Tiempo, memoria, cómputo y dinero son parte del resultado, no una nota al pie |
| **Interpretación** | 02, 03, 05 | SHAP, perfiles de cluster, atención: un resultado sin lectura no es un hallazgo |
| **Reproducibilidad** | 01, 06, 07 | Semilla, versiones fijadas, pipeline, registro de fuente |
| **Drift y mantenimiento** | 01 (CRISP-ML(Q)), 06 | El modelo envejece; monitorear y reentrenar es parte del ciclo |
| **Declaración de IA** | 07 (y práctica del repo) | Se declara el uso y se revisa el código generado |

**Progresión conceptual en una frase por clase:**

1. `01` — *Qué es aprender y cómo no engañarse.*
2. `02` — *Los modelos que resuelven tablas.*
3. `03` — *La estructura que no tiene etiqueta.*
4. `04` — *Cómo una red aprende.*
5. `05` — *Qué arquitectura para qué dato.*
6. `06` — *Cómo sobrevive un modelo en producción.*
7. `07` — *Cómo se defiende todo lo anterior.*

---

## 10. Conexión con el Proyecto Integrador (MovieLens 25M)

### 10.1 El proyecto en una página

- **Curso:** SIS-351 · Proyecto Integrador Parte I (EC2) · Grupo 4.
- **Datos:** MovieLens 25M (GroupLens), registrado con URL, fecha y SHA256 en `data/raw/SOURCE.md`.
- **Subconjunto:** 15 000 usuarios, **2 291 670 ratings**, sparsity **0.98496**; filtros documentados en `data/processed/subset_report.json`.
- **Partición:** **temporal por usuario 70/15/15**; val/test sin usuarios fríos (`split_report.json`).
- **Formulación:** regresión de rating (**RMSE principal**, MAE secundaria) + evaluación top-K (**NDCG@10, Recall@10**) sobre la misma partición.
- **Modelos:** baselines (media global, popularidad, media por película, baseline de sesgos) + **Item-KNN, Funk SVD, Ridge + features, HistGB + features**; tuning solo en validación.
- **Mejor modelo manual:** **Item-KNN (k=50, shrink=50), RMSE test 0.8450**.
- **Clustering:** **PCA + KMeans k=7** (silueta 0.107, PCA 0.662, ARI 0.838), perfiles interpretados y cruce con error.
- **AutoML:** **FLAML 2.7.0**, 600 s, mismo protocolo; eligió `lgbm` (val RMSE 0.8477); no superó al mejor manual.
- **Anti-leakage:** `tests/test_leakage.py` **5/5**; test leído solo por `final_eval.py` y `error_analysis.py`; features OOF en train.
- **Reproducibilidad:** `requirements.txt` con versiones exactas; corrida limpia reproduce todo salvo variación de hilos en FLAML (Δ RMSE test ≈ `9.15e-04`).
- **Entregables:** `informe.docx` (8–12 p), tres notebooks, `model_selection.md`, `automl_report.md`, `reproducibility.md`, `checklist.md`, figuras y CSVs.

### 10.2 Trazabilidad clase → entregable

| Clase | Qué aporta al proyecto | Dónde se ve en el repo |
|---|---|---|
| **01** | Marco CRISP-DM, métrica principal, split, semilla, EDA, baseline | `README.md`, `config/config.yaml`, `src/eda.py`, `reports/01_problema.md` |
| **02** | Modelos supervisados, tuning, boosting | `src/run_supervised.py`, `reports/results/model_selection.md`, informe §4 |
| **03** | PCA + K-Means, interpretación de clusters, embeddings | `src/run_clustering.py`, `reports/results/cluster_*.csv`, `notebooks/03_clustering.ipynb` |
| **04** | Justificación de alcance (por qué no DL), factores latentes | Informe (limitaciones y trabajo futuro), discusión de Funk SVD |
| **05** | Recomendación como grafo, embeddings, transfer learning | Informe (trabajo futuro), discusión de GNN/Item-KNN |
| **06** | Pipeline reproducible, registry, drift, reentrenamiento | `README.md`, `reports/results/reproducibility.md`, `reports/checklist.md`; pendientes declarados |
| **07** | Estructura del informe, rúbrica, defensa, integridad | `informe.docx`, declaración de IA, `tests/test_leakage.py` |

### 10.3 Estado actual (según `reports/checklist.md`)

Todos los requisitos obligatorios están **cumplidos**; la reproducibilidad está **cumplida con salvedad** (variación de FLAML por hilos, sin cambio de conclusiones). Pendientes **opcionales**:

1. **Segunda semilla en AutoML** (~10 min): mide variación por semilla; no es obligatorio.
2. **Cold start real:** no hay usuarios fríos y solo **0.0368%** de ratings de test son de películas frías; el split no permite validar robustez real.
3. **Cobertura del genoma:** el clustering cubre 10 158 películas del subconjunto (100% de este) pero solo el **22.1% del dataset completo**; la cola larga sin genoma queda fuera de los perfiles.

### 10.4 Brechas y próximos pasos sugeridos

| Brecha | Clase que la enmarca | Acción concreta |
|---|---|---|
| Sin monitoreo de drift | 06 | Definir PSI/KS sobre distribución de ratings y popularidad; documentar umbrales 0.1/0.2 |
| Sin model registry | 06 | Registrar artefactos de `models/` con métricas y firma (MLflow local) |
| Sin reentrenamiento programado | 06 | Esbozar DAG (Airflow) con ventana deslizante y validación previa a promover |
| Sin GNN ni DL | 04, 05 | Declarar como trabajo futuro con justificación de costo/beneficio |
| Defensa oral pendiente | 07 | Guion 2/4/3/4/3/2 min; ensayar con la rúbrica 25/20/20/20/15 |
| Prácticas de 07 no ejecutadas | 07 | Elegir 1–2 (p. ej. TabPFN vs RF o MLflow con Iris) como evidencia adicional |

---

## 11. Glosario mínimo

| Término | Definición breve |
|---|---|
| **AutoML** | Búsqueda automática de modelos/hiperparámetros bajo un presupuesto |
| **Baseline** | Modelo de referencia trivial |
| **Bias-variance** | Trade-off entre subajuste y sobreajuste |
| **Boosting** | Ensemble secuencial que corrige errores |
| **CRISP-DM / CRISP-ML(Q)** | Metodología de proyecto de datos (con calidad explícita en la variante Q) |
| **Drift** | Cambio en la distribución de datos, concepto o prevalencia |
| **Embedding** | Vector denso que representa similitud |
| **Feature store** | Repositorio central de features consistentes entre entrenamiento y producción |
| **Gradient boosting** | Boosting sobre el gradiente de la pérdida |
| **Leakage** | Fuga de información del futuro/test al entrenamiento |
| **MLOps** | Prácticas de ingeniería para operar ML |
| **NDCG@k** | Métrica de ranking que pondera posiciones altas |
| **OOF (out-of-fold)** | Estadística calculada sin usar la fila objetivo |
| **Overfitting** | Memorizar train y fallar en datos nuevos |
| **PCA** | Proyección lineal a componentes de máxima varianza |
| **PR-AUC** | Área bajo precisión-recall; útil con desbalance |
| **PSI** | Índice de estabilidad poblacional para drift |
| **RAG** | Recuperación de contexto + generación con LLM |
| **RMSE** | Raíz del error cuadrático medio |
| **Silueta** | Calidad de clustering por cohesión/separación |
| **Split temporal** | Partición que respeta el orden cronológico |
| **t-SNE / UMAP** | Reducciones no lineales para visualización |

---

## 12. Limitaciones de este resumen

1. **Origen OCR.** Las siete presentaciones no tienen capa de texto; el contenido se reconstruyó con OCR. Puede haber errores en cifras, nombres propios y fórmulas. Las definiciones y la estructura son fiables; **las cifras de laboratorio deben verificarse en el PDF** antes de citarlas.
2. **Cobertura.** El resumen prioriza conceptos, metodología y vínculo con el proyecto. No reproduce el detalle diapositiva por diapositiva ni todas las figuras.
3. **Numeración de grupos en la clase 07.** El deck asigna números de grupo de forma inconsistente entre los encabezados de práctica y la diapositiva de conexión curricular; aquí se describen las prácticas por contenido.
4. **El proyecto evoluciona.** Las cifras de la sección 10 provienen de `reports/checklist.md`, `reports/decisiones.md` y `README.md` al 2026-12-11; si el pipeline se re-ejecuta, deben actualizarse.
5. **No sustituye la lectura de los PDF** para la defensa: la rúbrica de 07 exige comprensión propia y separar lo publicado de lo propio.

---

*Documento generado como contexto integrador del curso SIS-351 (clases 01–07) y del Proyecto Integrador Parte I — MovieLens 25M, Grupo 4.*
