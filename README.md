# Proyecto Final — Introducción a Deep Learning

Este repositorio reúne tres implementaciones de las arquitecturas fundamentales de Deep Learning: un **MLP** (red totalmente conectada), una **CNN** (red convolucional) y una **RNN** (red recurrente con LSTM). Los tres modelos se implementaron desde cero con **PyTorch**, y su ejecución y entrenamiento se realizaron en **Google Colab**.

**Nombre del estudiante:** Javier Donado — 17001625

Cada notebook es independiente, está dividido en celdas y sigue el mismo recorrido: exploración de datos, preprocesamiento, entrenamiento, evaluación y análisis de resultados.

## Las tres implementaciones

| # | Notebook | Tema | Tipo de dato | Resultado | Google Colab |
|---|---|---|---|---|---|
| 1 | [`01_MLP_Wine_Quality-17001625.ipynb`](notebooks/01_MLP_Wine_Quality-17001625.ipynb) | Calidad del vino | Tabular | 72.9% de accuracy | [Abrir](https://colab.research.google.com/drive/1wVPmfteNv3QOvP43VQwAh8q3vuyIjePT?usp=sharing) |
| 2 | [`02_CNN_AG_News_TextCNN_17001625.ipynb`](notebooks/02_CNN_AG_News_TextCNN_17001625.ipynb) | Categoría de noticias | Texto | 82.9% de accuracy | [Abrir](https://colab.research.google.com/drive/1UzSLME0-1aOjh1LBHbKbWXcyterQfmKZ?usp=sharing) |
| 3 | [`03_RNN_SST2_Sentiment_17001625.ipynb`](notebooks/03_RNN_SST2_Sentiment_17001625.ipynb) | Sentimiento de reseñas | Texto | 74.5% de accuracy | [Abrir](https://colab.research.google.com/drive/1nvDwSxDcx9fyETaNq65YTmblP7bE_9FJ?usp=sharing) |

Los enlaces de la columna **Google Colab** abren cada notebook directamente en Colab, listo para ejecutar.

---

### 1. MLP — Predicción de la calidad del vino

**Dataset: UCI Wine Quality.** Reúne 1,599 muestras de vino tinto descritas mediante 11 propiedades fisicoquímicas: acidez fija, acidez volátil, ácido cítrico, azúcar residual, cloruros, dióxido de azufre libre, dióxido de azufre total, densidad, pH, sulfatos y graduación alcohólica. Cada vino tiene además una puntuación de calidad entre 0 y 10 asignada por catadores expertos; la mayoría se concentra en los valores 5 y 6, y no hay datos faltantes.

Para plantear el problema como clasificación binaria, un vino se considera de **calidad alta** si su puntuación es 6 o más, y de **calidad baja** en caso contrario. Con ese criterio quedan 855 vinos de calidad alta y 744 de calidad baja.

**Modelo implementado.** Red feedforward totalmente conectada:

- Entrada de 11 variables numéricas, normalizadas con `StandardScaler`.
- Dos capas ocultas de 64 y 32 neuronas con activación ReLU.
- Capa de salida de 1 neurona con sigmoide para la clasificación binaria.
- Pérdida `BCEWithLogitsLoss` y optimizador Adam; 2,881 parámetros entrenables.

El notebook muestra cómo se normalizan las variables, cómo se divide la información y cómo evoluciona el aprendizaje época por época.

**Por qué este proyecto:** es un dataset pequeño, numérico y limpio, ideal para entender el funcionamiento de una red neuronal sin distraerse con preprocesamientos complejos.

---

### 2. CNN — Clasificación de noticias

**Dataset: AG News.** Es un conjunto de noticias breves en inglés, cada una compuesta por un titular y una descripción corta. La versión utilizada contiene 120,000 noticias para entrenamiento y 7,600 para prueba, organizadas en cuatro categorías:

| Categoría | Contenido |
|---|---|
| World | Noticias internacionales y de política global |
| Sports | Deportes y resultados |
| Business | Economía, empresas y mercados |
| Sci/Tech | Ciencia y tecnología |

Para mantener el entrenamiento corto se trabaja con un subconjunto de 10,000 noticias, 2,500 por categoría, de modo que las cuatro clases tengan el mismo peso.

**Modelo implementado.** CNN 1D aplicada a texto:

- Cada palabra se convierte en un vector de 100 dimensiones mediante una capa `Embedding` aprendida desde cero.
- Tres convoluciones paralelas con kernels de 3, 4 y 5 palabras (100 filtros cada una) y activación ReLU, que actúan como detectores de n-gramas.
- Max pooling global, concatenación de las tres ramas, Dropout de 0.3 y capa densa final de 4 salidas.
- Pérdida `CrossEntropyLoss` y optimizador Adam; 1,121,704 parámetros (la mayoría en el embedding).

Aunque las CNN se asocian con imágenes, el mismo principio se aplica al texto: la red aprende a reconocer combinaciones cortas de palabras típicas de cada categoría. Esto permite un entrenamiento muy rápido sin necesidad de descargar ni procesar imágenes.

**Por qué este proyecto:** demuestra el mecanismo de las convoluciones y ofrece una aplicación real de clasificación multiclase con textos fáciles de interpretar.

---

### 3. RNN — Análisis de sentimientos

**Dataset: SST-2 (Stanford Sentiment Treebank).** Contiene reseñas de películas de Rotten Tomatoes divididas en frases, cada una etiquetada como **positiva** o **negativa**. La versión utilizada tiene 67,349 ejemplos de entrenamiento y 872 de validación; el conjunto de prueba oficial (1,821 ejemplos) no se usa porque sus etiquetas no son públicas.

Las reseñas son cortas —en promedio unas 9 palabras—, lo que permite entrenar una red recurrente en poco tiempo. Para el proyecto se seleccionan 10,000 frases balanceadas, 5,000 por cada sentimiento.

**Modelo implementado.** Red recurrente LSTM:

- Cada palabra se convierte en un vector de 64 dimensiones mediante un `Embedding` entrenado desde cero.
- Una capa LSTM de 64 unidades ocultas que procesa la reseña palabra por palabra e ignora los tokens de relleno mediante `pack_padded_sequence`.
- Dropout de 0.3 sobre las entradas y sobre el estado oculto final.
- Capa densa de 1 neurona con sigmoide; pérdida `BCEWithLogitsLoss` y optimizador Adam; 595,009 parámetros.

La LSTM mantiene un estado interno mientras recorre el texto, lo que le permite considerar el contexto: no es lo mismo decir "buena" que "nada buena". El notebook incluye ejemplos de predicción con reseñas nuevas escritas a mano.

**Por qué este proyecto:** es el caso de uso clásico de las redes recurrentes y permite trabajar con lenguaje natural de forma comprensible.

---

## Resultados principales

Los resultados corresponden a las ejecuciones completas de los notebooks en Google Colab. Pueden variar ligeramente entre ejecuciones por la inicialización aleatoria.

| Modelo | Accuracy | Precision | Recall | F1 | Pérdida train (final) | Pérdida val (mejor) |
|---|---|---|---|---|---|---|
| MLP | 0.7292 | 0.7692 | 0.7031 | 0.7347 | 0.4706 | 0.4700 |
| CNN | 0.8287 | 0.8286* | 0.8287* | 0.8278* | 0.1106 | 0.4743 |
| RNN (LSTM) | 0.7453 | 0.7563 | 0.7240 | 0.7398 | 0.3265 | 0.5128 |

\* En la CNN las métricas de precision, recall y F1 son promedios macro porque el problema tiene cuatro clases. En el MLP y la RNN corresponden a la clase positiva (calidad alta / sentimiento positivo).

**Detalles de la evaluación:**

- **MLP:** 20 épocas; 65 errores sobre 240 vinos de prueba (85 bajos y 90 altos correctos).
- **CNN:** 8 épocas, con el mejor modelo en la época 6; 1,243 aciertos de 1,500 noticias. Sports es la categoría mejor clasificada y Sci/Tech la más confundida (principalmente con Business).
- **RNN:** 10 épocas, con el mejor modelo en la época 7; 1,118 aciertos de 1,500 reseñas.
- En los tres notebooks se reportan además curvas de pérdida y exactitud, matriz de confusión y ejemplos de predicciones correctas e incorrectas. Las gráficas y métricas quedan guardadas en `results/` y los pesos en `models/`.

## Instalación y ejecución

**Instalación.** No se requiere instalación local: todo el proyecto se ejecuta en Google Colab. Cada notebook instala en su primera celda las dependencias adicionales (`datasets`, `scikit-learn`, `seaborn`), mientras que Python, PyTorch, pandas, numpy y matplotlib ya están disponibles en el entorno. Para una ejecución local opcional, las dependencias están listadas en `requirements.txt`:

```bash
pip install -r requirements.txt
```

**Ejecución.**

1. Abrir el notebook desde su enlace de Google Colab en la tabla anterior, o subirlo a Colab desde la carpeta `notebooks/`.
2. Ejecutar las celdas en orden, o usar `Entorno de ejecución > Ejecutar todas`.
3. Los datasets se descargan automáticamente desde UCI y Hugging Face. Si se prefiere trabajar con archivos locales, en la guía se indican las rutas y el formato exacto de cada uno.
4. Al finalizar, el notebook guarda las gráficas y métricas en `results/` y los pesos del modelo en `models/`.

## Estructura del repositorio

```text
.
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_MLP_Wine_Quality-17001625.ipynb
│   ├── 02_CNN_AG_News_TextCNN_17001625.ipynb
│   └── 03_RNN_SST2_Sentiment_17001625.ipynb
├── results/
│   ├── mlp/      # historia.json, metricas.json, curvas y matriz de confusión
│   ├── cnn/
│   └── rnn/
└── models/
    ├── mlp/mlp_wine.pt
    ├── cnn/textcnn_agnews.pt
    └── rnn/lstm_sst2.pt
```

## Conclusiones y aprendizajes

- **Cada arquitectura encaja con un tipo de dato distinto:** el MLP con variables tabulares, la CNN con patrones locales en texto y la LSTM con secuencias donde el orden importa.
- **No se necesitan modelos enormes para obtener resultados útiles.** Con redes de entre 3 mil y 1.1 millones de parámetros se alcanzaron accuracy de 73–83%, entrenando en pocos minutos.
- **El preprocesamiento es tan importante como la arquitectura:** normalizar solo con datos de entrenamiento, construir el vocabulario sin fuga de información y aplicar padding correctamente fueron decisiones determinantes.
- **Las convoluciones no son exclusivas de las imágenes:** aplicadas a embeddings de palabras funcionan como detectores de expresiones cortas y lograron el mejor resultado del proyecto (83%).
- **En la RNN, el manejo del padding fue clave:** sin empaquetar las secuencias, la LSTM se quedaba estancada en 50% de accuracy porque el estado final estaba dominado por tokens de relleno.
- **El sobreajuste se controla con Dropout y Early Stopping:** en la CNN la accuracy de entrenamiento llegó a 97% mientras la de validación se estabilizó en 84%; el Early Stopping recuperó el mejor modelo.
- **Limitaciones:** los embeddings se entrenan desde cero y los subconjuntos son reducidos, por lo que modelos preentrenados como BERT mejorarían la clasificación de texto. Aun así, se priorizó la claridad y la reproducibilidad sobre la precisión máxima.
- **Aprendizaje principal:** es preferible presentar tres redes pequeñas, correctamente implementadas, evaluadas y explicadas, que modelos complejos cuyos resultados no se puedan justificar.

## Documentación

> La carpeta `context/` está excluida del repositorio por el `.gitignore` original; esa documentación vive solo en local.

- [`context/instrucciones.md`](context/instrucciones.md): propuesta del proyecto en Markdown.
- [`context/guia_implementacion.md`](context/guia_implementacion.md): pasos para ejecutar, carga manual de datasets, variante con imágenes y solución de problemas.
- [`context/documentacion_tecnica.md`](context/documentacion_tecnica.md): arquitecturas, hiperparámetros, conteo de parámetros, pipeline de datos y decisiones técnicas.
