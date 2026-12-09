# Pronóstico de demanda de transporte público en el AMBA

Pipeline de punta a punta para pronosticar la **demanda diaria de viajes** en **colectivo, tren y subte** del Área Metropolitana de Buenos Aires (AMBA), a partir de los datos abiertos de SUBE: desde la carga de los CSV crudos en SQLite hasta el benchmarking multi-modelo, validación con ventanas móviles (*rolling-origin*) y pronóstico recursivo a 7 días con intervalos de incertidumbre (P10–P90).

> **Sobre el proyecto:** es un proyecto de aprendizaje orientado a practicar el flujo completo de un problema real de series de tiempo (ingesta → SQL → EDA → *feature engineering* → benchmarking → diagnóstico de residuos → pronóstico productivo). Se desarrolló con asistencia de IA (Gemini).

---

## Resumen

| | |
|---|---|
| **Problema** | Pronosticar el total diario de viajes por modo (`COLECTIVO`, `TREN`, `SUBTE`) |
| **Período** | 2022-01-01 → 2026-12-02 (1.797 días por modo, 5.391 filas; 5.307 tras recortar `lag_28`) |
| **Datos** | SUBE (usos por fecha) + IPC GBA (INDEC) + calendario de feriados nacionales |
| **Modelos** | Baseline (`lag_7`), Ridge, HistGradientBoosting, LightGBM y SARIMAX $(1,0,1)(1,1,1)_7$ — uno por modo |
| **Validación** | *Rolling-Origin CV* (5 ventanas de 60 días) + *Out-of-Time* (`2026-08-01` → `2026-12-02`, 124 días/modo) |
| **Horizonte** | Evaluación a 1 día y simulación recursiva multi-paso a 7 días con bandas cuantílicas (`P10`–`P90`) |
| **Stack** | Python, SQLite, pandas, NumPy, scikit-learn, LightGBM, statsmodels |

## Fuentes de datos

1. **SUBE – Cantidad de transacciones (usos) por fecha**, Ministerio de Transporte de la Nación, publicado en [datos.gob.ar](https://datos.gob.ar/dataset/transporte-sube---cantidad-transacciones-usos-por-fecha). Se usan los archivos anuales `dat-ab-usos-AAAA.csv` (2020–2026). Columnas: `DIA_TRANSPORTE`, `NOMBRE_EMPRESA`, `LINEA`, `AMBA`, `TIPO_TRANSPORTE`, `JURISDICCION`, `PROVINCIA`, `MUNICIPIO`, `CANTIDAD`, `DATO_PRELIMINAR`.
2. **IPC GBA (INDEC)**, base dic-2016 = 100, descargado desde la [API de Series de Tiempo](https://apis.datos.gob.ar/series/api/) de datos.gob.ar:
   - Nivel general GBA: `145.3_INGGBAGBA_DICI_M_10`
   - Transporte GBA: `146.3_ITRANSPGBA_DICI_M_18`
3. **Feriados nacionales** de Argentina, generados con la librería [`holidays`](https://pypi.org/project/holidays/).

> Los CSV crudos, la base `sube.db` y los binarios `.joblib` **no están versionados** (ver `.gitignore`): se regeneran íntegramente ejecutando los scripts en orden.

## Pipeline

```text
data/raw/*.csv ──► 01 ──► tabla viajes (SQLite)
                          │
                    02 ◄──┘   viajes_amba_diarios       (filtra AMBA, suma por día y modo)
                    03        calendario                 (feriados, receso invernal, etc.)
                    04        serie_amba_base            (calendario × modo + imputación)
                    05        serie_amba_modelo          (+ IPC y tarifa real rezagada)
                    06        serie_amba_features        (+ lags, ventanas móviles, eventos puente)
                    07        baseline vs Ridge vs HGB   (+ tabla predicciones_test)
                    08        rolling-origin CV + benchmark (HGB vs LightGBM vs SARIMAX)
                    09        pronóstico recursivo 7d + bandas P10–P90
```

| Paso | Script | Qué hace |
|---|---|---|
| 1 | `src/01_load_db.py` | Carga los CSV de `data/raw/` en `data/processed/sube.db` (tabla `viajes`) por *chunks* de 100.000 filas e índices. |
| 2 | `src/02_buil_amba_table.py` | Ejecuta `sql/01_viajes_amba_diarios.sql`: filtra `amba = 'SI'` desde 2022 (excluyendo 2020–2021) y agrega viajes por día y modo. |
| 3 | `src/03_build_calendar.py` | Genera la tabla `calendario`: año, mes, día de la semana, fin de semana, feriados, vacaciones de invierno (15–31 de julio) y verano (ene–feb). |
| 4 | `src/04_build_base_series.py` | Ejecuta `sql/02_serie_base.sql` (calendario × modo, con la bandera `pago_abierto_activo`) e **imputa días faltantes** con la mediana reciente de domingos/feriados del mismo modo. |
| 5 | `src/05_load_tarifas_indec.py` | Descarga el IPC GBA, construye el **índice de tarifa real** (IPC transporte / IPC general, base ene-2022 = 100) y lo rezaga 2 meses. |
| 5.5 | `src/05.5_diagnostico.py` | Diagnóstico de solo lectura: cobertura de las series del INDEC y fechas de la tabla base. Opcional. |
| 6 | `src/06_feature_engineering.py` | Crea las 31 variables predictoras (rezagos, ventanas móviles desplazadas y contexto de feriados puente/paros) y valida ausencia de nulos. |
| 7 | `src/07_train_models.py` | Evaluación inicial *out-of-time* (Baseline `lag_7` vs. Ridge vs. HistGradientBoosting) y guarda predicciones diarias en `predicciones_test`. |
| 8 | `src/08_benchmark_y_validacion.py` | Ejecuta *Rolling-Origin CV* (5 ventanas de 60 días) y compara HistGradientBoosting, LightGBM y SARIMAX $(1,0,1)(1,1,1)_7$ usando MAE, WAPE y sMAPE. |
| 9 | `src/09_pronostico_7d_intervalos.py` | Simula un pronóstico recursivo a 7 días (`2026-11-26` → `2026-12-02`) con modelos cuantílicos (`P10`, `P50`, `P90`). |

Notebooks en `notebooks/`:

- `01_exploracion_datasets.ipynb`: estructura, nulos y duplicados de los CSV; evolución anual por modo.
- `02_eda_amba.ipynb`: EDA completo (tendencia, estacionalidad semanal, efecto feriados, anomalías, tarifa real, ACF/PACF) y decisiones de modelado.
- `03_analisis_errores.ipynb`: diagnóstico visual de residuos, comparación de WAPE global vs. operativo y desglose de error por día de la semana y feriados.

## Hallazgos del análisis exploratorio

- **Cambio de régimen por pago abierto.** En el subte, la habilitación del pago sin contacto (dic-2024) produce una caída estructural inmediata de los viajes registrados en SUBE (de ~650 mil a ~400 mil viajes hábiles diarios). En colectivo (desde may-2025) el efecto es gradual y en tren no aplica en el período analizado. Por eso se entrena **un modelo independiente por modo** y se incluye `pago_abierto_activo`.
- **Estacionalidad semanal marcada.** Meseta de lunes a viernes, descenso los sábados y piso los domingos. La ACF muestra picos sostenidos (> 0,70) en los múltiplos de 7 días, mientras que la PACF confirma relevancia directa hasta `lag_28`.
- **Efecto feriado y fines de semana largos.** Caída promedio en días hábiles feriados: **−60,86 %** en colectivo, **−67,01 %** en subte y **−68,59 %** en tren. Incorporar contexto de feriado en $t-1$ y $t+1$ permite distinguir días sándwich y fines de semana largos reales (153 días detectados en el período).
- **Eventos atípicos.** Paros generales (`2024-05-09`, `2024-10-30`, `2025-04-10`, `2026-02-19`), con caídas simultáneas mayores al 65 % en los tres modos, y vísperas del 24 y 31 de diciembre. Se etiquetan en lugar de eliminarse para no romper la continuidad de los *lags*.
- **Tarifa real sin *data leakage*.** Se observa una relación inversa entre el encarecimiento real del transporte y los viajes, una vez controlado el pago abierto. Se incorpora con **rezago de 2 meses** (`indice_tarifa_real_lag2m`) para respetar los tiempos de publicación del INDEC.

## Variables predictoras (31)

- **Calendario y estacionalidad:** `anio`, `mes`, `dia_mes`, `dia_semana`, `es_fin_de_semana`, `es_feriado`, `es_vacaciones_invierno`, `es_verano`, y codificación cíclica (`dia_semana_sin/cos`, `mes_sin/cos`).
- **Contexto de feriados puente y eventos:** `es_feriado_ayer`, `es_feriado_manana`, `es_fin_de_semana_largo`, `es_paro_general`, `es_paro_ayer`, `es_vispera_fiesta`, `pago_abierto_activo`.
- **Economía:** `indice_tarifa_real_lag2m`.
- **Autorregresivas (sin *leakage*, todas desplazadas):** `lag_1`, `lag_2`, `lag_7`, `lag_14`, `lag_21`, `lag_28`; media y desvío móviles de 7 y 28 días calculados con `shift(1)`; y `ratio_tendencia_7_28`.

## Modelos y resultados

### 1. Evaluación inicial Out-of-Time (1 paso adelante, `2026-08-01` → `2026-12-02`)

Comparación contra el baseline estacional (`lag_7`) sobre los 124 días de test (MAPE calculado sobre días operativos sin paro):

| Modo | Modelo | MAE | RMSE | MAPE |
|---|---|---:|---:|---:|
| **Colectivo** | Baseline (`lag_7`) | 933.929 | 1.690.930 | 19,17 % |
| | Ridge (`alpha=10`) | **501.737** | 861.015 | 10,77 % |
| | HistGradientBoosting | 524.675 | **857.061** | **10,47 %** |
| **Tren** | Baseline (`lag_7`) | 100.559 | 197.076 | 27,02 % |
| | Ridge (`alpha=10`) | **54.897** | **94.368** | 15,88 % |
| | HistGradientBoosting | 61.260 | 100.885 | **14,72 %** |
| **Subte** | Baseline (`lag_7`) | 69.454 | 135.359 | 42,36 % |
| | Ridge (`alpha=10`) | 44.490 | 84.187 | 34,28 % |
| | HistGradientBoosting | **37.204** | **80.508** | **31,18 %** |

### 2. Rolling-Origin CV y Benchmarking multi-modelo (`08_benchmark_y_validacion.py`)

Con el set completo de 31 variables, se evaluó la estabilidad histórica mediante **5 ventanas móviles de 60 días** (`TimeSeriesSplit`) y se comparó **HistGradientBoosting** contra **LightGBM** y **SARIMAX $(1,0,1)(1,1,1)_7$** utilizando **WAPE** (*Weighted Absolute Percentage Error*) y **sMAPE**:

| Modo | Modelo | CV MAE (5 folds) | CV WAPE (5 folds) | Test MAE | Test WAPE | Test sMAPE |
|---|---|---:|---:|---:|---:|---:|
| **Colectivo** | **HistGradientBoosting** | **518.738** | **8,06 %** | **528.373** | **8,16 %** | **9,17 %** |
| | LightGBM | 541.881 | 8,45 % | 545.327 | 8,42 % | 9,36 % |
| | SARIMAX $(1,0,1)(1,1,1)_7$ | — | — | 629.807 | 9,73 % | 10,29 % |
| **Tren** | HistGradientBoosting | **68.452** | **9,52 %** | 62.427 | 8,74 % | 10,81 % |
| | LightGBM | 73.370 | 10,23 % | 59.159 | 8,29 % | 10,03 % |
| | **SARIMAX $(1,0,1)(1,1,1)_7$** | — | — | **54.524** | **7,64 %** | **10,07 %** |
| **Subte** | **HistGradientBoosting** | **29.824** | **8,74 %** | **37.294** | **10,23 %** | **14,19 %** |
| | LightGBM | 31.042 | 9,05 % | 40.559 | 11,12 % | 15,00 % |
| | SARIMAX $(1,0,1)(1,1,1)_7$ | — | — | 42.112 | 11,55 % | 16,44 % |

**Lectura de los resultados y diagnóstico (`03_analisis_errores.ipynb`)**

- **WAPE global vs. operativo:** El análisis de residuos demostró que la distribución de errores está centrada en `0` (sin sesgo sistemático), con medianas inferiores al **5 %** de lunes a viernes. Gran parte del error en el test de subte proviene de registros provisorios anómalos entre el **5 y el 11 de noviembre de 2026** (caídas >80 % no etiquetadas como paro oficial). Excluyendo esa semana anómala, el **WAPE operativo** desciende a **7,03 % en Colectivo**, **7,51 % en Tren** y **6,59 % en Subte**.
- **Árboles vs. estadística clásica:** `HistGradientBoosting` lidera en Colectivo y Subte al capturar interacciones no lineales entre el pago abierto y los fines de semana largos, mientras que `SARIMAX` obtiene el mejor desempeño en Tren (WAPE **7,64 %**) debido a la dinámica estacional estable de una serie sin cambio de medio de pago.

### 3. Pronóstico recursivo a 7 días e intervalos de predicción (`09_pronostico_7d_intervalos.py`)

Simulación operativa sobre la última semana completa (`2026-11-26` → `2026-12-02`) realimentando cada paso $t+k$ con las predicciones previas (`P50`) y estimando bandas de confianza con regresión cuantílica (`P10`–`P90`):

| Modo | WAPE Recursivo (7 días) | Cobertura Banda P10–P90 |
|---|---:|---:|
| **Colectivo** | 5,30 % | 71,4 % |
| **Tren** | 3,69 % | 100,0 % |
| **Subte** | 8,14 % | 71,4 % |

## Limitaciones

- **Datos preliminares.** Los 123 registros marcados como `DATO_PRELIMINAR = 'SI'` (febrero a diciembre de 2026, incluyendo la anomalía del 5 al 11 de noviembre) se conservan y pueden ser rectificados en futuras actualizaciones oficiales.
- **Imputaciones.** Los días sin dato (22 y 23 de noviembre de 2026) se imputan con una mediana simple, y el IPC posterior al último mes publicado se completa con el último valor disponible (`ipc_imputado = 1`).
- **Parámetros fijos en el código.** La fecha final de la serie (`2026-12-02`), el inicio del pago abierto, los paros generales y la ventana de imputación están definidos en los scripts: para incorporar datos nuevos hay que actualizarlos.
- **Variables aproximadas.** `pago_abierto_activo` y `es_vacaciones_invierno` son indicadores binarios (el despliegue sin contacto en colectivos fue gradual y el receso invernal varía ligeramente según el año).

## Cómo reproducirlo

**Requisitos:** Python 3.11 o superior (desarrollado con Python 3.13, pandas 3.0, NumPy 2.4, scikit-learn y LightGBM).

```bash
git clone https://github.com/Des1857/amba-transit-demand-forecasting.git
cd amba-transit-demand-forecasting

python -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

1. Descargar los CSV anuales `dat-ab-usos-2020.csv` … `dat-ab-usos-2026.csv` desde [datos.gob.ar](https://datos.gob.ar/dataset/transporte-sube---cantidad-transacciones-usos-por-fecha) y guardarlos en `data/raw/`.
2. Ejecutar los scripts **desde la raíz del proyecto y en orden** (el paso 5 requiere conexión a internet):

```bash
python -u src/01_load_db.py
python -u src/02_buil_amba_table.py
python -u src/03_build_calendar.py
python -u src/04_build_base_series.py
python -u src/05_load_tarifas_indec.py
python -u src/06_feature_engineering.py
python -u src/07_train_models.py
python -u src/08_benchmark_y_validacion.py
python -u src/09_pronostico_7d_intervalos.py
```

3. Abrir los notebooks en `notebooks/` para explorar el EDA y los gráficos de diagnóstico de errores.

## Estructura del repositorio

```text
.
├── data/
│   ├── raw/                        # CSV de SUBE (no versionados)
│   └── processed/                  # sube.db (no versionado)
├── models/
│   ├── metricas_evaluacion.json
│   ├── benchmark_resultados.json
│   └── pronostico_7d_resumen.json
├── notebooks/
│   ├── 01_exploracion_datasets.ipynb
│   ├── 02_eda_amba.ipynb
│   └── 03_analisis_errores.ipynb
├── sql/
│   ├── 01_viajes_amba_diarios.sql
│   └── 02_serie_base.sql
├── src/
│   ├── 01_load_db.py
│   ├── 02_buil_amba_table.py
│   ├── 03_build_calendar.py
│   ├── 04_build_base_series.py
│   ├── 05_load_tarifas_indec.py
│   ├── 05.5_diagnostico.py
│   ├── 06_feature_engineering.py
│   ├── 07_train_models.py
│   ├── 08_benchmark_y_validacion.py
│   └── 09_pronostico_7d_intervalos.py
├── LICENSE
├── README.md
└── requirements.txt
```

## Licencia y datos

El código de este repositorio se distribuye bajo licencia [MIT](LICENSE). Los datos pertenecen a sus respectivas fuentes oficiales (Ministerio de Transporte e INDEC) y se publican como datos abiertos en datos.gob.ar.