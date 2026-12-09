# Pronóstico de demanda de transporte público en el AMBA

Pipeline de punta a punta para pronosticar la **demanda diaria de viajes** en **colectivo, tren y subte** del Área Metropolitana de Buenos Aires (AMBA), a partir de los datos abiertos de SUBE: desde la carga de los CSV crudos hasta el entrenamiento y la evaluación *out-of-time* de los modelos.

> **Sobre el proyecto:** es un proyecto de aprendizaje, pensado para practicar el flujo completo de un problema de series de tiempo (datos → SQL → EDA → *feature engineering* → modelado → diagnóstico). Se desarrolló con asistencia de IA (Gemini).

---

## Resumen

| | |
|---|---|
| **Problema** | Pronosticar el total diario de viajes por modo (`COLECTIVO`, `TREN`, `SUBTE`) |
| **Período** | 2022-01-01 → 2026-12-02 (1.797 días por modo, 5.391 filas) |
| **Datos** | SUBE (usos por fecha) + IPC GBA (INDEC) + calendario de feriados |
| **Modelos** | Baseline estacional (`lag_7`), Ridge, HistGradientBoosting — uno por modo |
| **Validación** | Out-of-time: entrenamiento hasta 2026-07-31, test desde 2026-08-01 (124 días por modo) |
| **Stack** | Python, SQLite, pandas, scikit-learn, statsmodels |

## Fuentes de datos

1. **SUBE – Cantidad de transacciones (usos) por fecha**, Ministerio de Transporte de la Nación, publicado en [datos.gob.ar](https://datos.gob.ar/dataset/transporte-sube---cantidad-transacciones-usos-por-fecha). Se usan los archivos anuales `dat-ab-usos-AAAA.csv` (2020–2026). Columnas: `DIA_TRANSPORTE`, `NOMBRE_EMPRESA`, `LINEA`, `AMBA`, `TIPO_TRANSPORTE`, `JURISDICCION`, `PROVINCIA`, `MUNICIPIO`, `CANTIDAD`, `DATO_PRELIMINAR`.
2. **IPC GBA (INDEC)**, base dic-2016 = 100, descargado desde la [API de Series de Tiempo](https://apis.datos.gob.ar/series/api/) de datos.gob.ar:
   - Nivel general GBA: `145.3_INGGBAGBA_DICI_M_10`
   - Transporte GBA: `146.3_ITRANSPGBA_DICI_M_18`
3. **Feriados nacionales** de Argentina, con la librería [`holidays`](https://pypi.org/project/holidays/).

> Los CSV y la base SQLite **no están versionados** (ver `.gitignore`): hay que descargar los CSV y regenerar todo con los scripts.

## Pipeline

```
data/raw/*.csv ──► 01 ──► tabla viajes (SQLite)
                          │
                    02 ◄──┘   viajes_amba_diarios   (filtra AMBA, suma por día y modo)
                    03        calendario             (feriados, receso invernal, etc.)
                    04        serie_amba_base        (calendario × modo + imputación)
                    05        serie_amba_modelo      (+ IPC y tarifa real)
                    06        serie_amba_features    (+ lags, ventanas móviles, eventos)
                    07        modelos + métricas + predicciones_test
```

| Paso | Script | Qué hace |
|---|---|---|
| 1 | `src/01_load_db.py` | Carga los CSV de `data/raw/` en `data/processed/sube.db` (tabla `viajes`) por *chunks* de 100.000 filas e índices. |
| 2 | `src/02_buil_amba_table.py` | Ejecuta `sql/01_viajes_amba_diarios.sql`: filtra `amba = 'SI'` desde 2022 y agrega los viajes por día y modo. |
| 3 | `src/03_build_calendar.py` | Genera la tabla `calendario`: año, mes, día de la semana, fin de semana, feriados, vacaciones de invierno (15–31 de julio), verano (ene–feb). |
| 4 | `src/04_build_base_series.py` | Ejecuta `sql/02_serie_base.sql` (calendario × modo, con la bandera `pago_abierto_activo`) e **imputa los días faltantes** con la mediana reciente de domingos/feriados del mismo modo. |
| 5 | `src/05_load_tarifas_indec.py` | Descarga el IPC GBA, construye el **índice de tarifa real** (IPC transporte / IPC general, base ene-2022 = 100) y lo rezaga 2 meses. |
| 5.5 | `src/05.5_diagnostico.py` | Diagnóstico de solo lectura: cobertura de las series del INDEC y fechas de la tabla base. Opcional. |
| 6 | `src/06_feature_engineering.py` | Crea las variables predictoras (ver abajo) y valida que no queden nulos. |
| 7 | `src/07_train_models.py` | Entrena y evalúa los tres modelos por modo, guarda `models/modelo_<modo>.joblib`, `models/metricas_evaluacion.json` y la tabla `predicciones_test`. |

Notebooks en `notebooks/`:

- `01_exploracion_datasets.ipynb`: estructura, nulos y duplicados de los CSV; evolución anual por modo.
- `02_eda_amba.ipynb`: EDA completo (tendencia, estacionalidad semanal, efecto feriados, anomalías, tarifa real, ACF/PACF) y las decisiones de modelado que de él se derivan.
- `03_analisis_errores.ipynb`: análisis de residuos (**pendiente**, hoy está vacío).

## Hallazgos del análisis exploratorio

- **Cambio de régimen por pago abierto.** En el subte, la habilitación del pago sin contacto (dic-2024) produce una caída estructural inmediata de los viajes registrados en SUBE (de ~650 mil a ~400 mil viajes hábiles diarios). En colectivo (desde may-2025) el efecto es gradual. Por eso se entrena **un modelo independiente por modo** y se incluye la bandera `pago_abierto_activo`.
- **Estacionalidad semanal marcada.** Meseta de lunes a viernes, baja los sábados y piso los domingos. La ACF muestra picos sostenidos (> 0,70) en los múltiplos de 7 días.
- **Efecto feriado.** Caída promedio en días hábiles feriados: **−61 %** en colectivo, **−67 %** en subte y **−69 %** en tren.
- **Eventos atípicos.** Paros generales (`2024-05-09`, `2024-10-30`, `2025-04-10`, `2026-02-19`), con caídas de más del 65 % simultáneas en los tres modos, y las vísperas del 24 y 31 de diciembre.
- **Tarifa real.** Se observa una relación inversa entre el encarecimiento real del transporte y los viajes, una vez controlado el pago abierto. Se usa con **rezago de 2 meses** para no depender de datos aún no publicados al momento de pronosticar.

## Variables predictoras (27)

- **Calendario:** `anio`, `mes`, `dia_mes`, `dia_semana`, `es_fin_de_semana`, `es_feriado`, `es_vacaciones_invierno`, `es_verano`, y codificación cíclica (`dia_semana_sin/cos`, `mes_sin/cos`).
- **Eventos y régimen:** `es_paro_general`, `es_vispera_fiesta`, `pago_abierto_activo`.
- **Economía:** `indice_tarifa_real_lag2m`.
- **Autorregresivas (sin *leakage*, todas desplazadas):** `lag_1`, `lag_2`, `lag_7`, `lag_14`, `lag_21`, `lag_28`; media y desvío móviles de 7 y 28 días calculados con `shift(1)`; y `ratio_tendencia_7_28`.

## Modelos y resultados

Se comparan, para cada modo:

1. **Baseline estacional:** repite el valor del mismo día de la semana anterior (`lag_7`).
2. **Ridge** (`StandardScaler` + `Ridge(alpha=10)`).
3. **HistGradientBoostingRegressor** (`max_iter=300`, `learning_rate=0.05`, `max_depth=6`, `min_samples_leaf=20`, `l2_regularization=1.0`, `random_state=42`).

**Evaluación out-of-time:** entrenamiento hasta el 2026-07-31 y test desde el 2026-08-01 hasta el 2026-12-02. El MAPE se calcula sobre días sin paro general y con más de 1.000 viajes, para evitar divisiones por valores cercanos a cero.

| Modo | Modelo | MAE | RMSE | MAPE |
|---|---|---:|---:|---:|
| **Colectivo** | Baseline (lag_7) | 933.929 | 1.690.930 | 19,17 % |
| | Ridge | **501.737** | 861.015 | 10,77 % |
| | HistGradientBoosting | 524.675 | **857.061** | **10,47 %** |
| **Tren** | Baseline (lag_7) | 100.559 | 197.076 | 27,02 % |
| | Ridge | **54.897** | **94.368** | 15,88 % |
| | HistGradientBoosting | 61.260 | 100.885 | **14,72 %** |
| **Subte** | Baseline (lag_7) | 69.454 | 135.359 | 42,36 % |
| | Ridge | 44.490 | 84.187 | 34,28 % |
| | HistGradientBoosting | **37.204** | **80.508** | **31,18 %** |

**Lectura de los resultados**

- Los dos modelos aprendidos reducen el MAE del baseline entre un 36 % y un 46 %, según el modo.
- No hay un ganador único: en colectivo y tren, Ridge tiene menor MAE y HistGradientBoosting menor MAPE; en subte, HistGradientBoosting gana en las tres métricas.
- El **subte tiene el error porcentual más alto** (31–42 %). Una parte probable de ese error proviene de días de noviembre de 2026 con volúmenes muy bajos (entre ~44 mil y ~80 mil viajes) marcados como provisorios y que no están incluidos en las fechas de paro. Es el punto de partida natural para `03_analisis_errores.ipynb`.

## Limitaciones

- **Pronóstico a un día.** Las variables `lag_1`, `lag_2` y las ventanas móviles se alimentan con valores reales del período de test, así que las métricas corresponden a pronosticar *el día siguiente* conociendo el pasado inmediato. No miden un pronóstico recursivo a varios días ni a semanas.
- **Un único corte temporal** de test (124 días): no hay validación cruzada con ventanas móviles (*rolling-origin*), por lo que las diferencias entre Ridge y HistGradientBoosting pueden no ser estables.
- **Datos preliminares.** Los 123 registros marcados como `DATO_PRELIMINAR = 'SI'` (febrero a diciembre de 2026) se conservan y pueden revisarse en futuras publicaciones.
- **Imputaciones.** Los días sin dato (22 y 23 de noviembre de 2026) se imputan con una mediana simple, y el IPC posterior al último mes publicado se completa con el último valor disponible (`ipc_imputado = 1`).
- **Parámetros fijos en el código.** La fecha final de la serie (`2026-12-02`), el inicio del pago abierto, los paros generales y la ventana de imputación están escritos directamente en los scripts: para incorporar datos nuevos hay que actualizarlos.
- Las variables `pago_abierto_activo` y `es_vacaciones_invierno` son aproximaciones binarias (el despliegue real fue gradual y el receso escolar varía según el año).

## Cómo reproducirlo

**Requisitos:** Python 3.11 o superior (el entorno de desarrollo usó pandas 3.0 y numpy 2.4).

```bash
git clone https://github.com/Des1857/amba-transit-demand-forecasting.git
cd amba-transit-demand-forecasting

python -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate

pip install pandas numpy scikit-learn joblib holidays requests matplotlib seaborn statsmodels jupyter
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
```

3. Abrir los notebooks en `notebooks/` para ver el análisis exploratorio.

Al terminar se generan `data/processed/sube.db`, los modelos `models/modelo_colectivo.joblib`, `models/modelo_tren.joblib` y `models/modelo_subte.joblib` (estos tres ignorados por Git) y `models/metricas_evaluacion.json`.

## Estructura del repositorio

```
.
├── data/
│   ├── raw/                   # CSV de SUBE (no versionados)
│   └── processed/             # sube.db (no versionado)
├── models/
│   └── metricas_evaluacion.json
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
│   └── 07_train_models.py
└── README.md
```

## Próximos pasos

- Completar `03_analisis_errores.ipynb`: residuos por día de la semana, feriados y días atípicos.
- Agregar las fechas atípicas de noviembre de 2026 (u otras detectadas) a las banderas de eventos.
- Validación con ventanas móviles (*rolling-origin*) y pronóstico recursivo a 7 o 14 días.
- Comparar contra modelos de series de tiempo clásicos (SARIMAX, Prophet) y contra LightGBM/XGBoost.
- Intervalos de predicción y evaluación de métricas como sMAPE o WAPE.
- Agregar un `requirements.txt` con versiones fijas y una licencia.

## Licencia y datos

Los datos pertenecen a sus respectivas fuentes oficiales (Ministerio de Transporte e INDEC) y se publican como datos abiertos en datos.gob.ar; consultar allí los términos de uso.
