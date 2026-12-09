"""Validación Rolling-Origin CV y Benchmarking: HistGradientBoosting vs LightGBM vs SARIMAX.

Uso (desde la raíz del proyecto): python -u src/08_benchmark_y_validacion.py
"""
import json
import sqlite3
import warnings
from contextlib import closing
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parents[1]
DB_PATH = ROOT_DIR / "data" / "processed" / "sube.db"
MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

FECHA_CORTE_TEST = "2026-08-01"

FEATURES = [
    "anio",
    "mes",
    "dia_mes",
    "dia_semana",
    "es_fin_de_semana",
    "es_feriado",
    "es_feriado_ayer",
    "es_feriado_manana",
    "es_fin_de_semana_largo",
    "es_vacaciones_invierno",
    "es_verano",
    "pago_abierto_activo",
    "es_paro_general",
    "es_paro_ayer",
    "es_vispera_fiesta",
    "indice_tarifa_real_lag2m",
    "dia_semana_sin",
    "dia_semana_cos",
    "mes_sin",
    "mes_cos",
    "lag_1",
    "lag_2",
    "lag_7",
    "lag_14",
    "lag_21",
    "lag_28",
    "rolling_mean_7",
    "rolling_std_7",
    "rolling_mean_28",
    "rolling_std_28",
    "ratio_tendencia_7_28",
]

EXOG_SARIMAX = [
    "es_fin_de_semana",
    "es_feriado",
    "es_feriado_ayer",
    "es_feriado_manana",
    "es_fin_de_semana_largo",
    "es_vacaciones_invierno",
    "pago_abierto_activo",
    "es_paro_general",
    "es_vispera_fiesta",
    "indice_tarifa_real_lag2m",
]
TARGET = "total_viajes"


def calcular_metricas_robustas(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    wape = (np.sum(np.abs(y_true - y_pred)) / np.sum(y_true)) * 100
    smape = np.mean(2.0 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred) + 1e-8)) * 100
    return {"MAE": round(mae, 0), "WAPE_%": round(wape, 2), "sMAPE_%": round(smape, 2)}


def evaluar_rolling_origin(df_train: pd.DataFrame) -> pd.DataFrame:
    """Ejecuta TimeSeriesSplit de 5 ventanas móviles (test_size=60 días por ventana)."""
    tscv = TimeSeriesSplit(n_splits=5, test_size=60)
    filas = []

    for modo in ["COLECTIVO", "TREN", "SUBTE"]:
        sub = df_train[df_train["tipo_transporte"] == modo].sort_values("dia_transporte").reset_index(drop=True)
        X, y = sub[FEATURES], sub[TARGET].to_numpy()

        for nombre, construir_modelo in [
            ("HistGradientBoosting", lambda: HistGradientBoostingRegressor(max_iter=350, learning_rate=0.04, max_depth=6, min_samples_leaf=20, l2_regularization=1.0, random_state=42)),
            ("LightGBM", lambda: LGBMRegressor(n_estimators=350, learning_rate=0.04, num_leaves=31, min_child_samples=20, reg_alpha=1.0, reg_lambda=1.0, random_state=42, verbose=-1)),
        ]:
            wapes, smapes, maes = [], [], []
            for train_idx, val_idx in tscv.split(X):
                modelo = construir_modelo()
                modelo.fit(X.iloc[train_idx], y[train_idx])
                preds = np.clip(modelo.predict(X.iloc[val_idx]), 0, None)
                m = calcular_metricas_robustas(y[val_idx], preds)
                wapes.append(m["WAPE_%"])
                smapes.append(m["sMAPE_%"])
                maes.append(m["MAE"])

            filas.append({
                "Modo": modo,
                "Modelo": nombre,
                "CV_MAE_Prom": round(np.mean(maes), 0),
                "CV_WAPE_%": round(np.mean(wapes), 2),
                "CV_sMAPE_%": round(np.mean(smapes), 2),
            })

    return pd.DataFrame(filas)


def main() -> None:
    with closing(sqlite3.connect(DB_PATH)) as con:
        df = pd.read_sql("SELECT * FROM serie_amba_features", con)

    df_train_global = df[df["dia_transporte"] < FECHA_CORTE_TEST].copy()
    print("1/2 Ejecutando Rolling-Origin Cross-Validation (5 ventanas de 60 días)...")
    df_cv = evaluar_rolling_origin(df_train_global)
    print("\n===== ROLLING-ORIGIN CV (Promedio 5 ventanas históricas) =====")
    print(df_cv.to_string(index=False))

    print("\n2/2 Evaluando modelos en Test Out-of-Time (Ago–Dic 2026)...")
    resultados_test = []

    for modo in ["COLECTIVO", "TREN", "SUBTE"]:
        sub = df[df["tipo_transporte"] == modo].sort_values("dia_transporte").reset_index(drop=True)
        train = sub[sub["dia_transporte"] < FECHA_CORTE_TEST].copy()
        test = sub[sub["dia_transporte"] >= FECHA_CORTE_TEST].copy()

        X_train, y_train = train[FEATURES], train[TARGET].to_numpy()
        X_test, y_test = test[FEATURES], test[TARGET].to_numpy()

        # A. HistGradientBoosting con nuevas features
        hgb = HistGradientBoostingRegressor(
            max_iter=350, learning_rate=0.04, max_depth=6, min_samples_leaf=20, l2_regularization=1.0, random_state=42
        )
        hgb.fit(X_train, y_train)
        pred_hgb = np.clip(hgb.predict(X_test), 0, None)
        resultados_test.append({"Modo": modo, "Modelo": "HistGradientBoosting (v2)", **calcular_metricas_robustas(y_test, pred_hgb)})

        # B. LightGBM
        lgbm = LGBMRegressor(
            n_estimators=350, learning_rate=0.04, num_leaves=31, min_child_samples=20, reg_alpha=1.0, reg_lambda=1.0, random_state=42, verbose=-1
        )
        lgbm.fit(X_train, y_train)
        pred_lgbm = np.clip(lgbm.predict(X_test), 0, None)
        resultados_test.append({"Modo": modo, "Modelo": "LightGBM", **calcular_metricas_robustas(y_test, pred_lgbm)})

        # C. SARIMAX clásico con estacionalidad semanal (s=7) y variables exógenas
        sarimax_model = SARIMAX(
            endog=train[TARGET],
            exog=train[EXOG_SARIMAX],
            order=(1, 0, 1),
            seasonal_order=(1, 1, 1, 7),
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        sarimax_fit = sarimax_model.fit(disp=False)
        pred_sarimax = np.clip(sarimax_fit.forecast(steps=len(test), exog=test[EXOG_SARIMAX]).to_numpy(), 0, None)
        resultados_test.append({"Modo": modo, "Modelo": "SARIMAX (s=7)", **calcular_metricas_robustas(y_test, pred_sarimax)})

        # Guardar el modelo ganador por WAPE
        if calcular_metricas_robustas(y_test, pred_lgbm)["WAPE_%"] <= calcular_metricas_robustas(y_test, pred_hgb)["WAPE_%"]:
            joblib.dump(lgbm, MODELS_DIR / f"mejor_modelo_{modo.lower()}.joblib")
        else:
            joblib.dump(hgb, MODELS_DIR / f"mejor_modelo_{modo.lower()}.joblib")

    df_test_res = pd.DataFrame(resultados_test)
    print("\n===== BENCHMARK FINAL OUT-OF-TIME (Ago–Dic 2026) =====")
    print(df_test_res.to_string(index=False))

    with open(MODELS_DIR / "benchmark_resultados.json", "w", encoding="utf-8") as f:
        json.dump({"rolling_cv": df_cv.to_dict(orient="records"), "test_out_of_time": resultados_test}, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()