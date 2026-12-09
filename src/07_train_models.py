"""Entrena y evalúa modelos de pronóstico diario por modo de transporte (AMBA).

Compara:
1. Baseline Estacional (Naive lag_7)
2. Regresión Ridge (lineal regularizada)
3. HistGradientBoostingRegressor (árboles de gradiente)

Uso (desde la raíz del proyecto): python -u src/07_train_models.py
"""
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parents[1]
DB_PATH = ROOT_DIR / "data" / "processed" / "sube.db"
MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

TABLA_FEATURES = "serie_amba_features"
FECHA_CORTE_TEST = "2026-08-01"

FEATURES = [
    "anio",
    "mes",
    "dia_mes",
    "dia_semana",
    "es_fin_de_semana",
    "es_feriado",
    "es_vacaciones_invierno",
    "es_verano",
    "pago_abierto_activo",
    "es_paro_general",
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
TARGET = "total_viajes"


def calcular_metricas(y_true: pd.Series, y_pred: np.ndarray, es_paro: pd.Series) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    # MAPE calculado sobre días operativos normales (sin paro) para evitar división por ~0
    mask_normal = (es_paro == 0) & (y_true > 1000)
    mape = np.mean(np.abs((y_true[mask_normal] - y_pred[mask_normal]) / y_true[mask_normal])) * 100
    return {"MAE": round(mae, 0), "RMSE": round(rmse, 0), "MAPE_%": round(mape, 2)}


def main() -> None:
    with closing(sqlite3.connect(DB_PATH)) as con:
        df = pd.read_sql(f"SELECT * FROM {TABLA_FEATURES}", con)

    resultados = []
    predicciones_test = []

    for modo in ["COLECTIVO", "TREN", "SUBTE"]:
        sub = df[df["tipo_transporte"] == modo].sort_values("dia_transporte").reset_index(drop=True)

        train = sub[sub["dia_transporte"] < FECHA_CORTE_TEST].copy()
        test = sub[sub["dia_transporte"] >= FECHA_CORTE_TEST].copy()

        X_train, y_train = train[FEATURES], train[TARGET]
        X_test, y_test = test[FEATURES], test[TARGET]

        # 1. Baseline Estacional (mismo día de la semana anterior: lag_7)
        pred_naive = test["lag_7"].to_numpy()
        m_naive = calcular_metricas(y_test, pred_naive, test["es_paro_general"])
        resultados.append({"Modo": modo, "Modelo": "Baseline (lag_7)", **m_naive})

        # 2. Regresión Ridge
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        ridge.fit(X_train, y_train)
        pred_ridge = np.clip(ridge.predict(X_test), 0, None)
        m_ridge = calcular_metricas(y_test, pred_ridge, test["es_paro_general"])
        resultados.append({"Modo": modo, "Modelo": "Ridge Regression", **m_ridge})

        # 3. HistGradientBoosting (árboles de gradiente)
        hgb = HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_depth=6,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=42,
        )
        hgb.fit(X_train, y_train)
        pred_hgb = np.clip(hgb.predict(X_test), 0, None)
        m_hgb = calcular_metricas(y_test, pred_hgb, test["es_paro_general"])
        resultados.append({"Modo": modo, "Modelo": "HistGradientBoosting", **m_hgb})

        # Guardar mejor modelo (HGB) y predicciones de test para análisis de residuos
        joblib.dump(hgb, MODELS_DIR / f"modelo_{modo.lower()}.joblib")

        df_pred = test[["dia_transporte", "tipo_transporte", "total_viajes", "es_feriado", "es_paro_general"]].copy()
        df_pred["pred_naive_lag7"] = pred_naive.round(0)
        df_pred["pred_ridge"] = pred_ridge.round(0)
        df_pred["pred_hgb"] = pred_hgb.round(0)
        predicciones_test.append(df_pred)

    df_res = pd.DataFrame(resultados)
    print(f"\n===== EVALUACIÓN OUT-OF-TIME (Test desde {FECHA_CORTE_TEST}, {len(test)} días/modo) =====")
    print(df_res.to_string(index=False))

    # Guardar tabla de predicciones de test en SQLite y métricas en JSON
    df_preds_all = pd.concat(predicciones_test, ignore_index=True)
    with closing(sqlite3.connect(DB_PATH)) as con:
        df_preds_all.to_sql("predicciones_test", con, if_exists="replace", index=False)
        con.commit()

    with open(MODELS_DIR / "metricas_evaluacion.json", "w", encoding="utf-8") as f:
        json.dump(resultados, f, indent=2, ensure_ascii=False)

    print(f"\nModelos guardados en '{MODELS_DIR}' y predicciones en tabla 'predicciones_test'.")


if __name__ == "__main__":
    main()