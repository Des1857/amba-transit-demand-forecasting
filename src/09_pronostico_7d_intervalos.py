"""Simula pronóstico recursivo a 7 días e intervalos de predicción (P10 - P50 - P90).

Evalúa la última semana completa del histórico (2026-11-26 al 2026-12-02)
sin usar valores reales futuros para alimentar lag_1, lag_2 ni rolling windows.

Uso (desde la raíz del proyecto): python -u src/09_pronostico_7d_intervalos.py
"""
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT_DIR = Path(__file__).resolve().parents[1]
DB_PATH = ROOT_DIR / "data" / "processed" / "sube.db"
MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

HORIZONTE_DIAS = 7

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
TARGET = "total_viajes"


def entrenar_modelos_cuantilicos(X_train: pd.DataFrame, y_train: np.ndarray) -> dict:
    """Entrena modelos HGB para los cuantiles 0.10 (piso), 0.50 (mediana) y 0.90 (techo)."""
    modelos = {}
    for nombre, q in [("p10", 0.10), ("p50", 0.50), ("p90", 0.90)]:
        modelo = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            max_iter=350,
            learning_rate=0.04,
            max_depth=6,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=42,
        )
        modelo.fit(X_train, y_train)
        modelos[nombre] = modelo
    return modelos


def pronostico_recursivo_7d(
    historia_viajes: list[float],
    df_futuro: pd.DataFrame,
    modelos: dict,
) -> pd.DataFrame:
    """Genera pronósticos paso a paso realimentando cada predicción P50 en la historia."""
    buffer_viajes = list(historia_viajes)
    filas_salida = []

    for _, fila in df_futuro.iterrows():
        X_step = fila[FEATURES].copy()

        # Recalcular dinámicamente los lags y ventanas móviles usando el buffer (reales + predichos)
        X_step["lag_1"] = buffer_viajes[-1]
        X_step["lag_2"] = buffer_viajes[-2]
        X_step["lag_7"] = buffer_viajes[-7]
        X_step["lag_14"] = buffer_viajes[-14]
        X_step["lag_21"] = buffer_viajes[-21]
        X_step["lag_28"] = buffer_viajes[-28]

        ultimos_7 = np.array(buffer_viajes[-7:], dtype=float)
        ultimos_28 = np.array(buffer_viajes[-28:], dtype=float)

        rm7 = float(np.mean(ultimos_7))
        rm28 = float(np.mean(ultimos_28))
        X_step["rolling_mean_7"] = rm7
        X_step["rolling_std_7"] = float(np.std(ultimos_7, ddof=1))
        X_step["rolling_mean_28"] = rm28
        X_step["rolling_std_28"] = float(np.std(ultimos_28, ddof=1))
        X_step["ratio_tendencia_7_28"] = rm7 / rm28

        X_df = pd.DataFrame([X_step])[FEATURES]

        pred_p10 = max(0.0, float(modelos["p10"].predict(X_df)[0]))
        pred_p50 = max(0.0, float(modelos["p50"].predict(X_df)[0]))
        pred_p90 = max(0.0, float(modelos["p90"].predict(X_df)[0]))

        # Evitar cruce de cuantiles en días extremos
        pred_p10, pred_p50, pred_p90 = sorted([pred_p10, pred_p50, pred_p90])

        # El pronóstico central (P50) pasa a ser el "ayer" del siguiente paso recursivo
        buffer_viajes.append(pred_p50)

        filas_salida.append({
            "dia_transporte": fila["dia_transporte"],
            "tipo_transporte": fila["tipo_transporte"],
            "dia_semana": int(fila["dia_semana"]),
            "es_feriado": int(fila["es_feriado"]),
            "real_viajes": float(fila[TARGET]),
            "pred_p10": round(pred_p10, 0),
            "pred_p50": round(pred_p50, 0),
            "pred_p90": round(pred_p90, 0),
        })

    return pd.DataFrame(filas_salida)


def main() -> None:
    with closing(sqlite3.connect(DB_PATH)) as con:
        df = pd.read_sql("SELECT * FROM serie_amba_features", con)

    todas_preds = []
    resumen_cobertura = []

    for modo in ["COLECTIVO", "TREN", "SUBTE"]:
        sub = df[df["tipo_transporte"] == modo].sort_values("dia_transporte").reset_index(drop=True)

        # Cortar los últimos 7 días como ventana de simulación recursiva real
        train = sub.iloc[:-HORIZONTE_DIAS].copy()
        futuro = sub.iloc[-HORIZONTE_DIAS:].copy()

        modelos = entrenar_modelos_cuantilicos(train[FEATURES], train[TARGET].to_numpy())
        historia_inicial = train[TARGET].tolist()

        df_pron = pronostico_recursivo_7d(historia_inicial, futuro, modelos)
        todas_preds.append(df_pron)

        wape_7d = (np.abs(df_pron["real_viajes"] - df_pron["pred_p50"]).sum() / df_pron["real_viajes"].sum()) * 100
        dentro_banda = (
            (df_pron["real_viajes"] >= df_pron["pred_p10"]) & (df_pron["real_viajes"] <= df_pron["pred_p90"])
        ).mean() * 100

        resumen_cobertura.append({
            "Modo": modo,
            "WAPE_Recursivo_7d_%": round(wape_7d, 2),
            "Cobertura_Banda_P10_P90_%": round(dentro_banda, 1),
        })

    df_final = pd.concat(todas_preds, ignore_index=True)
    df_resumen = pd.DataFrame(resumen_cobertura)

    print("\n===== EVALUACIÓN PRONÓSTICO RECURSIVO A 7 DÍAS (2026-11-26 -> 2026-12-02) =====")
    print(df_resumen.to_string(index=False))

    print("\n===== DETALLE DIARIO POR MODO (P10 | P50 | P90 vs REAL) =====")
    print(df_final.to_string(index=False))

    with closing(sqlite3.connect(DB_PATH)) as con:
        df_final.to_sql("pronostico_recursivo_7d", con, if_exists="replace", index=False)
        con.commit()

    with open(MODELS_DIR / "pronostico_7d_resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen_cobertura, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()