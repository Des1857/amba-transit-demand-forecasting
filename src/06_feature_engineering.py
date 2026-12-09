"""Genera variables predictoras (lags, ventanas móviles y calendario) sin data leakage.

Uso (desde la raíz del proyecto): python -u src/06_feature_engineering.py
"""
import sqlite3
from contextlib import closing
from pathlib import Path
import numpy as np
import pandas as pd

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "sube.db"
TABLA_ENTRADA = "serie_amba_modelo"
TABLA_SALIDA = "serie_amba_features"

# Fechas de paros generales nacionales detectadas en el EDA (caída > 65% simultánea)
FECHAS_PARO = {
    "2024-05-09",
    "2024-10-30",
    "2025-04-10",
    "2026-02-19",
}


def crear_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["fecha_dt"] = pd.to_datetime(df["dia_transporte"])
    df = df.sort_values(["tipo_transporte", "fecha_dt"]).reset_index(drop=True)

    df["nombre_feriado"] = df["nombre_feriado"].fillna("NO_FERIADO")

    # 1. Banderas de eventos especiales y contexto de ayer/mañana (sin data leakage)
    df["es_paro_general"] = df["dia_transporte"].isin(FECHAS_PARO).astype(int)
    df["es_vispera_fiesta"] = (
        (df["mes"] == 12) & (df["dia_mes"].isin([24, 31]))
    ).astype(int)

    g_modo = df.groupby("tipo_transporte")
    df["es_paro_ayer"] = g_modo["es_paro_general"].shift(1).fillna(0).astype(int)
    df["es_feriado_ayer"] = g_modo["es_feriado"].shift(1).fillna(0).astype(int)
    # El calendario de feriados de mañana es público y conocido de antemano
    df["es_feriado_manana"] = g_modo["es_feriado"].shift(-1).fillna(0).astype(int)

# Identifica fines de semana largos reales (requiere que haya un feriado pegado o puente)
    hay_feriado_cerca = (
        (df["es_feriado"] == 1)
        | (df["es_feriado_ayer"] == 1)
        | (df["es_feriado_manana"] == 1)
    )
    no_laborable = (df["es_fin_de_semana"] == 1) | (df["es_feriado"] == 1)
    nl_ayer = g_modo["es_fin_de_semana"].shift(1).fillna(0).eq(1) | (df["es_feriado_ayer"] == 1)
    nl_manana = g_modo["es_fin_de_semana"].shift(-1).fillna(0).eq(1) | (df["es_feriado_manana"] == 1)

    df["es_fin_de_semana_largo"] = (
        hay_feriado_cerca & ((no_laborable & (nl_ayer | nl_manana)) | (nl_ayer & nl_manana))
    ).astype(int)

    # 2. Codificación cíclica del calendario
    df["dia_semana_sin"] = np.sin(2 * np.pi * df["dia_semana"] / 7.0)
    df["dia_semana_cos"] = np.cos(2 * np.pi * df["dia_semana"] / 7.0)
    df["mes_sin"] = np.sin(2 * np.pi * df["mes"] / 12.0)
    df["mes_cos"] = np.cos(2 * np.pi * df["mes"] / 12.0)

    # 3. Rezagos (lags) y estadísticas móviles por modo (strictly shifted)
    g_viajes = g_modo["total_viajes"]

    for lag in [1, 2, 7, 14, 21, 28]:
        df[f"lag_{lag}"] = g_viajes.shift(lag)

    df["rolling_mean_7"] = g_viajes.transform(lambda s: s.shift(1).rolling(7).mean())
    df["rolling_std_7"] = g_viajes.transform(lambda s: s.shift(1).rolling(7).std())
    df["rolling_mean_28"] = g_viajes.transform(lambda s: s.shift(1).rolling(28).mean())
    df["rolling_std_28"] = g_viajes.transform(lambda s: s.shift(1).rolling(28).std())
    df["ratio_tendencia_7_28"] = df["rolling_mean_7"] / df["rolling_mean_28"]

    # Eliminar los primeros 28 días por modo (NaN por lag_28)
    df_limpio = (
        df.dropna(subset=["lag_28", "rolling_mean_28"])
        .drop(columns=["fecha_dt"])
        .reset_index(drop=True)
    )
    return df_limpio


def main() -> None:
    with closing(sqlite3.connect(DB_PATH)) as con:
        df_modelo = pd.read_sql(f"SELECT * FROM {TABLA_ENTRADA}", con)

    df_features = crear_features(df_modelo)

    nulos_por_col = df_features.isna().sum()
    nulos_por_col = nulos_por_col[nulos_por_col > 0]
    assert nulos_por_col.empty, f"Existen valores nulos en:\n{nulos_por_col}"

    with closing(sqlite3.connect(DB_PATH)) as con:
        df_features.to_sql(TABLA_SALIDA, con, if_exists="replace", index=False)
        con.execute(
            f"CREATE INDEX idx_features_modo_fecha ON {TABLA_SALIDA}(tipo_transporte, dia_transporte);"
        )
        con.commit()

    print(f"Tabla '{TABLA_SALIDA}' actualizada con éxito:")
    print(f"  Filas: {len(df_features)} | Columnas: {df_features.shape[1]}")
    print(f"  Días de fin de semana largo detectados: {df_features['es_fin_de_semana_largo'].sum()} filas")


if __name__ == "__main__":
    main()