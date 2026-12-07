"""Descarga IPC GBA (INDEC), calcula la tarifa real y genera serie_amba_modelo.

Uso (desde la raíz del proyecto):  python -u src/05_load_tarifas_indec.py
"""
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pandas as pd
import requests

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "sube.db"
API_URL = "https://apis.datos.gob.ar/series/api/series/"
HEADERS = {"User-Agent": "Mozilla/5.0 (proyecto-demanda-amba)"}
TABLA_BASE = "serie_amba_base"
TABLA_FINAL = "serie_amba_modelo"

# IPC GBA, base dic-2016 = 100, mensual
SERIES = {
    "ipc_ng_gba": "145.3_INGGBAGBA_DICI_M_10",
    "ipc_transporte_gba": "146.3_ITRANSPGBA_DICI_M_18",
}

# Se bajan meses previos a 2022 para poder construir los rezagos
INICIO_DESCARGA = "2021-11-01"
MES_BASE = pd.Period("2022-01", freq="M")


def descargar(series: dict) -> pd.DataFrame:
    """Devuelve un DataFrame mensual indexado por período, una columna por serie."""
    params = {
        "ids": ",".join(series.values()),
        "start_date": INICIO_DESCARGA,
        "format": "json",
        "metadata": "full",
        "limit": 1000,
    }
    r = requests.get(API_URL, params=params, headers=HEADERS, timeout=60)
    if not r.ok:
        raise RuntimeError(f"La API respondió {r.status_code}: {r.text[:300]}")
    payload = r.json()

    # meta[0] describe el eje temporal; luego va una entrada por serie
    for nombre, meta in zip(series, payload.get("meta", [])[1:]):
        campo = meta.get("field", {})
        print(f"  {nombre:28s} {campo.get('id')} | {campo.get('units')} | {campo.get('description')}")

    df = pd.DataFrame(payload["data"], columns=["fecha", *series])
    df.index = pd.PeriodIndex(pd.to_datetime(df.pop("fecha")), freq="M", name="anio_mes")
    return df.astype(float)


def construir_indices(ipc: pd.DataFrame, ultimo_mes: pd.Period) -> pd.DataFrame:
    requeridas = ["ipc_ng_gba", "ipc_transporte_gba"]
    publicados = ipc.dropna(subset=requeridas)
    if publicados.empty or MES_BASE not in publicados.index:
        raise RuntimeError("No hay dato de Enero 2022 para ambas series.")
    ultimo_publicado = publicados.index.max()

    meses = pd.period_range(ipc.index.min(), max(ultimo_mes, ultimo_publicado),
                            freq="M", name="anio_mes")
    m = ipc.reindex(meses)

    huecos = m.loc[MES_BASE:ultimo_publicado, requeridas].isna().any(axis=1)
    if huecos.any():
        raise RuntimeError(f"Huecos intermedios en el IPC: {list(huecos[huecos].index.astype(str))}")

    m["ipc_imputado"] = (m.index > ultimo_publicado).astype(int)
    # Ambas series se cortan en el último mes común: mezclar un nivel general nuevo
    # con un transporte repetido distorsionaría el índice
    m.loc[m.index > ultimo_publicado, list(SERIES)] = float("nan")
    m[list(SERIES)] = m[list(SERIES)].ffill()

    for nombre in SERIES:
        print(f"  {nombre}: datos hasta {ipc[nombre].last_valid_index()}")

    relativo = m["ipc_transporte_gba"] / m["ipc_ng_gba"]
    m["indice_tarifa_real"] = relativo / relativo.loc[MES_BASE] * 100
    # Rezago de 2 meses para pronosticar sin usar datos aún no publicados
    m["indice_tarifa_real_lag2m"] = m["indice_tarifa_real"].shift(2)

    print(f"  Último mes común: {ultimo_publicado}")
    return m


def main() -> None:
    print(f"Inicio. Base de datos: {DB_PATH}", flush=True)
    if not DB_PATH.exists():
        raise FileNotFoundError(f"No existe {DB_PATH}")

    with closing(sqlite3.connect(DB_PATH)) as con:
        base = pd.read_sql(f"SELECT * FROM {TABLA_BASE}", con)

    col_fecha = next((c for c in ("fecha", "fecha_transporte", "dia_transporte",
                                  "indice_tiempo", "date") if c in base.columns), None)
    if col_fecha is None:
        raise KeyError(f"No encuentro la columna de fecha. Columnas: {list(base.columns)}")
    anio_mes = pd.to_datetime(base[col_fecha]).dt.to_period("M")
    print(f"{TABLA_BASE}: {len(base)} filas, hasta {anio_mes.max()}")

    print("Descargando series...")
    ipc = descargar(SERIES)
    mensual = construir_indices(ipc, anio_mes.max())

    # Permite que la tabla base ya traiga columnas homónimas sin duplicarlas
    base = base.drop(columns=[c for c in [*mensual.columns, "anio_mes"] if c in base.columns])
    final = base.assign(anio_mes=anio_mes).merge(
        mensual, left_on="anio_mes", right_index=True, how="left", validate="many_to_one"
    )
    final["anio_mes"] = final["anio_mes"].astype(str)

    # Validaciones antes de escribir
    assert len(final) == len(base), "El cruce cambió la cantidad de filas"
    criticas = ["ipc_ng_gba", "ipc_transporte_gba", "indice_tarifa_real"]
    nulos = final[criticas].isna().sum()
    assert nulos.sum() == 0, f"Hay nulos tras el cruce:\n{nulos}"

    with closing(sqlite3.connect(DB_PATH)) as con:
        final.to_sql(TABLA_FINAL, con, if_exists="replace", index=False)
        con.commit()
        filas = con.execute(f"SELECT COUNT(*) FROM {TABLA_FINAL}").fetchone()[0]

    print("\n===== RESUMEN DE VALIDACIÓN =====")
    print(f"Tabla {TABLA_FINAL}: {filas} filas, {final.shape[1]} columnas")
    print(f"Rango: {final[col_fecha].min()} -> {final[col_fecha].max()}")
    print(f"Filas con IPC imputado (ffill): {int(final['ipc_imputado'].sum())}")
    print("Nulos en columnas nuevas:")
    print(final[list(mensual.columns)].isna().sum().to_string())
    resumen = final.drop_duplicates("anio_mes").sort_values("anio_mes").set_index("anio_mes")
    resumen = resumen[[*criticas, "ipc_imputado"]]
    print("\nPrimeros meses:\n", resumen.head(3).round(2).to_string())
    print("\nÚltimos meses:\n", resumen.tail(4).round(2).to_string())
    print("\nOK")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)