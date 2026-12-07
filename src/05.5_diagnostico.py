"""Diagnóstico de solo lectura: cobertura de las series IPC y fechas de la tabla base."""
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd
import requests

API = "https://apis.datos.gob.ar/series/api/"
HEADERS = {"User-Agent": "Mozilla/5.0 (proyecto-demanda-amba)"}
IDS = ["101.1_I2NG_2016_M_22", "101.1_I2TC_2016_M_19",
       "104.1_I2SH_2016_M_26", "145.3_INGGBAGBA_DICI_M_10"]


def get(ruta, **params):
    r = requests.get(API + ruta, params=params, headers=HEADERS, timeout=60)
    r.raise_for_status()
    return r.json()


print("=== 1. Cobertura real de cada serie ===")
for i in IDS:
    try:
        filas = get("series/", ids=i, format="json", limit=1000)["data"]
        con_dato = [f for f in filas if f[1] is not None]
        if con_dato:
            print(f"{i}: {con_dato[0][0]} -> {con_dato[-1][0]} "
                  f"({len(con_dato)} datos, último valor {con_dato[-1][1]})")
        else:
            print(f"{i}: sin datos ({len(filas)} filas)")
    except Exception as e:
        print(f"{i}: ERROR {e}")

print("\n=== 2. Candidatas de Transporte GBA en el buscador ===")
vistas = set()
for consulta in ("transporte GBA", "transporte Gran Buenos Aires"):
    try:
        for item in get("search/", q=consulta, limit=100)["data"]:
            c = item["field"]
            desc = c.get("description") or ""
            es_gba = "GBA" in desc or "Gran Buenos Aires" in desc
            if c["id"] not in vistas and es_gba and "ransporte" in desc and "IPC" in desc:
                vistas.add(c["id"])
                print(f"{c['id']} | {c.get('time_index_start')} -> {c.get('time_index_end')} "
                      f"| {c.get('units')} | {desc}")
    except Exception as e:
        print(f"{consulta}: ERROR {e}")

print("\n=== 3. Fechas de serie_amba_base ===")
db = Path(__file__).resolve().parents[1] / "data" / "processed" / "sube.db"
with closing(sqlite3.connect(db)) as con:
    base = pd.read_sql("SELECT * FROM serie_amba_base", con)
print("Columnas:", list(base.columns))
col = next((c for c in ("fecha", "fecha_transporte", "dia_transporte",
                        "indice_tiempo", "date") if c in base.columns), None)
if col:
    dia = pd.to_datetime(base[col]).dt.normalize()
    print(f"{dia.min().date()} -> {dia.max().date()} | {dia.nunique()} días distintos")
    conteo = dia.value_counts()
    print("Días con una cantidad de filas distinta de 3:")
    print(conteo[conteo != 3].sort_index().to_string() if (conteo != 3).any() else "ninguno")