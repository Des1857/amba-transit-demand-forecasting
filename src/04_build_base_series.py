import sqlite3
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "data" / "processed" / "sube.db"
SQL_PATH = ROOT_DIR / "sql" / "02_serie_base.sql"

conn = sqlite3.connect(DB_PATH)
conn.executescript(SQL_PATH.read_text(encoding="utf-8"))

df = pd.read_sql_query("SELECT * FROM serie_amba_base;", conn)
df["es_imputado"] = df["total_viajes"].isna().astype(int)

# Imputar los 2 días faltantes con la mediana de domingos/feriados recientes del mismo modo
for idx, row in df[df["total_viajes"].isna()].iterrows():
    ref = df[
        (df["tipo_transporte"] == row["tipo_transporte"])
        & (df["dia_transporte"] < row["dia_transporte"])
        & (df["dia_transporte"] >= "2026-10-01")
        & ((df["dia_semana"] == 6) | (df["es_feriado"] == 1))
        & (df["total_viajes"].notna())
    ]["total_viajes"]
    df.loc[idx, "total_viajes"] = round(ref.median())

df["total_viajes"] = df["total_viajes"].astype(int)
df.to_sql("serie_amba_base", conn, if_exists="replace", index=False)
conn.execute("CREATE INDEX idx_serie_modo_fecha ON serie_amba_base(tipo_transporte, dia_transporte);")
conn.commit()

print("Total de filas:", len(df), "| Nulos restantes:", df["total_viajes"].isna().sum())
print("\nFilas imputadas:")
print(df[df["es_imputado"] == 1][["dia_transporte", "tipo_transporte", "nombre_feriado", "total_viajes"]])

conn.close()