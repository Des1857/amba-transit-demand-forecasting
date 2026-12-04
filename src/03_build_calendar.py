import sqlite3
from pathlib import Path
import pandas as pd
import holidays

ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "data" / "processed" / "sube.db"


def build_calendar():
    fechas = pd.date_range("2022-01-01", "2026-12-02", freq="D")
    ar_holidays = holidays.country_holidays("AR", years=range(2022, 2027))

    df_cal = pd.DataFrame({"dia_transporte": fechas.strftime("%Y-%m-%d")})
    df_cal["anio"] = fechas.year
    df_cal["mes"] = fechas.month
    df_cal["dia_mes"] = fechas.day
    df_cal["dia_semana"] = fechas.dayofweek  # 0=Lunes ... 6=Domingo
    df_cal["es_fin_de_semana"] = (fechas.dayofweek >= 5).astype(int)
    df_cal["nombre_feriado"] = [ar_holidays.get(d.date()) for d in fechas]
    df_cal["es_feriado"] = df_cal["nombre_feriado"].notna().astype(int)

    # Receso escolar de invierno aproximado (segunda quincena de julio en AMBA)
    df_cal["es_vacaciones_invierno"] = (
        (fechas.month == 7) & (fechas.day >= 15) & (fechas.day <= 31)
    ).astype(int)
    df_cal["es_verano"] = fechas.month.isin([1, 2]).astype(int)

    conn = sqlite3.connect(DB_PATH)
    df_cal.to_sql("calendario", conn, if_exists="replace", index=False)
    conn.execute("CREATE INDEX idx_cal_fecha ON calendario(dia_transporte);")
    conn.commit()
    conn.close()

    print(f"Tabla 'calendario' creada con {len(df_cal)} días.")
    print(df_cal[df_cal["es_feriado"] == 1].tail(8))


if __name__ == "__main__":
    build_calendar()