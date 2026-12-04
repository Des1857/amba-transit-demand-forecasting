import sqlite3
from pathlib import Path
import pandas as pd

# Anclado directo a la carpeta Sube/ desde src/
ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "data" / "processed" / "sube.db"
SQL_PATH = ROOT_DIR / "sql" / "01_viajes_amba_diarios.sql"

conn = sqlite3.connect(DB_PATH)
conn.executescript(SQL_PATH.read_text(encoding="utf-8"))

resumen = pd.read_sql_query("""
    SELECT
        tipo_transporte,
        MIN(dia_transporte) AS fecha_inicio,
        MAX(dia_transporte) AS fecha_fin,
        COUNT(*) AS dias_registrados,
        SUM(total_viajes) AS viajes_acumulados
    FROM viajes_amba_diarios
    GROUP BY tipo_transporte;
""", conn)

conn.close()
print(resumen)