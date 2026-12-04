import sqlite3
from pathlib import Path
import pandas as pd

cwd = Path.cwd().resolve()
ROOT_DIR = cwd if (cwd / "data").exists() else cwd.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
DB_PATH = ROOT_DIR / "data" / "processed" / "sube.db"

def load_data():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE viajes (
            dia_transporte TEXT NOT NULL,
            nombre_empresa TEXT NOT NULL,
            linea TEXT NOT NULL,
            amba TEXT NOT NULL,
            tipo_transporte TEXT NOT NULL,
            jurisdiccion TEXT,
            provincia TEXT,
            municipio TEXT,
            cantidad INTEGER NOT NULL,
            dato_preliminar TEXT NOT NULL
        );
    """)

    for csv_file in sorted(RAW_DIR.glob("*.csv")):
        print(f"Cargando {csv_file.name}...")
        for chunk in pd.read_csv(csv_file, chunksize=100_000, low_memory=False):
            chunk.columns = [c.lower() for c in chunk.columns]
            chunk.to_sql("viajes", conn, if_exists="append", index=False)

    print("Creando índices...")
    cursor.execute("CREATE INDEX idx_fecha_amba ON viajes(dia_transporte, amba);")
    cursor.execute("CREATE INDEX idx_transporte ON viajes(tipo_transporte);")

    conn.commit()
    conn.close()
    print(f"Listo. Base creada en {DB_PATH}")


if __name__ == "__main__":
    load_data()