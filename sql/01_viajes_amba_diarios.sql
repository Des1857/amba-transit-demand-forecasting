DROP TABLE IF EXISTS viajes_amba_diarios;

CREATE TABLE viajes_amba_diarios AS
SELECT
    dia_transporte,
    tipo_transporte,
    SUM(cantidad) AS total_viajes,
    MAX(dato_preliminar) AS dato_preliminar
FROM viajes
WHERE amba = 'SI'
  AND dia_transporte >= '2022-01-01'
GROUP BY dia_transporte, tipo_transporte
ORDER BY dia_transporte, tipo_transporte;

CREATE INDEX idx_amba_fecha ON viajes_amba_diarios(dia_transporte);