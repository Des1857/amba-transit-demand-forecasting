DROP TABLE IF EXISTS serie_amba_base;

CREATE TABLE serie_amba_base AS
WITH modos AS (
    SELECT DISTINCT tipo_transporte FROM viajes_amba_diarios
)
SELECT
    c.dia_transporte,
    m.tipo_transporte,
    c.anio,
    c.mes,
    c.dia_mes,
    c.dia_semana,
    c.es_fin_de_semana,
    c.es_feriado,
    c.nombre_feriado,
    c.es_vacaciones_invierno,
    c.es_verano,
    -- Marca el inicio de convivencia con medios de pago sin contacto (fuera de SUBE)
    CASE
        WHEN m.tipo_transporte = 'SUBTE' AND c.dia_transporte >= '2024-12-01' THEN 1
        WHEN m.tipo_transporte = 'COLECTIVO' AND c.dia_transporte >= '2025-05-01' THEN 1
        ELSE 0
    END AS pago_abierto_activo,
    v.total_viajes,
    COALESCE(v.dato_preliminar, 'FALTANTE') AS estado_dato
FROM calendario c
CROSS JOIN modos m
LEFT JOIN viajes_amba_diarios v
    ON c.dia_transporte = v.dia_transporte
   AND m.tipo_transporte = v.tipo_transporte
ORDER BY m.tipo_transporte, c.dia_transporte;

CREATE INDEX idx_serie_modo_fecha ON serie_amba_base(tipo_transporte, dia_transporte);