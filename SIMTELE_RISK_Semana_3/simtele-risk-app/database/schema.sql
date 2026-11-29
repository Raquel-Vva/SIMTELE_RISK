-- ============================================================
-- SIMTELE-RISK · Esquema relacional (6 tablas) — SQLite
-- Persistencia completa: guardar -> reiniciar -> recuperar -> reproducir
-- ============================================================
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS caso_estudio (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,      -- PostgreSQL: SERIAL PRIMARY KEY
    nombre          VARCHAR(80)  NOT NULL UNIQUE,
    modelo_version  VARCHAR(20)  NOT NULL DEFAULT '1.0'
);

CREATE TABLE IF NOT EXISTS escenario (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    caso_id         INTEGER NOT NULL REFERENCES caso_estudio(id) ON DELETE CASCADE,
    tipo            VARCHAR(20) NOT NULL CHECK (tipo IN ('NORMAL','ESTRES','MAL_CONDICIONADO')),
    parametros_json TEXT NOT NULL,                          -- parámetros físicos y numéricos (reproducibilidad)
    fuente_datos    VARCHAR(120) NOT NULL DEFAULT 'sintetica (semilla 2026)',
    UNIQUE (caso_id, tipo)
);

CREATE TABLE IF NOT EXISTS simulacion (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    escenario_id    INTEGER NOT NULL REFERENCES escenario(id) ON DELETE CASCADE,
    fecha           TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    equipo_usuario  VARCHAR(80) NOT NULL,
    estado          VARCHAR(20) NOT NULL DEFAULT 'completada'
);

CREATE TABLE IF NOT EXISTS ejecucion_metodo (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    simulacion_id   INTEGER NOT NULL REFERENCES simulacion(id) ON DELETE CASCADE,
    metodo          VARCHAR(40) NOT NULL,                   -- Jacobi, Gauss-Seidel, LU, CG, RK2, RK4, ...
    tolerancia      FLOAT,
    paso            FLOAT,
    max_iter        INTEGER,
    convergio       BOOLEAN NOT NULL,
    tiempo_ms       FLOAT
);

CREATE TABLE IF NOT EXISTS iteracion_resultado (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    ejecucion_id     INTEGER NOT NULL REFERENCES ejecucion_metodo(id) ON DELETE CASCADE,
    numero           INTEGER NOT NULL,
    aproximacion_json TEXT NOT NULL,
    residual         FLOAT,
    error_abs        FLOAT,
    error_rel        FLOAT,
    UNIQUE (ejecucion_id, numero)
);

CREATE TABLE IF NOT EXISTS resultado_resumen (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    ejecucion_id       INTEGER NOT NULL REFERENCES ejecucion_metodo(id) ON DELETE CASCADE,
    referencia         TEXT,                                -- solución exacta o de referencia
    valor_json         TEXT NOT NULL,
    metrica_error_json TEXT,                                -- Ea, Er, Ep, ||r||, kappa
    interpretacion     TEXT
);

CREATE INDEX IF NOT EXISTS idx_escenario_caso    ON escenario(caso_id);
CREATE INDEX IF NOT EXISTS idx_simulacion_esc    ON simulacion(escenario_id);
CREATE INDEX IF NOT EXISTS idx_ejecucion_sim     ON ejecucion_metodo(simulacion_id);
CREATE INDEX IF NOT EXISTS idx_iteracion_ejec    ON iteracion_resultado(ejecucion_id);
CREATE INDEX IF NOT EXISTS idx_resumen_ejec      ON resultado_resumen(ejecucion_id);

-- Cuatro módulos físicos y un caso transversal de sistemas lineales.
INSERT OR IGNORE INTO caso_estudio (nombre) VALUES
 ('Detención de emergencia de cabinas'),
 ('Deterioro mecánico y mantenimiento'),
 ('Oscilaciones por viento en el tramo de cable'),
 ('Reconstrucción de señales de sensores'),
 ('Sistemas lineales transversales');
