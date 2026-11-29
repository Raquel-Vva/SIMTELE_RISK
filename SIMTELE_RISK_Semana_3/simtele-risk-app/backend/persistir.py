"""Persistencia SQLite para simulaciones SIMTELE-RISK."""
from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "database" / "simtele_risk.db"
SCHEMA_PATH = ROOT / "database" / "schema.sql"

CASOS = {
    "modulo1": "Detención de emergencia de cabinas",
    "modulo2": "Deterioro mecánico y mantenimiento",
    "modulo3": "Oscilaciones por viento en el tramo de cable",
    "modulo4": "Reconstrucción de señales de sensores",
    "lineales": "Sistemas lineales transversales",
}

PARAMETROS = {
    "modulo1": ("v0", "a0", "k", "t_reaccion", "h"),
    "modulo2": ("n_puntos", "sigma", "tol", "coef_estimados_tau", "coef_verdaderos_tau"),
    "modulo3": ("m", "k", "c", "zeta", "viento_kmh", "h", "T", "F0_N", "Omega_rad_s"),
    "modulo4": ("funcion", "n_nodos", "n_faltantes", "ruido", "t_faltantes"),
    "lineales": ("A", "b", "tol", "kappa_inf", "kappa_2", "amplificacion_observada"),
}


def _normalizar(valor: Any) -> Any:
    """Convierte valores NumPy y no finitos a JSON estándar."""
    if isinstance(valor, dict):
        return {str(k): _normalizar(v) for k, v in valor.items()}
    if isinstance(valor, (list, tuple)):
        return [_normalizar(v) for v in valor]
    if hasattr(valor, "tolist"):
        return _normalizar(valor.tolist())
    if hasattr(valor, "item"):
        return _normalizar(valor.item())
    if isinstance(valor, float) and not math.isfinite(valor):
        return None
    return valor


def _json(valor: Any) -> str:
    return json.dumps(_normalizar(valor), ensure_ascii=False, allow_nan=False)


def _connect(db_path: str | Path = DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def inicializar_bd(db_path: str | Path = DB_PATH) -> str:
    """Crea la base y aplica schema.sql de forma idempotente, sin borrar datos."""
    if not SCHEMA_PATH.is_file():
        raise FileNotFoundError(f"No se encontró el esquema SQLite: {SCHEMA_PATH}")
    connection = _connect(db_path)
    try:
        connection.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        connection.commit()
    finally:
        connection.close()
    return str(Path(db_path).resolve())


def _metodos(resultado: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    records: list[tuple[str, dict[str, Any]]] = []
    for section in ("metodos", "raices", "raices_h"):
        values = resultado.get(section)
        if isinstance(values, dict):
            records.extend((str(name), value) for name, value in values.items() if isinstance(value, dict))
        elif isinstance(values, list):
            records.extend(
                (str(value.get("metodo", f"metodo_{index + 1}")), value)
                for index, value in enumerate(values)
                if isinstance(value, dict)
            )
    return records


def _metricas(resultado: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "residual", "error_abs", "error_rel", "error_pct", "error_vs_ref",
        "err_abs_max", "err_rel_max_pct", "err_t_abs", "err_t_rel_pct",
        "err_d_abs", "err_d_rel_pct", "iteraciones", "iter",
        "convergio", "estable", "tiempo_ms",
    )
    return {key: resultado[key] for key in keys if key in resultado}


def _iteraciones(resultado: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    historial = resultado.get("historial")
    if isinstance(historial, list):
        for index, item in enumerate(historial, 1):
            if isinstance(item, dict):
                rows.append({
                    "numero": index,
                    "aproximacion": item.get("x"),
                    "residual": item.get("residual"),
                    "error_abs": item.get("error_abs"),
                    "error_rel": item.get("error_rel"),
                })

    residuals = resultado.get("historial_residual")
    if isinstance(residuals, list):
        errors = resultado.get("historial_error", [])
        vectors = resultado.get("historial_x", [])
        for index, residual in enumerate(residuals, 1):
            rows.append({
                "numero": index,
                "aproximacion": vectors[index - 1] if index <= len(vectors) else None,
                "residual": residual,
                "error_abs": errors[index - 1] if index <= len(errors) else None,
            })

    serie = resultado.get("serie")
    if isinstance(serie, dict):
        eje = serie.get("t")
        valor_key = next((key for key in ("v", "x", "y") if isinstance(serie.get(key), list)), None)
        if isinstance(eje, list) and valor_key:
            for index, (x, y) in enumerate(zip(eje, serie[valor_key]), 1):
                rows.append({
                    "numero": index,
                    "aproximacion": {"t": x, valor_key: y},
                    "residual": None,
                    "error_abs": None,
                })
    return rows


def _guardar_ejecucion(
    connection: sqlite3.Connection,
    simulacion_id: int,
    metodo: str,
    resultado: dict[str, Any],
    *,
    snapshot: bool = False,
) -> int:
    execution_id = connection.execute(
        """INSERT INTO ejecucion_metodo
           (simulacion_id, metodo, tolerancia, paso, max_iter, convergio, tiempo_ms)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (
            simulacion_id,
            metodo[:40],
            resultado.get("tol", resultado.get("tolerancia")),
            resultado.get("h", resultado.get("paso")),
            resultado.get("max_iter"),
            int(bool(resultado.get("convergio", resultado.get("estable", True)))),
            resultado.get("tiempo_ms"),
        ),
    ).lastrowid
    assert execution_id is not None
    metrics = _metricas(resultado)
    connection.execute(
        """INSERT INTO resultado_resumen
           (ejecucion_id, referencia, valor_json, metrica_error_json, interpretacion)
           VALUES (?, ?, ?, ?, ?)""",
        (
            execution_id,
            "snapshot_completo" if snapshot else None,
            _json(resultado),
            _json(metrics),
            resultado.get("interpretacion"),
        ),
    )
    for item in _iteraciones(resultado):
        connection.execute(
            """INSERT INTO iteracion_resultado
               (ejecucion_id, numero, aproximacion_json, residual, error_abs, error_rel)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                execution_id,
                item["numero"],
                _json(item["aproximacion"]),
                item["residual"],
                item["error_abs"],
                item.get("error_rel"),
            ),
        )
    return int(execution_id)


def guardar_simulacion(
    resultado: dict[str, Any],
    modulo: str,
    escenario: str,
    equipo_usuario: str = "local",
    db_path: str | Path = DB_PATH,
) -> int:
    """Guarda el snapshot completo, parámetros, métricas e iteraciones y retorna el ID."""
    if modulo not in CASOS:
        raise ValueError(f"Módulo no reconocido: {modulo}")
    if escenario not in ("NORMAL", "ESTRES", "MAL_CONDICIONADO"):
        raise ValueError(f"Escenario no reconocido: {escenario}")

    database = Path(db_path)
    inicializar_bd(database)
    connection = _connect(database)
    try:
        case_id = connection.execute(
            "SELECT id FROM caso_estudio WHERE nombre = ?", (CASOS[modulo],)
        ).fetchone()
        if case_id is None:
            raise RuntimeError(f"No existe el caso de estudio requerido: {CASOS[modulo]}")
        parameters = {key: resultado[key] for key in PARAMETROS[modulo] if key in resultado}
        parameter_json = _json({"modulo": modulo, "escenario": escenario, "parametros": parameters})
        scenario_row = connection.execute(
            "SELECT id FROM escenario WHERE caso_id = ? AND tipo = ?",
            (case_id["id"], escenario),
        ).fetchone()
        if scenario_row is None:
            scenario_id = connection.execute(
                """INSERT INTO escenario (caso_id, tipo, parametros_json)
                   VALUES (?, ?, ?)""",
                (case_id["id"], escenario, parameter_json),
            ).lastrowid
        else:
            scenario_id = scenario_row["id"]
            connection.execute(
                "UPDATE escenario SET parametros_json = ? WHERE id = ?",
                (parameter_json, scenario_id),
            )
        simulation_id = connection.execute(
            "INSERT INTO simulacion (escenario_id, equipo_usuario) VALUES (?, ?)",
            (scenario_id, equipo_usuario),
        ).lastrowid
        assert simulation_id is not None

        _guardar_ejecucion(connection, simulation_id, "SIMULACION_COMPLETA", resultado, snapshot=True)
        for method_name, method_result in _metodos(resultado):
            _guardar_ejecucion(connection, simulation_id, method_name, method_result)
        connection.commit()
        return int(simulation_id)
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def guardar_resultados_completos(resultados: dict[str, Any], equipo_usuario: str = "local") -> list[int]:
    """Guarda los cuatro módulos y el comparativo lineal para sus tres escenarios."""
    ids: list[int] = []
    for modulo in ("modulo1", "modulo2", "modulo3", "modulo4", "lineales"):
        for escenario, payload in resultados[modulo].items():
            ids.append(guardar_simulacion(payload, modulo, escenario, equipo_usuario))
    return ids


def recuperar_simulacion(simulacion_id: int, db_path: str | Path = DB_PATH) -> dict[str, Any]:
    """Recupera parámetros, resultados y métricas guardados; no ejecuta cálculos."""
    connection = _connect(db_path)
    try:
        row = connection.execute(
            """SELECT s.id, s.fecha, s.equipo_usuario, s.estado, e.tipo, e.parametros_json,
                      c.nombre AS modulo
               FROM simulacion s
               JOIN escenario e ON e.id = s.escenario_id
               JOIN caso_estudio c ON c.id = e.caso_id
               WHERE s.id = ?""",
            (simulacion_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"No existe la simulación con id={simulacion_id}")

        executions = connection.execute(
            """SELECT x.id, x.metodo, x.tolerancia, x.paso, x.max_iter, x.convergio, x.tiempo_ms,
                      r.referencia, r.valor_json, r.metrica_error_json, r.interpretacion
               FROM ejecucion_metodo x
               LEFT JOIN resultado_resumen r ON r.ejecucion_id = x.id
               WHERE x.simulacion_id = ? ORDER BY x.id""",
            (simulacion_id,),
        ).fetchall()
        snapshot: dict[str, Any] | None = None
        methods: list[dict[str, Any]] = []
        for execution in executions:
            value = json.loads(execution["valor_json"]) if execution["valor_json"] else None
            if execution["referencia"] == "snapshot_completo":
                snapshot = value
                continue
            iterations = connection.execute(
                """SELECT numero, aproximacion_json, residual, error_abs, error_rel
                   FROM iteracion_resultado WHERE ejecucion_id = ? ORDER BY numero""",
                (execution["id"],),
            ).fetchall()
            methods.append({
                "metodo": execution["metodo"],
                "parametros": {
                    "tolerancia": execution["tolerancia"],
                    "paso": execution["paso"],
                    "max_iter": execution["max_iter"],
                },
                "convergio": bool(execution["convergio"]),
                "tiempo_ms": execution["tiempo_ms"],
                "metricas_error": json.loads(execution["metrica_error_json"] or "{}"),
                "resultado": value,
                "iteraciones": [
                    {
                        "numero": item["numero"],
                        "aproximacion": json.loads(item["aproximacion_json"]),
                        "residual": item["residual"],
                        "error_abs": item["error_abs"],
                        "error_rel": item["error_rel"],
                    }
                    for item in iterations
                ],
            })
        if snapshot is None:
            raise RuntimeError(f"La simulación {simulacion_id} no contiene su resultado completo")
        return {
            "simulacion_id": row["id"],
            "fecha": row["fecha"],
            "equipo_usuario": row["equipo_usuario"],
            "estado": row["estado"],
            "modulo": row["modulo"],
            "escenario": row["tipo"],
            "parametros": json.loads(row["parametros_json"]),
            "resultado": snapshot,
            "metodos": methods,
        }
    finally:
        connection.close()


def listar_simulaciones(db_path: str | Path = DB_PATH) -> list[dict[str, Any]]:
    """Devuelve el índice del historial para que el frontend lo presente."""
    if not Path(db_path).is_file():
        return []
    connection = _connect(db_path)
    try:
        rows = connection.execute(
            """SELECT s.id AS simulacion_id, s.fecha, s.equipo_usuario, s.estado,
                      e.tipo AS escenario, c.nombre AS modulo
               FROM simulacion s
               JOIN escenario e ON e.id = s.escenario_id
               JOIN caso_estudio c ON c.id = e.caso_id
               ORDER BY s.id DESC"""
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()


if __name__ == "__main__":
    database_path = inicializar_bd()
    print(f"Base SQLite lista: {database_path}")
    saved = listar_simulaciones()
    if saved:
        recovered = recuperar_simulacion(saved[0]["simulacion_id"])
        print(
            f"Recuperación verificada: simulación {recovered['simulacion_id']} "
            f"({recovered['modulo']} / {recovered['escenario']})"
        )
    else:
        print("No hay simulaciones guardadas. Ejecuta backend/run_experiments.py para generarlas.")
