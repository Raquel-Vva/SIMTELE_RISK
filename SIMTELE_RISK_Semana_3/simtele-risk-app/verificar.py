"""Verificación local de SIMTELE-RISK. No modifica ni regenera la base de datos."""
import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DB = ROOT / "database" / "simtele_risk.db"
RESULTS = ROOT / "backend" / "results.json"

def main():
    if not DB.is_file() or not RESULTS.is_file():
        raise SystemExit("Faltan database/simtele_risk.db o backend/results.json")
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    expected = {"NORMAL", "ESTRES", "MAL_CONDICIONADO"}
    for module in ("modulo1", "modulo2", "modulo3", "modulo4", "lineales"):
        if set(data[module]) != expected:
            raise SystemExit(f"Escenarios incompletos en {module}")
    con = sqlite3.connect(DB)
    try:
        con.execute("PRAGMA foreign_keys=ON")
        counts = {}
        for table in ("caso_estudio", "escenario", "simulacion",
                      "ejecucion_metodo", "iteracion_resultado", "resultado_resumen"):
            counts[table] = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        if counts["caso_estudio"] != 5 or counts["escenario"] != 15:
            raise SystemExit(f"Casos/escenarios inesperados: {counts}")
        if counts["simulacion"] < 15 or counts["ejecucion_metodo"] == 0:
            raise SystemExit(f"No hay persistencia suficiente: {counts}")
        sim_id = con.execute("SELECT id FROM simulacion ORDER BY id DESC LIMIT 1").fetchone()[0]
        row = con.execute("""
            SELECT c.nombre, e.tipo, e.parametros_json
            FROM simulacion s
            JOIN escenario e ON e.id=s.escenario_id
            JOIN caso_estudio c ON c.id=e.caso_id
            WHERE s.id=?
        """, (sim_id,)).fetchone()
        if row is None:
            raise SystemExit("No se pudo recuperar la simulación de prueba")
        methods = con.execute(
            "SELECT COUNT(*) FROM ejecucion_metodo WHERE simulacion_id=?", (sim_id,)
        ).fetchone()[0]
        if methods == 0:
            raise SystemExit("La simulación recuperada no tiene métodos asociados")
        print("VERIFICACIÓN CORRECTA")
        for key, value in counts.items():
            print(f"{key}: {value}")
        print(f"Recuperación: id={sim_id}, caso={row[0]}, escenario={row[1]}, métodos={methods}")
    finally:
        con.close()

if __name__ == "__main__":
    main()
