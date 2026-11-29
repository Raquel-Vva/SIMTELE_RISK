"""Construye frontend/index.html (autocontenido) a partir de resultados y SQLite."""
import json, os, shutil, sys
import numpy as np
B = os.path.dirname(__file__); R = json.load(open(os.path.join(B, "results.json")))
sys.path.insert(0, B)
from persistir import inicializar_bd, listar_simulaciones, recuperar_simulacion

FE = os.path.join(B, "..", "frontend"); os.makedirs(os.path.join(FE, "img"), exist_ok=True)
for f in os.listdir(os.path.join(B, "..", "figuras")):
    shutil.copy(os.path.join(B, "..", "figuras", f), os.path.join(FE, "img", f))

def fm(v, d=4):
    if v is None: return "—"
    if isinstance(v, bool): return "Sí" if v else "No"
    if isinstance(v, int): return str(v)
    if v == 0: return "0"
    return f"{v:.2e}" if (abs(v) < 1e-3 or abs(v) >= 1e5) else f"{v:.{d}g}"
ESC = ["NORMAL", "ESTRES", "MAL_CONDICIONADO"]
NAV, TEAL, AMB, COR, SL, VIO = "#0B2545", "#12A19A", "#F2A541", "#E4572E", "#5C6B7A", "#6A4C93"
M = []

# ---- Módulo 1
sc = {}
for e in ESC:
    d = R["modulo1"][e]; t = np.linspace(0, max(2.2 * d["t_det_exacto"], 6 if e == "MAL_CONDICIONADO" else 0), 200)
    v0, a0, k = d["v0"], d["a0"], d["k"]
    exact_v = (v0 + a0 / k) * np.exp(-k * t) - a0 / k
    ser = [{"name": "exacta", "color": NAV, "x": t.tolist(), "y": exact_v.tolist(), "w": 3}]
    error_ser = []
    for nm, c, ds in (("RK2", COR, True), ("RK4", TEAL, False)):
        s = d["metodos"][nm]["serie"]; pares = [(x, y) for x, y in zip(s["t"], s["v"]) if y is not None and x <= t[-1] and abs(y) <= 3 * v0]; xs = [p[0] for p in pares]; ys = [p[1] for p in pares]
        ser.append({"name": nm + ("" if d["metodos"][nm]["estable"] else " (inestable)"), "color": c, "x": xs, "y": ys, "dash": ds, "pts": e == "MAL_CONDICIONADO"})
        exact_at_samples = (v0 + a0 / k) * np.exp(-k * np.asarray(xs)) - a0 / k
        error_ser.append({"name": nm, "color": c, "x": xs,
                          "y": np.abs(np.asarray(ys) - exact_at_samples).tolist()})
    rows = [[nm, "Sí" if m["estable"] else "NO (diverge)", fm(m["t_det"]), fm(m["err_t_rel_pct"]) , fm(m["err_d_rel_pct"])] for nm, m in d["metodos"].items()]
    rows += [[nm, "—", fm(r["t"]), "iter = %d" % r["iter"], "error %s" % fm(r["err"])] for nm, r in d["raices"].items()]
    sc[e] = {"kpis": [["Velocidad inicial", f"{v0:g} m/s"], ["Tiempo de detención", f"{d['t_det_exacto']:.3f} s"], ["Distancia de frenado", f"{d['d_frenado_exacta']:.2f} m"],
                      ["Distancia total (con reacción)", f"{d['d_total_exacta']:.2f} m"]],
             "head": ["Método", "¿Estable?", "t_det [s]", "Error rel. t [%]", "Error rel. d [%]"], "rows": rows,
             "series": ser, "errorSeries": error_ser, "errorXl": "t [s]",
             "errorYl": "|v numérica − v exacta| [m/s]", "errorLog": True,
             "xl": "t [s]", "yl": "v(t) [m/s]",
             "note": {"NORMAL": f"Subir v₀ un 10 % aumenta la distancia total {fm(d['sensibilidad_pct']['v0 +10%'], 3)} %; bajar a₀ un 10 % la aumenta {fm(d['sensibilidad_pct']['a0 -10%'], 3)} %.",
                      "ESTRES": "A 12 m/s la distancia total es %.1f m: más del cuádruple que en NORMAL." % d["d_total_exacta"],
                      "MAL_CONDICIONADO": "Con k·h = 2.5, RK2 sale de su región de estabilidad y diverge; RK4 es estable pero su error ronda el %.0f %%. El problema es la configuración del paso, no el modelo." % d["metodos"]["RK4"]["err_t_rel_pct"]}[e]}
M.append({"id": "m1", "n": "01", "title": "Detención de emergencia", "color": TEAL, "icon": "stop",
          "q": "¿Cómo cambian el tiempo y la distancia de detención con la velocidad inicial, la reacción y la desaceleración?",
          "eq": "dx/dt = v,   dv/dt = −(a₀ + k·v)", "tags": ["RK2 / RK4", "Simpson · Romberg", "Newton · Secante"], "sc": sc})

# ---- Módulo 2
sc = {}
for e in ESC:
    d = R["modulo2"][e]; tau = np.array(d["datos"]["tau"]); c = d["coef_estimados_tau"]; cv = d["coef_verdaderos_tau"]; tg = np.linspace(0, 4.2, 120)
    ser = [{"name": "sensores", "color": SL, "x": (tau * 1000).tolist(), "y": d["datos"]["D"], "pts": True, "only_pts": True},
           {"name": "modelo verdadero", "color": NAV, "x": (tg * 1000).tolist(), "y": np.polyval(cv[::-1], tg).tolist(), "w": 3},
           {"name": "ajuste A·x = b", "color": TEAL, "x": (tg * 1000).tolist(), "y": np.polyval(c[::-1], tg).tolist(), "dash": True},
           {"name": "umbral", "color": COR, "x": [0, 4200], "y": [d["umbral_pct"]] * 2, "dash": True}]
    rows = [[m["metodo"], str(m["iteraciones"]), fm(m["convergio"]), fm(m["residual"]), fm(m["error_vs_ref"])] for m in d["metodos"]]
    error_ser = []
    for m in d["metodos"]:
        residuals = [x for x in m["historial_residual"] if x is not None]
        if residuals:
            error_ser.append({"name": m["metodo"], "color": {"Jacobi": COR, "Gauss-Seidel": AMB,
                              "LU (Doolittle)": NAV, "Gradiente Conjugado": TEAL}[m["metodo"]],
                              "x": list(range(1, len(residuals) + 1)), "y": residuals})
    sc[e] = {"kpis": [["κ∞ de la matriz de ajuste", fm(d["kappa_inf"], 3)], ["t crítico estimado", f"{d['raices_h']['Biseccion']['t']:.0f} h"],
                      ["t crítico verdadero", f"{d['t_critico_verdadero_h']:.0f} h"], ["Error en t crítico", f"{d['err_t_critico_h']:.1f} h"]],
             "head": ["Método", "Iteraciones", "¿Convergió?", "‖r‖∞", "Error vs. referencia"], "rows": rows, "series": ser,
             "errorSeries": error_ser, "errorXl": "iteración", "errorYl": "‖r‖∞", "errorLog": True,
             "xl": "t [h]", "yl": "desgaste D [%]",
             "note": {"NORMAL": "Variable centrada en [−1, 1]: la matriz de ajuste queda bien condicionada y los 4 métodos convergen.",
                      "ESTRES": "5× más ruido de sensor y tolerancia 10⁻¹²: la solución se desplaza, pero el t crítico sigue dentro de ~8 h.",
                      "MAL_CONDICIONADO": "Con horas sin escalar κ supera 10⁵: Jacobi diverge y Gauss-Seidel necesita ~15 700 iteraciones."}[e]}
M.append({"id": "m2", "n": "02", "title": "Deterioro y mantenimiento", "color": AMB, "icon": "gear",
          "q": "¿Cuándo el desgaste de poleas o cable alcanza el umbral de inspección y cómo se calibran los parámetros?",
          "eq": "D(t) = D₀ + α·t + β·t² + γ·t³,   A·x = b  (4×4, SPD)", "tags": ["Jacobi · Gauss-Seidel", "LU · Grad. Conjugado", "Bisección · Newton"], "sc": sc})

# ---- Módulo 3
sc = {}
for e in ESC:
    d = R["modulo3"][e]
    ser = [{"name": nm, "color": c, "x": d["metodos"][nm]["serie"]["t"], "y": d["metodos"][nm]["serie"]["x"], "w": 1.6} for nm, c in (("RK2", COR), ("RK4", TEAL))]
    ref_t = np.asarray(d["referencia_forzada"]["t"])
    ref_x = np.asarray(d["referencia_forzada"]["x"])
    error_ser = []
    for nm, color in (("RK2", COR), ("RK4", TEAL)):
        sample = d["metodos"][nm]["serie"]
        sample_t = np.asarray(sample["t"])
        sample_x = np.asarray(sample["x"])
        error_ser.append({"name": nm, "color": color, "x": sample_t.tolist(),
                          "y": np.abs(sample_x - np.interp(sample_t, ref_t, ref_x)).tolist()})
    rows = [[nm, fm(m["err_max_libre_m"]), fm(m["x_max_forzado_m"]), fm(m["integral_abs_x"]["Simpson"], 5)] for nm, m in d["metodos"].items()]
    sc[e] = {"kpis": [["Viento", f"{d['viento_kmh']:g} km/h  ({d['F0_N']:.0f} N)"], ["Amortiguamiento ζ", f"{d['zeta']:g}"], ["ωₙ", f"{d['omega_n']:.3f} rad/s"], ["Amplitud máx. de referencia", f"{d['x_max_ref_m']:.3f} m"]],
             "head": ["Método", "Error máx. (caso libre) [m]", "Amplitud máx. [m]", "∫|x|dt (Simpson)"], "rows": rows, "series": ser,
             "errorSeries": error_ser, "errorXl": "t [s]", "errorYl": "|x numérica − referencia fina| [m]",
             "errorLog": True, "xl": "t [s]", "yl": "x(t) [m]",
             "note": {"NORMAL": "Oscilación de unos 5 cm: operación segura.", "ESTRES": "Viento de 80 km/h en resonancia con ζ = 0.08: la cabina llega a ±2.4 m. Aquí la amortiguación es lo que limita la amplitud.",
                      "MAL_CONDICIONADO": "Casi sin amortiguamiento y h = 0.4 s, RK2 infla artificialmente la amplitud al doble (22.6 m vs 11.7 m de referencia). RK4 se acerca mucho más."}[e]}
M.append({"id": "m3", "n": "03", "title": "Oscilaciones por viento", "color": VIO, "icon": "wave",
          "q": "¿Cómo responde la cabina suspendida a ráfagas y cómo evita la amortiguación la resonancia?",
          "eq": "m·x'' + c·x' + k·x = F_viento(t)", "tags": ["RK2 / RK4", "Trapecio · Simpson", "Romberg"], "sc": sc})

# ---- Módulo 4
sc = {}
for e in ESC:
    d = R["modulo4"][e]; c = d["curva"]
    ser = [{"name": "señal real", "color": NAV, "x": c["t"], "y": c["ref"], "w": 3},
           {"name": "Lagrange / Newton", "color": COR, "x": c["t"], "y": [max(-2.5, min(2.5, v)) for v in c["Lagrange"]], "dash": True},
           {"name": "spline cúbico", "color": TEAL, "x": c["t"], "y": c["Spline sujeto"]},
           {"name": "recibidos", "color": SL, "x": c["nodos_t"], "y": c["nodos_y"], "pts": True, "only_pts": True},
           {"name": "perdidos", "color": AMB, "x": c["perdidos_t"], "y": c["perdidos_y"], "pts": True, "only_pts": True, "big": True}]
    rows = [[nm, fm(m["err_abs_max"]), fm(m["err_rel_max_pct"])] for nm, m in d["metodos"].items()]
    error_ser = []
    for nm, color, key in (("Lagrange", COR, "Lagrange"), ("Newton", AMB, "Newton"),
                           ("Spline natural", VIO, "Spline natural"), ("Spline sujeto", TEAL, "Spline sujeto")):
        error_ser.append({"name": nm, "color": color, "x": c["t"],
                          "y": np.abs(np.asarray(c[key]) - np.asarray(c["ref"])).tolist()})
    sc[e] = {"kpis": [["Nodos de muestreo", str(d["n_nodos"])], ["Puntos perdidos", str(d["n_faltantes"])], ["Ruido del sensor", fm(d["ruido"]) if d["ruido"] else "ninguno"], ["Constante de Lebesgue", fm(d["cond_lebesgue_aprox"], 3)]],
             "head": ["Método", "Error absoluto máx.", "Error relativo máx. [%]"], "rows": rows, "series": ser,
             "errorSeries": error_ser, "errorXl": "t", "errorYl": "|y reconstruida − y real|",
             "errorLog": True, "xl": "t", "yl": "y(t)",
             "note": {"NORMAL": "Con 13 nodos, el polinomio reconstruye con error ~10⁻⁵; los splines, ~5·10⁻³.",
                      "ESTRES": "Cuatro nodos perdidos seguidos: el error crece, pero el polinomio sigue siendo preciso.",
                      "MAL_CONDICIONADO": "Con 31 nodos equiespaciados y ruido 10⁻³, el polinomio amplifica el ruido (error %.0f) y el spline se mantiene en %.2f." % (d["metodos"]["Lagrange"]["err_abs_max"], d["metodos"]["Spline sujeto"]["err_abs_max"])}[e]}
M.append({"id": "m4", "n": "04", "title": "Reconstrucción de señales", "color": COR, "icon": "signal",
          "q": "¿Cómo reconstruir tramos de velocidad o tensión perdidos y medir la distorsión?",
          "eq": "y_ref(t) = sin(t)  →  retirar t_test  →  interpolar", "tags": ["Lagrange · Newton", "Spline natural / sujeto", "Residuos"], "sc": sc})

# ---- Sistemas lineales
LIN = {}
cols = {"Jacobi": COR, "Gauss-Seidel": AMB, "LU (Doolittle)": NAV, "Gradiente Conjugado": TEAL}
for e in ESC:
    d = R["lineales"][e]; ser = []
    for m in d["metodos"]:
        h = [x for x in m["historial_residual"] if x is not None]
        if h: ser.append({"name": m["metodo"], "color": cols[m["metodo"]], "x": list(range(1, len(h) + 1)), "y": [min(max(v, 1e-17), 1e6) for v in h], "w": 2.2})
    rows = [[m["metodo"], str(m["iteraciones"]) if m["metodo"][0] != "L" else "1 (directo)", "Sí" if m["convergio"] else "NO", fm(m["residual"]), fm(m["error_abs"]), fm(m["error_rel"]), fm(m["error_pct"])] for m in d["metodos"]]
    LIN[e] = {"kpis": [["κ∞(A)", fm(d["kappa_inf"], 4)], ["κ₂(A)", fm(d["kappa_2"], 4)], ["Tolerancia", fm(d["tol"])], ["Amplificación observada", fm(d["amplificacion_observada"], 3)]],
              "head": ["Método", "Iteraciones", "¿Convergió?", "‖r‖∞", "Error abs. Eₐ", "Error rel. Eᵣ", "Error % Eₚ"], "rows": rows, "series": ser, "xl": "iteración", "yl": "‖r‖∞", "log": True,
              "xlog": e == "MAL_CONDICIONADO", "A": d["A"], "b": d["b"]}

def compactar_resultado(resultado):
    """Keep scalar and short-list output while leaving full data in SQLite."""
    compact = {}
    for key, value in resultado.items():
        if key in {"metodos", "historial", "historial_x", "historial_error", "historial_residual",
                   "serie", "datos", "curva", "referencia_forzada",
                   "integracion", "raices", "raices_h"}:
            continue
        if isinstance(value, (str, int, float, bool)) or value is None:
            compact[key] = value
        elif isinstance(value, list) and len(value) <= 12:
            compact[key] = value
    return compact


def crear_datos_visor(saved_resultado):
    """Extrae únicamente series útiles, sin recalcular al abrir el visor."""
    visor = {"solution": [], "error": []}

    if isinstance(saved_resultado.get("metodos"), dict):
        for name, method in saved_resultado["metodos"].items():
            if isinstance(method, dict):
                serie = method.get("serie")
                if isinstance(serie, dict) and isinstance(serie.get("t"), list):
                    value_key = next((key for key in ("v", "x", "y") if isinstance(serie.get(key), list)), None)
                    if value_key:
                        visor["solution"].append({
                            "name": name,
                            "color": "#12A19A" if name == "RK4" else "#E4572E",
                            "x": serie["t"],
                            "y": serie[value_key],
                        })
                residual = method.get("residual")
                error_abs = method.get("error_abs")
                error_rel = method.get("error_rel")
                visor["error"].append({
                    "name": name,
                    "residual": residual,
                    "error_abs": error_abs,
                    "error_rel": error_rel,
                    "error_pct": method.get("error_pct"),
                })

    if isinstance(saved_resultado.get("datos"), dict):
        datos = saved_resultado["datos"]
        visor["solution"].append({
            "name": "Datos registrados",
            "color": "#5C6B7A",
            "x": datos.get("tau", []),
            "y": datos.get("D", []),
            "pts": True,
        })

    curve = saved_resultado.get("curva")
    if isinstance(curve, dict):
        if isinstance(curve.get("t"), list):
            for name, key, color in (
                ("Señal real", "ref", "#0B2545"),
                ("Lagrange", "Lagrange", "#E4572E"),
                ("Spline natural", "Spline natural", "#6A4C93"),
                ("Spline sujeto", "Spline sujeto", "#12A19A"),
            ):
                if isinstance(curve.get(key), list):
                    visor["solution"].append({
                        "name": name,
                        "color": color,
                        "x": curve["t"],
                        "y": curve[key],
                    })

    if isinstance(saved_resultado.get("metodos"), list):
        for method in saved_resultado["metodos"]:
            if isinstance(method, dict):
                residuals = method.get("historial_residual")
                if isinstance(residuals, list):
                    visor["error"].append({
                        "name": method.get("metodo", "Método"),
                        "x": list(range(1, len(residuals) + 1)),
                        "y": residuals,
                        "residual": method.get("residual"),
                        "error_abs": method.get("error_abs"),
                        "error_rel": method.get("error_rel"),
                        "error_pct": method.get("error_pct"),
                    })
    return visor


inicializar_bd()
history = []
for item in listar_simulaciones():
    saved = recuperar_simulacion(item["simulacion_id"])
    module_id = {
        "Detención de emergencia de cabinas": "m1",
        "Deterioro mecánico y mantenimiento": "m2",
        "Oscilaciones por viento en el tramo de cable": "m3",
        "Reconstrucción de señales de sensores": "m4",
        "Sistemas lineales transversales": None,
    }.get(saved["modulo"])
    history.append({
        **item,
        "detalle": {
            "parametros": saved["parametros"],
            "resultado": compactar_resultado(saved["resultado"]),
            "metodos": [
                {
                    "metodo": method["metodo"],
                    "aproximacion": compactar_resultado(method["resultado"])
                    if isinstance(method["resultado"], dict) else method["resultado"],
                    "metricas_error": method["metricas_error"],
                    "iteraciones": method["metricas_error"].get("iteraciones", 0),
                    "iteraciones_persistidas": len(method["iteraciones"]),
                }
                for method in saved["metodos"]
            ],
            "visor_module_id": module_id,
            "visor": crear_datos_visor(saved["resultado"]),
        },
    })

DATA = {"modules": M, "lin": LIN, "history": history}
tpl = open(os.path.join(B, "frontend_template.html"), encoding="utf-8").read()
open(os.path.join(FE, "index.html"), "w", encoding="utf-8").write(tpl.replace("/*__DATA__*/", "const DATA = " + json.dumps(DATA, ensure_ascii=False, separators=(",", ":")) + ";"))
print("index.html OK", os.path.getsize(os.path.join(FE, "index.html")) // 1024, "KB")
