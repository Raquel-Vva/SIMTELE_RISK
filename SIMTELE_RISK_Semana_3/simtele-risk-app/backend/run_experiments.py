"""Ejecuta los 4 módulos x 3 escenarios y guarda results.json (reproducible, semilla fija)."""
import json, os, sys, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from errores import *
from sistemas_lineales import jacobi, gauss_seidel, lu_solve, gradiente_conjugado
from metodos_numericos import *

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(2026)
OUT = os.path.join(os.path.dirname(__file__), "results.json")
XS = np.array([1.0, 2.0, -1.0, 2.0])


def lim(v):
    return None if (isinstance(v, float) and not np.isfinite(v)) else v


# ======================= Sistemas lineales =======================
A_NORMAL = np.array([[10, -1, 2, 0], [-1, 11, -1, 3], [2, -1, 10, -1], [0, 3, -1, 8]], float)
A_MAL = 1.0 / (np.arange(1, 5)[:, None] + np.arange(1, 5)[None, :] - 1)  # Hilbert 4x4


def correr_sistema(A, tol, max_iter):
    b = A @ XS
    res = [jacobi(A, b, tol, max_iter, XS), gauss_seidel(A, b, tol, max_iter, XS),
           lu_solve(A, b, XS), gradiente_conjugado(A, b, tol, max_iter, XS)]
    out = []
    for r in res:
        out.append({"metodo": r["metodo"], "iteraciones": r["iteraciones"], "convergio": r["convergio"],
                    "residual": lim(r["residual"]), "error_abs": lim(r["error_abs"]),
                    "error_rel": lim(r["error_rel"]), "error_pct": lim(100 * r["error_rel"]) if np.isfinite(r["error_rel"]) else None,
                    "tiempo_ms": r["tiempo_ms"], "x": [lim(float(v)) for v in r["x"]],
                    "historial_residual": [lim(float(h["residual"])) for h in r["historial"]][:5000],
                    "historial_error": [lim(float(h["error_abs"])) for h in r["historial"]][:5000]})
    # sensibilidad ante perturbación de b (1e-6 relativo)
    db = 1e-6 * np.linalg.norm(b, np.inf) * np.array([1, -1, 1, -1.0])
    x0 = np.linalg.solve(A, b); x1 = np.linalg.solve(A, b + db)
    amp = (np.linalg.norm(x1 - x0, np.inf) / np.linalg.norm(x0, np.inf)) / (np.linalg.norm(db, np.inf) / np.linalg.norm(b, np.inf))
    return {"kappa_inf": condicion(A, np.inf), "kappa_2": condicion(A, 2), "b": b.tolist(),
            "amplificacion_observada": float(amp), "metodos": out}


lineales = {
    "NORMAL": {**correr_sistema(A_NORMAL, 1e-5, 2000), "A": A_NORMAL.tolist(), "tol": 1e-5},
    "ESTRES": {**correr_sistema(A_NORMAL, 1e-9, 2000), "A": A_NORMAL.tolist(), "tol": 1e-9},
    "MAL_CONDICIONADO": {**correr_sistema(A_MAL, 1e-5, 20000), "A": A_MAL.tolist(), "tol": 1e-5},
}

# barrido kappa vs error (matrices SPD con kappa controlado, n=4)
barrido = []
for kap in [1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e8, 1e10]:
    Q, _ = np.linalg.qr(RNG.standard_normal((4, 4)))
    ev = np.geomspace(1.0, kap, 4); Ak = Q @ np.diag(ev) @ Q.T; Ak = (Ak + Ak.T) / 2
    bk = Ak @ XS; fila = {"kappa": kap}
    for nm, r in (("Jacobi", jacobi(Ak, bk, 1e-10, 50000, XS)), ("Gauss-Seidel", gauss_seidel(Ak, bk, 1e-10, 50000, XS)),
                  ("LU", lu_solve(Ak, bk, XS)), ("CG", gradiente_conjugado(Ak, bk, 1e-10, 50000, XS))):
        fila[nm] = lim(r["error_abs"]) if np.isfinite(r["error_abs"]) and r["error_abs"] < 1e6 else None
    barrido.append(fila)

# ======================= Módulo 1: Detención =======================
def modulo1(v0, a0, k, t_r, h, nombre):
    va = lambda t: (v0 + a0 / k) * np.exp(-k * t) - a0 / k
    dva = lambda t: -k * (v0 + a0 / k) * np.exp(-k * t)
    t_det = np.log(1 + k * v0 / a0) / k
    d_frenado = (v0 + a0 / k) * (1 - np.exp(-k * t_det)) / k - a0 * t_det / k
    d_total = v0 * t_r + d_frenado
    F = lambda t, y: np.array([y[1], -(a0 + k * y[1])])
    sal = {"v0": v0, "a0": a0, "k": k, "t_reaccion": t_r, "h": h, "t_det_exacto": t_det,
           "d_frenado_exacta": d_frenado, "d_total_exacta": d_total, "metodos": {}}
    for nm, fn in (("RK2", rk2), ("RK4", rk4)):
        t, Y = fn(F, [0.0, v0], 0.0, max(3 * t_det, 20 * h), h)
        v = Y[:, 1]; vf = bool(np.isfinite(v).all() and np.abs(v).max() < 10 * v0)
        td = dnum = float("nan")
        if vf:
            idx = np.where(v <= 0)[0]
            if len(idx):
                j = idx[0]
                # refinar el paso final con el MISMO método (bisección sobre el tamaño de paso)
                lo, hi = 0.0, h
                for _ in range(80):
                    mid = 0.5 * (lo + hi)
                    _, Ys = fn(F, Y[j - 1], 0.0, mid, mid)
                    if Ys[-1, 1] > 0: lo = mid
                    else: hi = mid
                _, Ys = fn(F, Y[j - 1], 0.0, lo, lo)
                td = t[j - 1] + lo; dnum = float(Ys[-1, 0])
        err_t = abs(t_det - td) if np.isfinite(td) else float("nan")
        err_d = abs(d_frenado - dnum) if np.isfinite(dnum) else float("nan")
        sal["metodos"][nm] = {"estable": bool(vf), "t_det": lim(float(td)), "d_frenado": lim(float(dnum)),
                              "aproximacion": {"t_det": lim(float(td)), "d_frenado": lim(float(dnum))},
                              "iteraciones": max(0, len(t) - 1),
                              "residual": lim(float(np.max(np.abs(v - va(t))))) if vf else None,
                              "error_abs": lim(float(err_d)), "error_rel": lim(float(err_d / d_frenado)),
                              "error_pct": lim(float(100 * err_d / d_frenado)),
                              "err_t_abs": lim(abs(t_det - td)) if np.isfinite(td) else None,
                              "err_t_rel_pct": lim(100 * abs(t_det - td) / t_det) if np.isfinite(td) else None,
                              "err_d_abs": lim(abs(d_frenado - dnum)) if np.isfinite(dnum) else None,
                              "err_d_rel_pct": lim(100 * abs(d_frenado - dnum) / d_frenado) if np.isfinite(dnum) else None}
        sal["metodos"][nm]["serie"] = {"t": t.tolist()[:400], "v": [lim(float(x)) if abs(x) < 1e6 else None for x in v][:400]}
        sal["metodos"][nm]["v_max_abs"] = lim(float(np.max(np.abs(v)))) if np.isfinite(v).all() else None
    # raíces v(t)=0
    br, nb = biseccion(va, 0, 15.0, 1e-10)   # intervalo físico fijo, independiente de la raíz
    nw, nn = newton_raphson(va, dva, 0.0, 1e-10)
    sc, ns = secante(va, 0.0, t_det * 0.5, 1e-10)
    sal["raices"] = {}
    for nm, root, it in (("Biseccion", br, nb), ("Newton-Raphson", nw, nn), ("Secante", sc, ns)):
        sal["raices"][nm] = {
            "t": root, "aproximacion": root, "iter": it, "iteraciones": it, "residual": abs(va(root)),
            "error_abs": abs(root - t_det), "error_rel": abs(root - t_det) / abs(t_det),
            "error_pct": 100 * abs(root - t_det) / abs(t_det), "err": abs(root - t_det),
        }
    # integración de v(t) en [0,t_det]
    integ = {}
    for n in (8, 16, 64):
        integ[f"n={n}"] = {}
        for nm, fn in (("Trapecio", trapecio), ("Simpson 1/3", simpson13)):
            approx = fn(va, 0, t_det, n)
            integ[f"n={n}"][nm] = metricas_resultado(
                approx, d_frenado, approx - d_frenado, n
            )
    rom, tabla_romberg = romberg(va, 0, t_det, 5)
    integ["Romberg(5)"] = {
        "Romberg": metricas_resultado(rom, d_frenado, rom - d_frenado, tabla_romberg.size)
    }
    sal["integracion"] = integ
    # sensibilidad de la distancia total a v0, a0, t_r
    def dtot(v0_, a0_, tr_):
        td_ = np.log(1 + k * v0_ / a0_) / k
        return v0_ * tr_ + (v0_ + a0_ / k) * (1 - np.exp(-k * td_)) / k - a0_ * td_ / k
    base = dtot(v0, a0, t_r); sal["sensibilidad_pct"] = {
        "v0 +10%": 100 * (dtot(1.1 * v0, a0, t_r) / base - 1),
        "a0 -10%": 100 * (dtot(v0, 0.9 * a0, t_r) / base - 1),
        "t_reaccion +10%": 100 * (dtot(v0, a0, 1.1 * t_r) / base - 1)}
    return sal


m1 = {"NORMAL": modulo1(5.0, 1.0, 0.10, 0.5, 0.25, "NORMAL"),
      "ESTRES": modulo1(12.0, 1.0, 0.10, 1.0, 0.25, "ESTRES"),
      "MAL_CONDICIONADO": modulo1(5.0, 1.0, 5.0, 0.5, 0.5, "MAL")}

# ======================= Módulo 2: Deterioro =======================
COEF = np.array([0.50, 1.20, 0.35, 0.05])        # D0, alpha, beta, gamma  (tau = t/1000 h, D en %)
Dfun = lambda tau, c=COEF: c[0] + c[1] * tau + c[2] * tau ** 2 + c[3] * tau ** 3
D_UMBRAL = 12.0


def modulo2(modo, n_pts, sigma, tol):
    tau = np.linspace(0, 4, n_pts)
    y = Dfun(tau) + sigma * RNG.standard_normal(n_pts)
    if modo == "centrado":
        s = (tau - 2) / 2; V = np.vander(s, 4, increasing=True)
        # coeficientes en s -> se compara con coeficientes verdaderos en s
        c_true_s = np.polynomial.polynomial.polyfit(s, Dfun(tau), 3)
    else:
        V = np.vander(tau, 4, increasing=True); c_true_s = COEF
    A = V.T @ V; b = V.T @ y
    x_ref = np.linalg.solve(A, b)  # referencia (LU numpy, doble precisión)
    ms = [jacobi(A, b, tol, 100000, x_ref), gauss_seidel(A, b, tol, 100000, x_ref),
          lu_solve(A, b, x_ref), gradiente_conjugado(A, b, tol, 100000, x_ref)]
    resumen = [{
        "metodo": r["metodo"], "aproximacion": [lim(float(value)) for value in r["x"]],
        "iteraciones": r["iteraciones"], "convergio": r["convergio"],
        "residual": lim(r["residual"]), "error_abs": lim(r["error_abs"]),
        "error_rel": lim(r["error_rel"]), "error_pct": lim(r["error_pct"]),
        "error_vs_ref": lim(r["error_abs"]),
        "historial_residual": [lim(float(item["residual"])) for item in r["historial"]],
        "historial_error": [lim(float(item["error_abs"])) for item in r["historial"]],
        "historial_x": [[lim(float(value)) for value in item["x"]] for item in r["historial"]],
    } for r in ms]
    # coeficientes finales en tau (para raíz): usar LU
    xl = ms[2]["x"]
    if modo == "centrado":
        # D(tau)=P(s(tau)) -> expandir
        P = np.polynomial.Polynomial(xl)
        Q = P(np.polynomial.Polynomial([-1, 0.5]))
        c = Q.coef
    else:
        c = xl
    c = np.pad(c, (0, 4 - len(c)))
    f = lambda t: c[0] + c[1] * t + c[2] * t ** 2 + c[3] * t ** 3 - D_UMBRAL
    df = lambda t: c[1] + 2 * c[2] * t + 3 * c[3] * t ** 2
    tc_ex, _ = biseccion(lambda t: Dfun(t) - D_UMBRAL, 0, 10, 1e-12)
    rb, nb = biseccion(f, 0, 10, 1e-10); rn, nn = newton_raphson(f, df, 2.0, 1e-10); rs, ns = secante(f, 1.0, 5.0, 1e-10)
    return {"kappa_inf": condicion(A), "kappa_2": condicion(A, 2), "n_puntos": n_pts, "sigma": sigma, "tol": tol,
            "coef_estimados_tau": c.tolist(), "coef_verdaderos_tau": COEF.tolist(),
            "t_critico_verdadero_h": tc_ex * 1000, "umbral_pct": D_UMBRAL, "metodos": resumen,
            "raices_h": {
                name: {
                    "t": root * 1000, "aproximacion": root * 1000, "iter": count, "iteraciones": count,
                    "residual": abs(f(root)), "error_abs": abs(root - tc_ex) * 1000,
                    "error_rel": abs(root - tc_ex) / abs(tc_ex),
                    "error_pct": 100 * abs(root - tc_ex) / abs(tc_ex),
                }
                for name, root, count in (
                    ("Biseccion", rb, nb), ("Newton-Raphson", rn, nn), ("Secante", rs, ns)
                )
            },
            "err_t_critico_h": abs(rb - tc_ex) * 1000,
            "datos": {"tau": tau.tolist(), "D": y.tolist()}}


m2 = {"NORMAL": modulo2("centrado", 40, 0.05, 1e-8),
      "ESTRES": modulo2("centrado", 40, 0.25, 1e-12),
      "MAL_CONDICIONADO": modulo2("crudo", 40, 0.05, 1e-8)}

# ======================= Módulo 3: Oscilaciones =======================
def modulo3(m, k, zeta, v_kmh, rel_omega, h, T, nombre):
    c = 2 * zeta * np.sqrt(k * m); wn = np.sqrt(k / m); wd = wn * np.sqrt(1 - zeta ** 2)
    rho, Cd, Ac = 0.80, 1.2, 5.0                           # aire a ~3 600 m s.n.m.
    v = v_kmh / 3.6; F0 = 0.5 * rho * Cd * Ac * v ** 2; Om = rel_omega * wn
    Fw = lambda t: F0 * np.sin(Om * t)
    G = lambda t, y: np.array([y[1], (Fw(t) - c * y[1] - k * y[0]) / m])
    # validación libre
    x0 = 0.3; C1 = x0; C2 = zeta * wn * x0 / wd
    xl = lambda t: np.exp(-zeta * wn * t) * (C1 * np.cos(wd * t) + C2 * np.sin(wd * t))
    Gl = lambda t, y: np.array([y[1], (-c * y[1] - k * y[0]) / m])
    sal = {"m": m, "k": k, "c": c, "zeta": zeta, "omega_n": wn, "omega_d": wd, "F0_N": F0, "viento_kmh": v_kmh,
           "Omega_rad_s": Om, "h": h, "T": T, "metodos": {}}
    # factor de amplificación dinámica teórico
    r = Om / wn; fad = 1 / np.sqrt((1 - r ** 2) ** 2 + (2 * zeta * r) ** 2)
    sal["amp_estacionaria_m"] = F0 / k * fad
    for nm, fn in (("RK2", rk2), ("RK4", rk4)):
        t, Y = fn(Gl, [x0, 0.0], 0.0, T, h)
        err = float(np.max(np.abs(Y[:, 0] - xl(t)))) if np.isfinite(Y).all() else float("nan")
        t2, Y2 = fn(G, [0.0, 0.0], 0.0, T, h)
        ok = np.isfinite(Y2).all() and np.abs(Y2).max() < 1e6
        xmax = float(np.max(np.abs(Y2[:, 0]))) if ok else float("nan")
        ax = np.abs(Y2[:, 0]) if ok else np.zeros_like(t2)
        ini = {"Trapecio": trapecio_datos(t2, ax), "Simpson": simpson_datos(t2, ax)}
        error_rel = err / max(float(np.max(np.abs(xl(t)))), 1e-12) if np.isfinite(err) else float("nan")
        sal["metodos"][nm] = {"err_max_libre_m": lim(err), "x_max_forzado_m": lim(xmax),
                              "aproximacion": lim(xmax), "estable": bool(ok),
                              "iteraciones": max(0, len(t) - 1), "residual": lim(err),
                              "error_abs": lim(err), "error_rel": lim(error_rel),
                              "error_pct": lim(100 * error_rel),
                              "integral_abs_x": {a: lim(float(b_)) for a, b_ in ini.items()},
                              "serie": {"t": t2.tolist()[:2000], "x": [lim(float(q)) for q in Y2[:, 0]][:2000]}}
    # Romberg con 2^p puntos usando RK4 muy fino como señal
    tt, YY = rk4(G, [0.0, 0.0], 0.0, T, T / 1024)
    axx = np.abs(YY[:, 0])
    sal["integral_ref_rk4_fino"] = trapecio_datos(tt, axx)
    _, Yr = rk4(G, [0.0, 0.0], 0.0, T, 0.005)           # referencia: RK4 con h=0.005 s
    sal["x_max_ref_m"] = float(np.max(np.abs(Yr[:, 0])))
    # Romberg sobre muestras submúltiplos
    Rm = np.zeros((5, 5))
    for i in range(5):
        step = 1024 // (2 ** (i + 5)) if 2 ** (i + 5) <= 1024 else 1
        idx = np.arange(0, 1025, step); Rm[i, 0] = trapecio_datos(tt[idx], axx[idx])
        for j in range(1, i + 1):
            Rm[i, j] = Rm[i, j - 1] + (Rm[i, j - 1] - Rm[i - 1, j - 1]) / (4 ** j - 1)
    sal["integral_romberg"] = float(Rm[4, 4])
    for nm in ("RK2", "RK4"):
        series = sal["metodos"][nm]["serie"]
        sample_t = np.asarray(series["t"], dtype=float)
        approximation = np.asarray(series["x"], dtype=float)
        reference = np.interp(sample_t, tt, YY[:, 0])
        absolute_error = np.abs(approximation - reference)
        error_abs = float(np.max(absolute_error))
        reference_norm = float(np.max(np.abs(reference)))
        error_rel = error_abs / reference_norm if reference_norm else None
        sal["metodos"][nm].update({
            "aproximacion": approximation.tolist(),
            "residual": error_abs,
            "error_abs": error_abs,
            "error_rel": error_rel,
            "error_pct": 100 * error_rel if error_rel is not None else None,
        })
    sal["referencia_forzada"] = {"t": tt.tolist(), "x": YY[:, 0].tolist()}
    return sal


m3 = {"NORMAL": modulo3(1200.0, 3000.0, 0.08, 20.0, 0.60, 0.05, 40.0, "NORMAL"),
      "ESTRES": modulo3(1200.0, 3000.0, 0.08, 80.0, 1.00, 0.05, 40.0, "ESTRES"),
      "MAL_CONDICIONADO": modulo3(1200.0, 3000.0, 0.002, 80.0, 1.00, 0.40, 40.0, "MAL")}

# ======================= Módulo 4: Reconstrucción =======================
def modulo4(fun, nombre_fun, a, b, n_nodos, faltantes_idx, ruido, nombre):
    tn = np.linspace(a, b, n_nodos); yn = fun(tn) + ruido * RNG.standard_normal(n_nodos)
    mask = np.ones(n_nodos, bool); mask[faltantes_idx] = False
    tk, yk = tn[mask], yn[mask]; tp = tn[~mask]; yp = fun(tp)
    c = newton_dd(tk, yk); S_nat = spline_cubico(tk, yk, "natural")
    dfun = (np.cos if nombre_fun == "sin(t)" else (lambda t: -np.exp(-t)))
    S_suj = spline_cubico(tk, yk, "sujeta", dfun(tk[0]), dfun(tk[-1]))
    est = {"Lagrange": lagrange(tk, yk, tp), "Newton": newton_eval(tk, c, tp),
           "Spline natural": S_nat(tp), "Spline sujeto": S_suj(tp)}
    tf = np.linspace(a, b, 600)
    out = {"funcion": nombre_fun, "n_nodos": n_nodos, "n_faltantes": int((~mask).sum()), "ruido": ruido,
           "t_faltantes": tp.tolist(), "y_ref": yp.tolist(), "metodos": {}}
    for nm, yy in est.items():
        e = np.abs(yy - yp)
        metrics = metricas_resultado(yy, yp, yy - yp, len(tk))
        out["metodos"][nm] = {"err_abs_max": float(e.max()),
                              "aproximacion": yy.tolist(),
                              "err_rel_max_pct": float(100 * np.max(e / np.maximum(np.abs(yp), 1e-12))) if nombre_fun == "exp(-t)" else float(100 * e.max() / np.max(np.abs(yp))),
                              "iteraciones": len(tk), "residual": metrics["residual"],
                              "error_abs": metrics["error_abs"], "error_rel": metrics["error_rel"],
                              "error_pct": metrics["error_pct"],
                              "y_rec": yy.tolist()}
    evalf = {"Lagrange": lagrange(tk, yk, tf), "Newton": newton_eval(tk, c, tf),
             "Spline natural": S_nat(tf), "Spline sujeto": S_suj(tf)}
    out["curva"] = {"t": tf.tolist(), "ref": fun(tf).tolist(), "nodos_t": tk.tolist(), "nodos_y": yk.tolist(),
                    "perdidos_t": tp.tolist(), "perdidos_y": yp.tolist(),
                    **{k_: [float(q) for q in v_] for k_, v_ in evalf.items()}}
    out["cond_lebesgue_aprox"] = float(np.max(np.sum(np.abs(np.array([lagrange(tk, np.eye(len(tk))[i], tf) for i in range(len(tk))])), axis=0)))
    return out


m4 = {"NORMAL": modulo4(np.sin, "sin(t)", 0, 2 * np.pi, 13, [3, 6, 9], 0.0, "NORMAL"),
      "ESTRES": modulo4(np.sin, "sin(t)", 0, 2 * np.pi, 13, [4, 5, 6, 7], 0.0, "ESTRES"),
      "MAL_CONDICIONADO": modulo4(np.sin, "sin(t)", 0, 30, 31, [2, 14, 28], 1e-3, "MAL")}

RESULTADOS = {
    "lineales": lineales, "barrido_kappa": barrido, "modulo1": m1,
    "modulo2": m2, "modulo3": m3, "modulo4": m4,
}
with open(OUT, "w", encoding="utf-8") as output:
    json.dump(
        RESULTADOS, output, indent=1, ensure_ascii=False,
        default=lambda o: float(o) if isinstance(o, (np.floating,)) else str(o),
    )
from persistir import guardar_resultados_completos

SIMULACIONES_GUARDADAS = guardar_resultados_completos(RESULTADOS)
print("OK ->", OUT)
print("Simulaciones guardadas en SQLite:", len(SIMULACIONES_GUARDADAS))
