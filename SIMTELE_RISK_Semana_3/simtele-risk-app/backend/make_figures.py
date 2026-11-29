"""Genera las figuras del informe a partir de results.json."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BASE = os.path.dirname(__file__)
R = json.load(open(os.path.join(BASE, "results.json")))
OUT = os.path.join(BASE, "..", "figuras"); os.makedirs(OUT, exist_ok=True)

NAVY, TEAL, AMBER, CORAL, SLATE, MIST, VIOLET = "#0B2545", "#12A19A", "#F2A541", "#E4572E", "#5C6B7A", "#E8EEF3", "#6A4C93"
COL = {"Jacobi": CORAL, "Gauss-Seidel": AMBER, "LU (Doolittle)": NAVY, "LU": NAVY, "Gradiente Conjugado": TEAL, "CG": TEAL}
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": SLATE, "axes.labelcolor": NAVY, "xtick.color": SLATE, "ytick.color": SLATE,
                     "axes.titleweight": "bold", "axes.titlecolor": NAVY, "axes.titlesize": 11, "axes.grid": True,
                     "grid.color": "#D5DEE6", "grid.linewidth": 0.6, "figure.dpi": 100, "savefig.dpi": 200,
                     "legend.frameon": False, "legend.fontsize": 8.5})
def save(name): plt.savefig(os.path.join(OUT, name), bbox_inches="tight", facecolor="white"); plt.close()

# ---- Fig 1: convergencia (NORMAL y MAL CONDICIONADO)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
for a, esc, tit in zip(ax, ["NORMAL", "MAL_CONDICIONADO"], ["Escenario NORMAL  (κ∞ = %.1f)" % R["lineales"]["NORMAL"]["kappa_inf"],
                                                         "Escenario MAL CONDICIONADO  (κ∞ = %.2e)" % R["lineales"]["MAL_CONDICIONADO"]["kappa_inf"]]):
    for m in R["lineales"][esc]["metodos"]:
        h = [x for x in m["historial_residual"] if x is not None]
        if m["metodo"].startswith("LU"): continue
        if h:
            lab = f'{m["metodo"]} ({m["iteraciones"]} it.{"" if m["convergio"] else ", diverge"})'
            a.semilogy(range(1, len(h) + 1), np.clip(h, 1e-17, 1e6), color=COL[m["metodo"]], lw=2.1, label=lab)
    a.axhline(R["lineales"][esc]["tol"], color=SLATE, ls="--", lw=1); a.annotate("tolerancia", xy=(0.02, R["lineales"][esc]["tol"]), xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset points", color=SLATE, fontsize=8)
    a.set_title(tit); a.set_xlabel("iteración"); a.set_ylabel("‖r‖∞"); a.legend(loc="upper right")
ax[0].set_xlim(0, 20); ax[0].set_ylim(1e-16, 1e2); ax[1].set_xscale("log"); ax[1].set_ylim(1e-8, 1e7)
plt.tight_layout(); save("fig1_convergencia.png")

# ---- Fig 2: condicionamiento
B = R["barrido_kappa"]; fig, a = plt.subplots(figsize=(7.2, 4.2))
for nm in ["Jacobi", "Gauss-Seidel", "LU", "CG"]:
    xs = [f["kappa"] for f in B if f[nm] is not None]; ys = [max(f[nm], 1e-17) for f in B if f[nm] is not None]
    a.loglog(xs, ys, "o-", color=COL[nm], lw=2.1, ms=6, label=nm)
    miss = [f["kappa"] for f in B if f[nm] is None]
    if miss: a.plot(miss, [1e1] * len(miss), "x", color=COL[nm], ms=9, mew=2)
a.set_xlabel("número de condición κ(A)"); a.set_ylabel("error absoluto máximo ‖x* − x‖∞")
a.set_title("Impacto de κ(A) sobre el error  (✕ = no convergió / divergió)"); a.legend(loc="upper left")
plt.tight_layout(); save("fig2_condicionamiento.png")

# ---- Fig 3: Módulo 1
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
for a, esc, tit in zip(ax, ["NORMAL", "ESTRES", "MAL_CONDICIONADO"], ["NORMAL: v₀ = 5 m/s", "ESTRÉS: v₀ = 12 m/s", "MAL COND.: k = 5 s⁻¹, h = 0.5 s"]):
    d = R["modulo1"][esc]; v0, a0, k = d["v0"], d["a0"], d["k"]
    tt = np.linspace(0, max(3 * d["t_det_exacto"], 10), 400)
    a.plot(tt, (v0 + a0 / k) * np.exp(-k * tt) - a0 / k, color=NAVY, lw=2.4, label="exacta")
    for nm, c, ls in (("RK2", CORAL, "--"), ("RK4", TEAL, "-")):
        s = d["metodos"][nm]["serie"]; v = np.array([np.nan if q is None else q for q in s["v"]], float)
        a.plot(s["t"], v, ls, color=c, lw=1.8, marker="o" if esc == "MAL_CONDICIONADO" else None, ms=4, label=nm + ("" if d["metodos"][nm]["estable"] else " (inestable)"))
    a.axhline(0, color=SLATE, lw=0.8); a.axvline(d["t_det_exacto"], color=AMBER, ls=":", lw=1.6)
    a.set_title(tit); a.set_xlabel("t [s]"); a.set_ylabel("v(t) [m/s]"); a.legend(loc="upper right")
    a.set_xlim(0, (d["t_det_exacto"] * 2.2) if esc != "MAL_CONDICIONADO" else 6)
    if esc == "MAL_CONDICIONADO": a.set_ylim(-1.5, 6)
plt.tight_layout(); save("fig3_modulo1_frenado.png")

# ---- Fig 4: Módulo 2
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
for a, esc, tit in zip(ax, ["NORMAL", "MAL_CONDICIONADO"], ["Calibración NORMAL  (κ∞ = %.0f)", "Calibración MAL COND.  (κ∞ = %.2e)"]):
    d = R["modulo2"][esc]; tau = np.array(d["datos"]["tau"]); y = np.array(d["datos"]["D"]); c = d["coef_estimados_tau"]; cv = d["coef_verdaderos_tau"]
    tg = np.linspace(0, 4.2, 300)
    a.scatter(tau * 1000, y, s=16, color=SLATE, alpha=.7, label="sensores (ruido)")
    a.plot(tg * 1000, np.polyval(cv[::-1], tg), color=NAVY, lw=2.3, label="modelo verdadero")
    a.plot(tg * 1000, np.polyval(c[::-1], tg), "--", color=TEAL, lw=2, label="ajuste (A x = b)")
    a.axhline(d["umbral_pct"], color=CORAL, lw=1.5, ls="--"); a.axvline(d["raices_h"]["Biseccion"]["t"], color=AMBER, ls=":", lw=2)
    a.text(40, d["umbral_pct"] + .25, "umbral de inspección", color=CORAL, fontsize=8)
    a.set_title(tit % d["kappa_inf"]); a.set_xlabel("t [horas de operación]"); a.set_ylabel("desgaste D [%]"); a.legend(loc="upper left")
    a.text(0.98, 0.06, "t crítico ≈ %.0f h" % d["raices_h"]["Biseccion"]["t"], transform=a.transAxes, ha="right", color=NAVY, fontweight="bold")
plt.tight_layout(); save("fig4_modulo2_desgaste.png")

# ---- Fig 5: Módulo 3
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
for a, esc, tit in zip(ax, ["NORMAL", "ESTRES", "MAL_CONDICIONADO"], ["NORMAL: viento 20 km/h", "ESTRÉS: 80 km/h en resonancia", "MAL COND.: ζ = 0.002, h = 0.4 s"]):
    d = R["modulo3"][esc]
    for nm, c, ls in (("RK2", CORAL, "-"), ("RK4", TEAL, "-")):
        s = d["metodos"][nm]["serie"]; a.plot(s["t"], s["x"], ls, color=c, lw=1.4 if nm == "RK2" else 1.8, alpha=.95 if nm == "RK4" else .7, label=nm)
    a.axhline(d["x_max_ref_m"], color=AMBER, ls=":", lw=1.5); a.axhline(-d["x_max_ref_m"], color=AMBER, ls=":", lw=1.5)
    a.set_title(tit); a.set_xlabel("t [s]"); a.set_ylabel("x(t) [m]"); a.legend(loc="upper left")
plt.tight_layout(); save("fig5_modulo3_viento.png")

# ---- Fig 6: Módulo 4
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
for a, esc, tit in zip(ax, ["NORMAL", "ESTRES", "MAL_CONDICIONADO"], ["NORMAL: 13 nodos, 3 perdidos", "ESTRÉS: 4 perdidos consecutivos", "MAL COND.: 31 nodos + ruido 10⁻³"]):
    d = R["modulo4"][esc]; c = d["curva"]
    a.plot(c["t"], c["ref"], color=NAVY, lw=2.2, label="señal real")
    a.plot(c["t"], np.clip(c["Lagrange"], -3, 3), "--", color=CORAL, lw=1.6, label="Lagrange / Newton")
    a.plot(c["t"], c["Spline sujeto"], color=TEAL, lw=1.8, label="spline cúbico")
    a.scatter(c["nodos_t"], c["nodos_y"], s=14, color=SLATE, zorder=3, label="recibidos")
    a.scatter(c["perdidos_t"], c["perdidos_y"], s=60, facecolor="none", edgecolor=AMBER, lw=2, zorder=4, label="perdidos")
    a.set_ylim(-2.2, 2.2) if esc == "MAL_CONDICIONADO" else None
    a.set_title(tit); a.set_xlabel("t"); a.set_ylabel("y(t)"); a.legend(loc="upper right", fontsize=7.5)
plt.tight_layout(); save("fig6_modulo4_reconstruccion.png")

# ---- Fig 7: DER
fig, a = plt.subplots(figsize=(13.5, 7.4)); a.set_xlim(0, 13.4); a.set_ylim(0, 7.4); a.axis("off"); a.grid(False)
W = 2.6; XS_ = [0.2, 3.5, 6.8, 10.1]; YT = 3.9
ENT = {
    "caso_estudio": (XS_[0], YT, ["id  PK", "nombre", "modelo_version"]),
    "escenario": (XS_[1], YT, ["id  PK", "caso_id  FK", "tipo  (ENUM)", "parametros_json", "fuente_datos"]),
    "simulacion": (XS_[2], YT, ["id  PK", "escenario_id  FK", "fecha", "equipo_usuario", "estado"]),
    "ejecucion_metodo": (XS_[3], YT, ["id  PK", "simulacion_id  FK", "metodo", "tolerancia · paso", "max_iter · convergio", "tiempo_ms"]),
    "iteracion_resultado": (6.8, 0.2, ["id  PK", "ejecucion_id  FK", "numero", "aproximacion_json", "residual · error_abs · error_rel"]),
    "resultado_resumen": (10.1, 0.2, ["id  PK", "ejecucion_id  FK", "referencia", "valor_json · metrica_error_json", "interpretacion"]),
}
pos = {}
for nm, (x, y, fl) in ENT.items():
    hgt = 0.38 * (len(fl) + 1) + 0.1; top = y + hgt
    a.add_patch(FancyBboxPatch((x, y), W, hgt, boxstyle="round,pad=0.02,rounding_size=0.12", fc="white", ec=NAVY, lw=1.6))
    a.add_patch(FancyBboxPatch((x, top - 0.45), W, 0.45, boxstyle="round,pad=0.02,rounding_size=0.12", fc=NAVY, ec=NAVY))
    a.text(x + W / 2, top - 0.23, nm, color="white", ha="center", va="center", fontweight="bold", fontsize=9.5)
    for i, f in enumerate(fl):
        a.text(x + 0.15, top - 0.45 - 0.33 * (i + 1) + 0.05, f, fontsize=8.4, va="center",
               color=(AMBER if "PK" in f else (TEAL if "FK" in f else NAVY)), fontweight="bold" if ("PK" in f or "FK" in f) else "normal")
    pos[nm] = (x, y, hgt)
def arrow(p, q, txt, dy=0.16, dx=0):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, color=SLATE, lw=1.6))
    a.text((p[0] + q[0]) / 2 + dx, (p[1] + q[1]) / 2 + dy, txt, fontsize=8, color=SLATE, ha="center")
ym = YT + 1.7
for i in range(3):
    arrow((XS_[i] + W + 0.03, ym), (XS_[i + 1] - 0.03, ym), "1 : N")
yt_bot = 0.2 + pos["resultado_resumen"][2]
arrow((11.4, YT - 0.03), (11.4, yt_bot + 0.05), "1 : N", dy=0, dx=0.45)
arrow((10.5, YT - 0.03), (9.0, yt_bot + 0.05), "1 : N", dy=0.1, dx=-0.5)
a.text(6.7, 7.1, "Modelo Entidad-Relación · SIMTELE-RISK", ha="center", fontsize=13, fontweight="bold", color=NAVY)
a.text(6.7, 6.78, "persistencia completa:  guardar → reiniciar → recuperar → reproducir", ha="center", fontsize=9.5, color=SLATE)
plt.savefig(os.path.join(OUT, "fig7_der.png"), bbox_inches="tight", facecolor="white"); plt.close()
print("figuras OK")
