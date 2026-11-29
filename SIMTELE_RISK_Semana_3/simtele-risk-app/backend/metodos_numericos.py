"""Raíces, EDOs (RK2/RK4), integración numérica e interpolación."""
import numpy as np


def metricas_resultado(aproximacion, referencia=None, residuo=None, iteraciones=0):
    """Estandariza el reporte de un método numérico sin alterar sus API de cálculo."""
    valor = np.asarray(aproximacion, dtype=float)
    if residuo is None:
        norma_residuo = None
    else:
        norma_residuo = float(np.linalg.norm(np.atleast_1d(residuo), ord=np.inf))

    error_abs = error_rel = error_pct = None
    if referencia is not None:
        diferencia = np.asarray(referencia, dtype=float) - valor
        error_abs = float(np.linalg.norm(np.atleast_1d(diferencia), ord=np.inf))
        norma_referencia = float(np.linalg.norm(np.atleast_1d(referencia), ord=np.inf))
        if norma_referencia != 0:
            error_rel = error_abs / norma_referencia
            error_pct = 100.0 * error_rel

    return {
        "aproximacion": valor.tolist() if valor.ndim else float(valor),
        "iteraciones": int(iteraciones),
        "residual": norma_residuo,
        "error_abs": error_abs,
        "error_rel": error_rel,
        "error_pct": error_pct,
    }


# ---------------- Raíces ----------------
def biseccion(f, a, b, tol=1e-10, max_iter=200):
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError("f(a) y f(b) deben tener signo opuesto")
    for k in range(1, max_iter + 1):
        c = 0.5 * (a + b); fc = f(c)
        if abs(fc) < tol or 0.5 * (b - a) < tol:
            return c, k
        if fa * fc < 0: b, fb = c, fc
        else: a, fa = c, fc
    return c, max_iter


def newton_raphson(f, df, x0, tol=1e-10, max_iter=100):
    x = x0
    for k in range(1, max_iter + 1):
        d = df(x)
        if d == 0: return x, k
        xn = x - f(x) / d
        if abs(xn - x) < tol: return xn, k
        x = xn
    return x, max_iter


def secante(f, x0, x1, tol=1e-10, max_iter=100):
    for k in range(1, max_iter + 1):
        f0, f1 = f(x0), f(x1)
        if f1 == f0: return x1, k
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        if abs(x2 - x1) < tol: return x2, k
        x0, x1 = x1, x2
    return x1, max_iter


# ---------------- EDOs ----------------
def rk2(F, y0, t0, tf, h):
    """Punto medio. F(t, y) -> vector."""
    n = int(round((tf - t0) / h)); t = t0 + h * np.arange(n + 1)
    Y = np.zeros((n + 1, len(y0))); Y[0] = y0
    for i in range(n):
        k1 = F(t[i], Y[i]); k2 = F(t[i] + h / 2, Y[i] + h / 2 * k1)
        Y[i + 1] = Y[i] + h * k2
    return t, Y


def rk4(F, y0, t0, tf, h):
    n = int(round((tf - t0) / h)); t = t0 + h * np.arange(n + 1)
    Y = np.zeros((n + 1, len(y0))); Y[0] = y0
    for i in range(n):
        k1 = F(t[i], Y[i]); k2 = F(t[i] + h / 2, Y[i] + h / 2 * k1)
        k3 = F(t[i] + h / 2, Y[i] + h / 2 * k2); k4 = F(t[i] + h, Y[i] + h * k3)
        Y[i + 1] = Y[i] + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, Y


# ---------------- Integración ----------------
def trapecio(f, a, b, n):
    x = np.linspace(a, b, n + 1); y = f(x); h = (b - a) / n
    return h * (y[0] / 2 + y[1:-1].sum() + y[-1] / 2)


def simpson13(f, a, b, n):
    if n % 2: n += 1
    x = np.linspace(a, b, n + 1); y = f(x); h = (b - a) / n
    return h / 3 * (y[0] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum() + y[-1])


def romberg(f, a, b, niveles=6):
    R = np.zeros((niveles, niveles)); R[0, 0] = trapecio(f, a, b, 1)
    for i in range(1, niveles):
        R[i, 0] = trapecio(f, a, b, 2 ** i)
        for j in range(1, i + 1):
            R[i, j] = R[i, j - 1] + (R[i, j - 1] - R[i - 1, j - 1]) / (4 ** j - 1)
    return R[niveles - 1, niveles - 1], R


def trapecio_datos(t, y):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(t)))


def simpson_datos(t, y):
    n = len(t) - 1
    if n % 2: return trapecio_datos(t, y)
    h = (t[-1] - t[0]) / n
    return h / 3 * (y[0] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum() + y[-1])


# ---------------- Interpolación ----------------
def lagrange(xn, yn, x):
    x = np.atleast_1d(np.asarray(x, float)); out = np.zeros_like(x)
    for i in range(len(xn)):
        L = np.ones_like(x)
        for j in range(len(xn)):
            if i != j: L *= (x - xn[j]) / (xn[i] - xn[j])
        out += yn[i] * L
    return out


def newton_dd(xn, yn):
    n = len(xn); c = np.array(yn, float)
    for j in range(1, n):
        c[j:] = (c[j:] - c[j - 1:-1]) / (xn[j:] - xn[:n - j])
    return c


def newton_eval(xn, c, x):
    x = np.atleast_1d(np.asarray(x, float)); r = np.full_like(x, c[-1])
    for k in range(len(c) - 2, -1, -1):
        r = r * (x - xn[k]) + c[k]
    return r


def spline_cubico(xn, yn, tipo="natural", dy0=0.0, dyn=0.0):
    """Devuelve función evaluadora. tipo: 'natural' o 'sujeta'."""
    xn = np.asarray(xn, float); yn = np.asarray(yn, float)
    n = len(xn) - 1; h = np.diff(xn)
    A = np.zeros((n + 1, n + 1)); r = np.zeros(n + 1)
    if tipo == "natural":
        A[0, 0] = A[n, n] = 1
    else:
        A[0, 0] = 2 * h[0]; A[0, 1] = h[0]; r[0] = 3 * ((yn[1] - yn[0]) / h[0] - dy0)
        A[n, n - 1] = h[-1]; A[n, n] = 2 * h[-1]; r[n] = 3 * (dyn - (yn[n] - yn[n - 1]) / h[-1])
    for i in range(1, n):
        A[i, i - 1] = h[i - 1]; A[i, i] = 2 * (h[i - 1] + h[i]); A[i, i + 1] = h[i]
        r[i] = 3 * ((yn[i + 1] - yn[i]) / h[i] - (yn[i] - yn[i - 1]) / h[i - 1])
    c = np.linalg.solve(A, r)
    b = (yn[1:] - yn[:-1]) / h - h * (2 * c[:-1] + c[1:]) / 3
    d = (c[1:] - c[:-1]) / (3 * h)

    def S(x):
        x = np.atleast_1d(np.asarray(x, float))
        i = np.clip(np.searchsorted(xn, x) - 1, 0, n - 1); dx = x - xn[i]
        return yn[i] + b[i] * dx + c[i] * dx ** 2 + d[i] * dx ** 3
    return S
