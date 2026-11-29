"""Jacobi, Gauss-Seidel, LU (Doolittle + pivoteo parcial) y Gradiente Conjugado."""
import time
import numpy as np
from errores import residual, error_absoluto, error_relativo


def _res(nombre, x, hist, it, conv, A, b, x_ref, t0):
    r, nr = residual(A, b, x)
    error_abs = error_absoluto(x_ref, x) if x_ref is not None else float("nan")
    error_rel = error_relativo(x_ref, x) if x_ref is not None else float("nan")
    return {
        "metodo": nombre, "x": x, "aproximacion": x.tolist(),
        "iteraciones": it, "convergio": conv,
        "residual": nr,
        "error_abs": error_abs, "error_rel": error_rel,
        "error_pct": 100.0 * error_rel,
        "historial": hist, "tiempo_ms": (time.perf_counter() - t0) * 1e3,
    }


def jacobi(A, b, tol=1e-5, max_iter=2000, x_ref=None):
    t0 = time.perf_counter(); A = np.asarray(A, float); b = np.asarray(b, float)
    D = np.diag(A); R = A - np.diagflat(D)
    x = np.zeros_like(b); hist = []
    for k in range(1, max_iter + 1):
        x_new = (b - R @ x) / D
        _, nr = residual(A, b, x_new)
        hist.append({"n": k, "x": x_new.tolist(), "residual": nr,
                     "error_abs": error_absoluto(x_ref, x_new) if x_ref is not None else None})
        x = x_new
        if nr < tol:
            return _res("Jacobi", x, hist, k, True, A, b, x_ref, t0)
        if not np.all(np.isfinite(x)):
            break
    return _res("Jacobi", x, hist, len(hist), False, A, b, x_ref, t0)


def gauss_seidel(A, b, tol=1e-5, max_iter=2000, x_ref=None):
    t0 = time.perf_counter(); A = np.asarray(A, float); b = np.asarray(b, float)
    n = len(b); x = np.zeros(n); hist = []
    for k in range(1, max_iter + 1):
        for i in range(n):
            s = A[i, :i] @ x[:i] + A[i, i + 1:] @ x[i + 1:]
            x[i] = (b[i] - s) / A[i, i]
        _, nr = residual(A, b, x)
        hist.append({"n": k, "x": x.tolist(), "residual": nr,
                     "error_abs": error_absoluto(x_ref, x) if x_ref is not None else None})
        if nr < tol:
            return _res("Gauss-Seidel", x.copy(), hist, k, True, A, b, x_ref, t0)
        if not np.all(np.isfinite(x)):
            break
    return _res("Gauss-Seidel", x.copy(), hist, len(hist), False, A, b, x_ref, t0)


def lu_solve(A, b, x_ref=None):
    """Descomposición PA = LU con pivoteo parcial, sustitución adelante/atrás."""
    t0 = time.perf_counter(); A0 = np.asarray(A, float); A = A0.copy(); b = np.asarray(b, float)
    n = len(b); P = np.arange(n); L = np.eye(n); U = A.copy()
    for k in range(n - 1):
        p = k + int(np.argmax(np.abs(U[k:, k])))
        if p != k:
            U[[k, p]] = U[[p, k]]; P[[k, p]] = P[[p, k]]
            L[[k, p], :k] = L[[p, k], :k]
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] -= L[i, k] * U[k, k:]
    pb = b[P]
    y = np.zeros(n)
    for i in range(n):
        y[i] = pb[i] - L[i, :i] @ y[:i]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return _res("LU (Doolittle)", x, [], 1, True, A0, b, x_ref, t0)


def gradiente_conjugado(A, b, tol=1e-5, max_iter=2000, x_ref=None):
    t0 = time.perf_counter(); A = np.asarray(A, float); b = np.asarray(b, float)
    x = np.zeros_like(b); r = b - A @ x; p = r.copy(); rs = r @ r; hist = []
    for k in range(1, max_iter + 1):
        Ap = A @ p; pAp = p @ Ap
        if not np.isfinite(pAp) or pAp <= 0:           # ruptura numérica: se conserva la mejor aproximación
            return _res("Gradiente Conjugado", x, hist, k - 1, False, A, b, x_ref, t0)
        alpha = rs / pAp
        x = x + alpha * p; r = r - alpha * Ap
        rs_new = r @ r
        _, nr = residual(A, b, x)
        hist.append({"n": k, "x": x.tolist(), "residual": nr,
                     "error_abs": error_absoluto(x_ref, x) if x_ref is not None else None})
        if nr < tol:
            return _res("Gradiente Conjugado", x, hist, k, True, A, b, x_ref, t0)
        p = r + (rs_new / rs) * p; rs = rs_new
    return _res("Gradiente Conjugado", x, hist, len(hist), False, A, b, x_ref, t0)
