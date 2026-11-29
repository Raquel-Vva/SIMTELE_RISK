"""Teoría de errores transversal de SIMTELE-RISK."""
import numpy as np


def error_absoluto(exacto, aprox):
    d = np.atleast_1d(np.asarray(exacto, float) - np.asarray(aprox, float))
    return float(np.max(np.abs(d)))


def error_relativo(exacto, aprox):
    ne = np.max(np.abs(np.atleast_1d(np.asarray(exacto, float))))
    if ne == 0:
        return float("nan")
    return error_absoluto(exacto, aprox) / float(ne)


def error_porcentual(exacto, aprox):
    return 100.0 * error_relativo(exacto, aprox)


def residual(A, b, x):
    r = np.asarray(b, float) - np.asarray(A, float) @ np.asarray(x, float)
    return r, float(np.max(np.abs(r)))


def condicion(A, norma=np.inf):
    return float(np.linalg.cond(np.asarray(A, float), norma))


def sensibilidad(A, b, delta=1e-6, norma=np.inf):
    """Amplificación observada: (||dx||/||x||) / (||db||/||b||) <= kappa(A)."""
    A = np.asarray(A, float); b = np.asarray(b, float)
    x = np.linalg.solve(A, b)
    db = delta * np.ones_like(b) * np.linalg.norm(b, norma)
    dx = np.linalg.solve(A, b + db) - x
    return (np.linalg.norm(dx, norma) / np.linalg.norm(x, norma)) / (
        np.linalg.norm(db, norma) / np.linalg.norm(b, norma))
