"""Adaptive composite Gauss–Legendre quadrature for vector-valued path integrals (IG).

The scalar integrand g(alpha) = dF(alpha x)/dx · x drives refinement; the vector integral
∫ dF(alpha x)/dx dalpha is accumulated alongside, so the returned attribution is exactly
x * (accepted vector integral) and its sum equals the accepted scalar integral.

Backend-agnostic: `evaluate(intervals)` must return, for each (a, b), the GL8 estimate of the
scalar integral and an opaque handle for the vector integral; `release(handle)` frees it.
"""

from __future__ import annotations
import numpy as np

EDGES = np.array([0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0])
SUBDIV0 = np.array([2, 2, 2, 8, 8, 4, 2])  # 28 initial intervals x 8 nodes = 224 evaluations
GL_T, GL_W = np.polynomial.legendre.leggauss(8)


def gl_nodes(intervals):
    """Nodes/weights for GL8 on each interval; returns alphas, weights, interval index."""
    A, W, K = [], [], []
    for k, (a, b) in enumerate(intervals):
        h = (b - a) / 2
        m = (a + b) / 2
        A.append(m + h * GL_T)
        W.append(h * GL_W)
        K.append(np.full(8, k))
    return np.concatenate(A), np.concatenate(W), np.concatenate(K)


def initial_intervals():
    out = []
    for s, (a, b) in enumerate(zip(EDGES[:-1], EDGES[1:])):
        n = int(SUBDIV0[s])
        out += [(a + (b - a) * i / n, a + (b - a) * (i + 1) / n) for i in range(n)]
    return out


def adaptive(evaluate, release, tol_total, max_depth=14, max_evals=12000):
    """Bisect intervals until |I(left)+I(right) - I(parent)| <= tol (tol halves at each level).
    Returns accepted handles, scalar integral, diagnostics."""
    ints = initial_intervals()
    est = evaluate(ints)
    n_evals = 8 * len(ints)
    tol0 = tol_total / len(ints)
    active = [(a, b, I, h, tol0, 0) for (a, b), (I, h) in zip(ints, est)]
    accepted, total, capped, depth_max, err_sum = [], 0.0, 0, 0, 0.0
    while active:
        halves = []
        for a, b, *_ in active:
            m = (a + b) / 2
            halves += [(a, m), (m, b)]
        res = evaluate(halves)
        n_evals += 8 * len(halves)
        nxt = []
        for k, (a, b, I, h, tol, d) in enumerate(active):
            (Il, hl), (Ir, hr) = res[2 * k], res[2 * k + 1]
            err = abs(Il + Ir - I)
            release(h)
            stop = d + 1 >= max_depth or n_evals >= max_evals
            if err <= tol or stop:
                accepted += [hl, hr]
                total += Il + Ir
                err_sum += err
                capped += int(err > tol)
                depth_max = max(depth_max, d + 1)
            else:
                m = (a + b) / 2
                nxt += [(a, m, Il, hl, tol / 2, d + 1), (m, b, Ir, hr, tol / 2, d + 1)]
        active = nxt
    return accepted, total, dict(evals=n_evals, capped_intervals=capped, max_depth=depth_max, est_error=err_sum, n_accepted=len(accepted))
