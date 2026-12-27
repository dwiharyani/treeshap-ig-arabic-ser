"""Integrated Gradients per time segment, refined until every segment is precise.

An interval of the path is split in two while the estimates of the two halves and of the whole differ. The difference is
measured on the segment that differs most, not on the total, so errors of opposite sign in different segments cannot cancel.
"""

import heapq
import numpy as np

GL_T, GL_W = np.polynomial.legendre.leggauss(8)


def start_intervals(silent):
    """Fine near the silent end of the path, where layer normalization makes the score change abruptly; even otherwise."""
    if not silent:
        e = np.linspace(0, 1, 13)
        return list(zip(e[:-1], e[1:]))
    out = []
    for a, b, n in zip((0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1), (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1), (2, 2, 2, 8, 8, 4, 2)):
        e = np.linspace(a, b, n + 1)
        out += list(zip(e[:-1], e[1:]))
    return out


def nodes(iv):
    a, b = np.array(iv).T
    h, m = (b - a) / 2, (a + b) / 2
    return (m[:, None] + h[:, None] * GL_T).ravel(), (h[:, None] * GL_W).ravel(), np.repeat(np.arange(len(iv)), 8)


def refine(estimate, silent, tol_total, tol_segment, max_evals, width=16, max_depth=22):
    """estimate(intervals) -> intervals x segments. Returns the profile at the total-only criterion, the final profile and diagnostics."""
    split = lambda a, b: [(a, (a + b) / 2), ((a + b) / 2, b)]
    iv = start_intervals(silent)
    P = estimate(iv)
    n = 8 * len(iv)
    heap, k = [], 0
    early = None
    stuck = 0.0
    done = []

    def push(items):
        nonlocal n, k
        C = estimate([s for a, b, _, _ in items for s in split(a, b)])
        n += 16 * len(items)
        for q, (a, b, p, d) in enumerate(items):
            l, r = C[2 * q], C[2 * q + 1]
            heapq.heappush(heap, (-np.abs(l + r - p).max(), k, a, b, l, r, abs((l + r - p).sum()), d))
            k += 1

    push([(a, b, p, 0) for (a, b), p in zip(iv, P)])
    while True:
        profile = lambda: sum((h[4] + h[5] for h in heap), np.zeros(P.shape[1])) + sum(done, np.zeros(P.shape[1]))
        err = sum(-h[0] for h in heap) + stuck
        if early is None and sum(h[6] for h in heap) <= tol_total:
            early = (profile(), n)
        if not heap or err <= tol_segment or n >= max_evals:
            f = profile()
            return (early or (f, n)), (f, n), err
        take = []
        while heap and len(take) < width:
            e, _, a, b, l, r, _, d = heapq.heappop(heap)
            if d >= max_depth:
                done.append(l + r)
                stuck += -e
                continue
            m = (a + b) / 2
            take += [(a, m, l, d + 1), (m, b, r, d + 1)]
        if take:
            push(take)
