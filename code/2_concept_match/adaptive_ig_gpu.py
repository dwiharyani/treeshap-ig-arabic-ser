#!/usr/bin/env python3
"""Integrated Gradients of the XLS-R classifier for the emotion label of each test recording, silence as reference.

The path integral is computed twice: with 32 Gauss-Legendre steps, and adaptively until it is complete. IG counts as complete
when the attributions sum to the score difference between recording and reference within max(0.05, 5% of the difference).
"""

import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from adaptive_quadrature import adaptive, gl_nodes
from common import *
from encoders import device, load_classifier, load_encoder, load_waveform


def bins100(x):
    edge = [int(b * len(x) / 100) for b in range(101)]
    return np.array([x[i:j].sum() for i, j in zip(edge[:-1], edge[1:])])


class PathGradients:
    """Gradients of the score along the straight path from silence to the recording; halves the batch if memory runs out."""

    def __init__(self, model, x, label, batch):
        self.score = lambda v: model(v)[:, label]
        self.x, self.batch = x, batch

    def __call__(self, alphas):
        k = 0
        while k < len(alphas):
            try:
                v = (torch.as_tensor(alphas[k : k + self.batch], device=self.x.device, dtype=torch.float32)[:, None] * self.x).requires_grad_(True)
                g = torch.autograd.grad(self.score(v).sum(), v)[0].double()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if self.batch == 1:
                    raise
                self.batch //= 2
                continue
            yield k, g
            k += len(g)


def ig_fixed(path, steps=32):
    t, w = np.polynomial.legendre.leggauss(steps)
    t, w = (t + 1) / 2, torch.as_tensor(w / 2, device=path.x.device)[:, None]
    total = sum((w[k : k + len(g)] * g).sum(0) for k, g in path(t))
    return (total * path.x.double()[0]).cpu().numpy(), steps


def ig_adaptive(path, tolerance, max_evals):
    store, xd, key = {}, path.x.double()[0], itertools.count()

    def evaluate(intervals, chunk=128):
        out = []
        for s in range(0, len(intervals), chunk):
            part = intervals[s : s + chunk]
            t, w, which = gl_nodes(part)
            v = torch.zeros((len(part), len(xd)), device=xd.device, dtype=torch.float64)
            for k, g in path(t):
                weight = torch.as_tensor(w[k : k + len(g)], device=xd.device)[:, None]
                v.index_add_(0, torch.as_tensor(which[k : k + len(g)], device=xd.device), weight * g)
            for row in v:
                n = next(key)
                store[n] = row.clone()
                out.append((float(row @ xd), n))
        return out

    accepted, _, info = adaptive(evaluate, store.pop, tolerance, max_evals=max_evals)
    return (sum(store[k] for k in accepted) * xd).cpu().numpy(), info["evals"]


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--max-evals", type=int, default=12000)
    a = p.parse_args()
    m, dev = load_recordings(a.work), device()
    todo = m[m.partition == "test"].iloc[a.shard :: a.nshards]
    f_sum, f_bins = (folder(a.work, "adaptive_ig") / f"{n}_{a.shard:02d}.csv" for n in ("summary", "bins"))
    done = set(pd.read_csv(f_sum).recording) if f_sum.exists() else set()
    encoder, model, current = load_encoder(a.work, "XLS-R", dev), None, None
    for r in todo[~todo.recording.isin(done)].itertuples():
        t0 = time.time()
        if r.corpus != current:
            model, current = load_classifier(a.work, "XLS-R", r.corpus, dev, encoder), r.corpus
        x = torch.as_tensor(load_waveform(a.work, r.audio), device=dev)[None]
        with torch.no_grad():
            gap = float(model(x)[0, r.label]) - float(model(torch.zeros_like(x))[0, r.label])
        path, row, bins = PathGradients(model, x, r.label, a.batch), dict(recording=r.recording, corpus=r.corpus, emotion=r.emotion, endpoint_gap=gap), {}
        for name, (ig, evals) in (("steps32", ig_fixed(path)), ("adaptive", ig_adaptive(path, max(0.02, 0.01 * abs(gap)), a.max_evals))):
            mass = bins100(np.abs(ig))
            bins[name] = mass / mass.sum()
            row[f"{name}_sum"], row[f"{name}_evaluations"] = ig.sum(), evals
        row["seconds"] = time.time() - t0
        b = pd.DataFrame(dict(recording=r.recording, corpus=r.corpus, emotion=r.emotion, bin=range(100), **bins))
        b.to_csv(f_bins, mode="a", index=False, header=not f_bins.exists())
        pd.DataFrame([row]).to_csv(f_sum, mode="a", index=False, header=not f_sum.exists())
        print(
            f"{r.corpus} {r.recording}: gap {gap:+.3f}, error with 32 steps {abs(row['steps32_sum'] - gap):.3f}, adaptive {abs(row['adaptive_sum'] - gap):.4f}",
            flush=True,
        )
