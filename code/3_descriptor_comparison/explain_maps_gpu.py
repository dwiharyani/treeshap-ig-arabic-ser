#!/usr/bin/env python3
"""RQ3: IG and Shapley values on the same functions of the same 88 descriptors.

The scores of one classifier are predicted from the descriptors by a tree ensemble and by neural networks of three sizes, on
speakers that the maps have not seen. The training speakers are split into two halves with separate maps, so that every
comparison can be made between independently trained maps. All explainers of a map use the same reference recordings: the
training mean, or 32 training recordings. For CatBoost the classifiers themselves are explained as well.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier, CatBoostRegressor, Pool

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from common import *
from encoders import device
from map_explainers import Trees, net_ig, net_shapley

# width, layers, dropout, weight decay, noise added to the inputs during training
NETS = {"small network": (64, 2, 0.2, 0.05, 0.1), "medium network": (256, 3, 0.2, 0.05, 0.1), "large network": (1024, 4, 0.1, 0.01, 0.0)}


class Net(torch.nn.Module):
    """GELU network; the large one is a ReLU network with skip connections, a much less smooth function."""

    def __init__(self, width, layers, dropout, residual):
        super().__init__()
        self.first = torch.nn.Linear(88, width)
        self.hidden = torch.nn.ModuleList(torch.nn.Linear(width, width) for _ in range(layers - 1))
        self.last = torch.nn.Linear(width, 4)
        self.drop = torch.nn.Dropout(dropout)
        self.residual = residual
        self.f = torch.relu if residual else torch.nn.functional.gelu

    def forward(self, x):
        x = self.drop(self.f(self.first(x)))
        for layer in self.hidden:
            v = self.drop(self.f(layer(x)))
            x = x + v if self.residual else v
        return self.last(x)


def fit_net(x, t, cfg, seed, epochs, batch=64):
    width, layers, dropout, decay, noise = cfg
    torch.manual_seed(seed)
    net = Net(width, layers, dropout, width >= 1024).to(x.device)
    n = max(1, int(epochs * max(40, min(300, 60000 // len(x)))))
    lr = 2e-3 if width < 1024 else 5e-4
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=decay)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=n * int(np.ceil(len(x) / batch)))
    for _ in range(n):
        order = torch.randperm(len(x), device=x.device)
        for j in range(0, len(x), batch):
            b = order[j : j + batch]
            opt.zero_grad(set_to_none=True)
            ((net(x[b] + noise * torch.randn_like(x[b])) - t[b]) ** 2).mean().backward()
            opt.step()
            schedule.step()
    return net.eval().requires_grad_(False)


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--scores", required=True, choices=("CatBoost",) + ENCODERS)
    p.add_argument("--references", type=int, default=32)
    p.add_argument("--permutations", type=int, default=128)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--networks", type=int, default=3)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--folds", type=int, default=5)
    a = p.parse_args()
    dev, name = device(), a.scores
    torch.set_num_threads(threads())
    m = load_recordings(a.work)
    X, y, corpus, group, fold = load_features(a.work, m), m.label.to_numpy(), m.corpus.to_numpy(), m.draw_group.to_numpy(), m.fold.to_numpy()
    S = center(np.load(a.work / f"scores/{name}.npz")["scores"])
    for c in CORPORA:
        out = folder(a.work, "maps") / f"{name}_{c}.npz"
        if out.exists():
            print(f"[SKIP] {c}", flush=True)
            continue
        used, t0 = np.flatnonzero((corpus == c) & (fold >= 0)), time.time()
        row = np.full(len(m), -1)
        row[used] = np.arange(len(used))
        A, fitted, checks = {}, {}, []

        def put(key, i, v):
            A.setdefault(key, np.full((len(used), 88), np.nan, np.float32))[row[i]] = v

        for k in range(a.folds):
            tr, te = used[fold[used] != k], used[fold[used] == k]
            own, yt = np.arange(len(te)), y[te]
            speakers = np.random.default_rng(k).permutation(np.unique(group[tr]))
            ref = np.random.default_rng(100 + k).choice(tr, min(a.references, len(tr)), replace=False)
            if name == "CatBoost":
                model = CatBoostClassifier()
                model.load_model(str(a.work / f"models/catboost_{c}_fold{k}.cbm"))
                key, trees = "CatBoost classifier|0|", Trees(model, dev, center=True)
                v = np.asarray(model.get_feature_importance(Pool(X[te]), type="ShapValues"))[:, :, :-1]
                put(key + "TreeSHAP", te, (v - v.mean(1, keepdims=True))[own, yt])
                for nm, R in (("mean", X[tr].mean(0)[None]), ("set", X[ref])):
                    ig, sh = trees.explain(X[te], R, yt)
                    put(key + f"IG {nm}", te, ig)
                    put(key + f"Shapley {nm}", te, sh)
                    raw = [center(np.asarray(model.predict(v, prediction_type="RawFormulaVal")).reshape(len(v), 4)) for v in (X[te], R)]
                    gap = raw[0][own, yt] - raw[1][:, yt].mean(0)
                    checks.append(
                        dict(
                            fold=k,
                            map="CatBoost classifier",
                            reference=nm,
                            check="largest completeness error, IG and Shapley",
                            value=max(np.abs(ig.sum(1) - gap).max(), np.abs(sh.sum(1) - gap).max()),
                        )
                    )
            for h in (0, 1):
                t = tr[np.isin(group[tr], speakers[h::2])]
                mu, sd = X[t].mean(0), X[t].std(0) + 1e-9

                def scaled(v):  # every map sees the same standardised, clipped descriptors
                    return np.clip((v - mu) / sd, -6, 6).astype(np.float32)

                refs = {"mean": scaled(X[tr].mean(0)[None]), "set": scaled(X[ref])}  # same recordings for both halves
                Xt, Xe = scaled(X[t]), scaled(X[te])
                xt, xe, ye = torch.tensor(Xt, device=dev), torch.tensor(Xe, device=dev), torch.tensor(yt, device=dev)
                ym, ys = S[t].mean(0), S[t].std(0) + 1e-9
                Y, unit = (S[t] - ym) / ys, ys[yt][:, None]

                model = CatBoostRegressor(
                    loss_function="MultiRMSE",
                    iterations=300,
                    depth=5,
                    learning_rate=0.08,
                    l2_leaf_reg=3,
                    random_seed=h,
                    thread_count=threads(),
                    verbose=0,
                    allow_writing_files=False,
                ).fit(Xt, Y)
                fitted.setdefault(("trees", h), np.full((len(used), 4), np.nan))[row[te]] = model.predict(Xe) * ys + ym
                key, trees = f"trees|{h}|", Trees(model, dev)
                put(key + "TreeSHAP", te, np.asarray(model.get_feature_importance(Pool(Xe), type="ShapValues"))[:, :, :-1][own, yt] * unit)
                for nm, R in refs.items():
                    ig, sh = trees.explain(Xe, R, yt)
                    put(key + f"IG {nm}", te, ig * unit)
                    put(key + f"Shapley {nm}", te, sh * unit)

                for net, cfg in NETS.items():
                    models, key = [
                        fit_net(xt, torch.tensor(Y, dtype=torch.float32, device=dev), cfg, 1000 * h + s, a.epochs) for s in range(a.networks)
                    ], f"{net}|{h}|"
                    with torch.no_grad():
                        fitted.setdefault((net, h), np.full((len(used), 4), np.nan))[row[te]] = np.mean([f(xe).cpu().numpy() for f in models], 0) * ys + ym
                    for nm, R in refs.items():
                        R, ig, sh = torch.tensor(R, device=dev), 0, [0, 0]
                        for s, f in enumerate(models):
                            v, error = net_ig(f, xe, R, ye, a.steps)
                            ig = ig + v / len(models)
                            sh = [p + q / len(models) for p, q in zip(sh, net_shapley(f, xe, R, ye, a.permutations, s))]
                            checks.append(dict(fold=k, map=net, reference=nm, check="IG median relative completeness error", value=error))
                        put(key + f"IG {nm}", te, ig.cpu().numpy() * unit)
                        put(key + f"Shapley {nm}", te, ((sh[0] + sh[1]) / 2).cpu().numpy() * unit)
                        for q in (0, 1):
                            put(key + f"Shapley {nm} part{q}", te, sh[q].cpu().numpy() * unit)
            print(f"{c} fold {k}: {time.time() - t0:.0f} s", flush=True)
        done, rows = np.isfinite(A["trees|0|TreeSHAP"][:, 0]), []
        for (net, h), f in fitted.items():
            s = S[used[done]]
            rows.append(dict(corpus=c, map=net, model=name, half=h, r2=1 - ((s - f[done]) ** 2).sum() / ((s - s.mean(0)) ** 2).sum()))
        pd.DataFrame(rows).to_csv(a.work / f"maps/fit_{name}_{c}.csv", index=False)
        pd.DataFrame(checks).assign(corpus=c, model=name).to_csv(a.work / f"maps/checks_{name}_{c}.csv", index=False)
        np.savez(out, index=used, **A)
