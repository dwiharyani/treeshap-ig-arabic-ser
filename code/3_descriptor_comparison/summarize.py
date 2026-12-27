#!/usr/bin/env python3
"""RQ3: agreement of IG and Shapley values for CatBoost and XLS-R, and agreement lost by one change at a time. CPU only.

Agreement is the rank correlation of the 88 contributions inside a recording, averaged with equal weight for the corpora.
Intervals come from resampling speakers. The comparison "re-paired" pairs a recording with another one of the same corpus,
emotion and prompt.
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from common import *

MODELS = ("CatBoost", "XLS-R")
NETS = ("small network", "medium network", "large network")
SETS = {"4 corpora": CORPORA, "without KEDAS": CORPORA[:3], **{c: (c,) for c in CORPORA}}
CHANGES = ("explainer", "reference", "model", "form", "all")
BOTH, H = ("IG set", "Shapley set"), (0, 1)


def descriptor(f):
    """eGeMAPS functional -> low-level descriptor."""
    b = f.split("_sma3")[0]
    for q in ("alphaRatio", "hammarbergIndex", "spectralFlux"):
        if b.startswith(q):
            return q
    if b.startswith("mfcc"):
        return b[:5]
    if b.startswith("slope"):
        return "slope500-1500" if "500-1500" in b else "slope0-500"
    if b in ("loudness", "loudnessPeaksPerSec", "equivalentSoundLevel_dBp"):
        return "loudness"
    return "voiced segments" if "oiced" in b else b


def comparisons():
    """(kind, map, name) -> pairs of contributions that are compared. A key is (scores, map, half, explainer)."""
    out = {}
    explainers = {
        "same reference (training mean)": ("IG mean", "Shapley mean"),
        "same reference (32 recordings)": ("IG set", "Shapley set"),
        "different references": ("IG mean", "Shapley set"),
    }
    classifier = ("CatBoost", "CatBoost classifier", 0)
    for name, (p, q) in explainers.items():
        out["same", "CatBoost classifier", name] = [((*classifier, p), (*classifier, q))]
        for f in ("trees",) + NETS:
            out["same", f, name] = [((u, f, h, p), (u, f, h, q)) for u in MODELS for h in H]
    treeshap = {"TreeSHAP vs IG, training mean": "IG mean", "TreeSHAP vs IG, 32 recordings": "IG set", "TreeSHAP vs Shapley, 32 recordings": "Shapley set"}
    for f, sources in (("CatBoost classifier", [classifier]), ("trees", [(u, "trees", h) for u in MODELS for h in H])):
        for name, q in treeshap.items():
            out["same", f, name] = [((*s, "TreeSHAP"), (*s, q)) for s in sources]
    for f in NETS:
        for r in ("mean", "set"):
            out["same", f, f"Shapley sampling, two parts ({r})"] = [
                ((u, f, h, f"Shapley {r} part0"), (u, f, h, f"Shapley {r} part1")) for u in MODELS for h in H
            ]
    for net in NETS:  # always between maps fitted on different halves of the speakers
        forms = ("trees", net)
        out["change", net, "nothing"] = [((u, f, 0, x), (u, f, 1, x)) for f in forms for u in MODELS for x in BOTH]
        out["change", net, "explainer"] = [((u, f, h, "IG set"), (u, f, 1 - h, "Shapley set")) for f in forms for u in MODELS for h in H]
        out["change", net, "reference"] = [((u, f, h, "IG mean"), (u, f, 1 - h, "IG set")) for f in forms for u in MODELS for h in H]
        out["change", net, "model"] = [(("CatBoost", f, h, x), ("XLS-R", f, 1 - h, x)) for f in forms for h in H for x in BOTH]
        out["change", net, "form"] = [((u, "trees", h, x), (u, net, 1 - h, x)) for u in MODELS for h in H for x in BOTH]
        out["change", net, "all"] = [(("CatBoost", "trees", h, "TreeSHAP"), ("XLS-R", net, 1 - h, "IG mean")) for h in H]
    return out


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--B", type=int, default=2000)
    a = p.parse_args()
    out, m, rng = folder(a.work, "descriptor_agreement"), load_recordings(a.work), np.random.default_rng(SETTINGS["seed"] + 5)
    V, index = {}, []
    for c in CORPORA:
        for name in MODELS:
            z = np.load(a.work / f"maps/{name}_{c}.npz")
            for k in z.files:
                if k != "index":
                    f, h, x = k.split("|")
                    V.setdefault((name, f, int(h), x), []).append(z[k])
        index.append(z["index"])
    V, index = {k: np.concatenate(v).astype(float) for k, v in V.items()}, np.concatenate(index)
    ok = np.isfinite(V["CatBoost", "trees", 0, "TreeSHAP"][:, 0])
    V, m = {k: v[ok] for k, v in V.items()}, m.iloc[index[ok]].reset_index(drop=True)
    R, corpus = {k: rank_rows(v).astype(np.float32) for k, v in V.items()}, m.corpus.to_numpy()

    # re-pairing inside corpus, emotion and prompt
    cell = pd.factorize(m.corpus + m.emotion + [prompt(c, n) for c, n in zip(m.corpus, m.name)])[0]
    order = np.argsort(cell, kind="stable")
    parts, back = np.split(order, np.flatnonzero(np.diff(cell[order])) + 1), np.argsort(order)
    pairing = [np.concatenate([rng.permutation(v) for v in parts])[back] for _ in range(200)][:50]

    pairs = comparisons()
    names = list(pairs)
    values = np.stack([np.mean([(R[u] * R[v]).sum(1) for u, v in q], 0) for q in pairs.values()], 1).astype(float)
    mean = {s: np.mean([values[corpus == c].mean(0) for c in cs], 0) for s, cs in SETS.items()}
    boot = {}
    for c in CORPORA:
        g = np.unique(m.draw_group[corpus == c], return_inverse=True)[1]
        total, n = np.stack([np.bincount(g, v) for v in values[corpus == c].T], 1), np.bincount(g)
        boot[c] = np.empty((a.B, len(names)))
        for b in range(a.B):
            i = rng.integers(0, len(n), len(n))
            boot[c][b] = total[i].sum(0) / n[i].sum()
    boot = {s: np.mean([boot[c] for c in cs], 0) for s, cs in SETS.items()}

    rows = []
    for j, (kind, f, name) in enumerate(names):
        null = np.mean([[np.mean([(R[u] * R[v][i]).sum(1)[corpus == c].mean() for u, v in pairs[kind, f, name][:4]]) for c in CORPORA] for i in pairing], 0)
        for s, cs in SETS.items():
            low, high = np.quantile(boot[s][:, j], [0.025, 0.975])
            rows.append(
                dict(
                    kind=kind,
                    map=f,
                    comparison=name,
                    corpora=s,
                    agreement=mean[s][j],
                    ci_low=low,
                    ci_high=high,
                    re_paired=np.mean([null[CORPORA.index(c)] for c in cs]),
                )
            )
    Q = pd.DataFrame(rows)
    Q[Q.kind == "same"].drop(columns="kind").to_csv(out / "same_map_agreement.csv", index=False)
    Q[Q.kind == "change"].drop(columns="kind").rename(columns=dict(map="network", comparison="changed")).to_csv(out / "one_change_at_a_time.csv", index=False)

    rows = []
    for net, s in itertools.product(NETS, SETS):
        j = {c: names.index(("change", net, c)) for c in ("nothing",) + CHANGES}
        lost = {c: (mean[s][j["nothing"]] - mean[s][j[c]], boot[s][:, j["nothing"]] - boot[s][:, j[c]]) for c in CHANGES}
        lost.update({f"{c} minus explainer": tuple(u - v for u, v in zip(lost[c], lost["explainer"])) for c in ("model", "form")})
        rows += [
            dict(network=net, corpora=s, changed=c, agreement_lost=o, ci_low=np.quantile(b, 0.025), ci_high=np.quantile(b, 0.975)) for c, (o, b) in lost.items()
        ]
    pd.DataFrame(rows).to_csv(out / "agreement_lost.csv", index=False)

    # which descriptors receive the importance
    descriptors, rows = np.array([descriptor(f) for f in FEATURES]), []
    for (name, f, h, x), v in V.items():
        if "part" not in x:
            s = np.abs(v) / np.abs(v).sum(1, keepdims=True)
            for c, e in itertools.product(CORPORA, EMOTIONS):
                g = s[((m.corpus == c) & (m.emotion == e)).to_numpy()].mean(0)
                rows += [dict(map=f, explainer=x, corpus=c, emotion=e, descriptor=d, share=100 * g[descriptors == d].sum()) for d in np.unique(descriptors)]
    pd.DataFrame(rows).groupby(["map", "explainer", "corpus", "emotion", "descriptor"]).share.mean().to_csv(out / "importance_shares.csv")
    for kind, name in dict(fit="map_fit", checks="numerical_checks").items():
        pd.concat([pd.read_csv(f) for f in sorted((a.work / "maps").glob(f"{kind}_*.csv"))]).to_csv(out / f"{name}.csv", index=False)
    print(f"{len(m)} recordings, tables in {out}")
