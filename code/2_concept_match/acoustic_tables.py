#!/usr/bin/env python3
"""RQ1: descriptor values and TreeSHAP importance by corpus and emotion, test partition. CPU only."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from common import *
from matching import concept_shares

SHOWN = {
    "f0_semitone_mean": "F0semitoneFrom27.5Hz_sma3nz_amean",
    "loudness_mean": "loudness_sma3_amean",
    "spectral_flux_mean": "spectralFlux_sma3_amean",
    "voiced_segments_per_second": "VoicedSegmentsPerSec",
}


def hedges_g(a, b):
    n = len(a) + len(b) - 2
    pooled = np.sqrt(((len(a) - 1) * a.var(0, ddof=1) + (len(b) - 1) * b.var(0, ddof=1)) / n)
    return (a.mean(0) - b.mean(0)) / pooled * (1 - 3 / (4 * n - 1))


if __name__ == "__main__":
    a = parser(__doc__).parse_args()
    out, m = folder(a.work, "acoustics"), load_recordings(a.work)
    X, test = load_features(a.work, m), (m.partition == "test").to_numpy()
    X, m = X[test], m[test].reset_index(drop=True)
    row, V = {k: i for i, k in enumerate(m.recording)}, np.empty((len(m), 88, 4))
    for c in CORPORA:
        z = np.load(a.work / f"treeshap/{c}.npz")
        V[[row[k] for k in z["recording"].astype(str)]] = z["values"]
    label, corpus = m.label.to_numpy(), m.corpus.to_numpy()

    # importance of every descriptor for every emotion score
    rows = []
    for c in CORPORA:
        for j, e in enumerate(EMOTIONS):
            v = np.abs(V[corpus == c, :, j]).mean(0)
            rows.append(
                pd.DataFrame(dict(corpus=c, emotion=e, feature=FEATURES, mean_abs_shap=v)).assign(
                    rank=lambda d: d.mean_abs_shap.rank(ascending=False, method="first").astype(int)
                )
            )
    ranks = pd.concat(rows)
    ranks.to_csv(out / "treeshap_ranks.csv", index=False)

    # Angry against the other emotions
    angry, middle = ranks[ranks.emotion == "Angry"], np.median(X, 0)
    spread, rows = np.subtract(*np.quantile(X, [0.75, 0.25], axis=0)) / 1.349, []  # all test recordings of the four corpora
    for c in CORPORA:
        i, k = (corpus == c) & (label == 0), (corpus == c) & (label != 0)
        v = angry[angry.corpus == c].mean_abs_shap.to_numpy()
        rows.append(
            pd.DataFrame(
                dict(
                    feature=FEATURES,
                    corpus=c,
                    angry_n=i.sum(),
                    other_n=k.sum(),
                    median_robust_z=np.median((X[i] - middle) / spread, 0),
                    hedges_g=hedges_g(X[i], X[k]),
                    importance_share=100 * v / v.sum(),
                )
            )
        )
    d = pd.concat(rows)
    d["mean_importance_share"] = d.groupby("feature").importance_share.transform("mean")
    order = d.groupby("feature").mean_importance_share.first().sort_values(ascending=False).index[:12]
    d["figure_order"] = d.feature.map({f: i + 1 for i, f in enumerate(order)}).astype("Int64")
    d.to_csv(out / "angry_descriptors.csv", index=False)
    d.pivot(index="feature", columns="corpus", values="importance_share")[list(CORPORA)].corr(method="spearman").to_csv(
        out / "angry_rank_correlation.csv", index_label="corpus"
    )

    # medians and quartiles of four descriptors, and shares of the concepts for the labelled emotion
    share, rows = concept_shares(V[np.arange(len(m)), :, label]), []
    for (c, e), i in m.groupby(["corpus", "emotion"]).indices.items():
        r = dict(corpus=c, emotion=e, n=len(i))
        for name, f in SHOWN.items():
            r.update(zip((f"{name}_median", f"{name}_q25", f"{name}_q75"), np.quantile(X[i, FEATURES.index(f)], [0.5, 0.25, 0.75])))
        rows.append({**r, **{f"treeshap_share_{k.lower().replace(' ', '_')}": v for k, v in zip(CONCEPTS, share[i].mean(0))}})
    pd.DataFrame(rows).to_csv(out / "acoustics_by_group.csv", index=False)
