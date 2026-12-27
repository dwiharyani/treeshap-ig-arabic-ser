#!/usr/bin/env python3
"""Recompute the main numbers of the paper from the tables in results/. CPU only, about a minute.

Prints each recomputed value beside the value in the paper and stops with an error if one differs.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
CORPORA = ("SAUDI", "YSED", "ERDMA", "KEDAS")
failed = []


def check(name, value, paper, tolerance):
    ok = abs(value - paper) <= tolerance
    failed.extend([] if ok else [name])
    print(f"{'ok  ' if ok else 'DIFF'} {name:<72}{value:>10.4f}   paper {paper:g}")


def rank_correlation(a, b):
    a, b = (pd.DataFrame(v).rank(axis=1).to_numpy() for v in (a, b))
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a**2).sum(1) * (b**2).sum(1))


print("RQ1: concentration of IG in time")
d = pd.read_csv(RESULTS / "concept_match/ig_mass_100_bins.csv.gz")
top = pd.Series(100 * np.sort(d[[c for c in d if c.startswith("bin_")]].to_numpy(), axis=1)[:, -20:].sum(1))
top = top.groupby([d.corpus, d.emotion]).mean()
check("lowest group mean, mass in the top 20 bins (%)", top.min(), 46.0, 0.05)
check("highest group mean (%)", top.max(), 54.5, 0.05)

print("\nRQ2: match of the dominant concepts")
d = pd.read_csv(RESULTS / "concept_match/match_per_recording_adaptive.csv")
s, g = d.treeshap_concept.to_numpy(), d.ig_concept.to_numpy()
strata = [np.asarray(i) for i in d.groupby(["corpus", "emotion"]).indices.values()]
expected = 100 * sum(np.bincount(s[i], minlength=4) @ np.bincount(g[i], minlength=4) / len(i) for i in strata) / len(d)
observed, rng, null = 100 * (s == g).mean(), np.random.default_rng(20261112), np.empty(20000)
for b in range(len(null)):
    null[b] = 100 * sum((s[i] == g[rng.permutation(i)]).sum() for i in strata) / len(d)
check("recordings", len(d), 996, 0)
check("observed match rate (%)", observed, 19.8, 0.05)
check("mean after re-pairing (%)", expected, 19.9, 0.05)
check("two-sided permutation p", (1 + (np.abs(null - expected) >= abs(observed - expected) - 1e-9).sum()) / (len(null) + 1), 0.9586, 0.02)
check("smallest detectable excess (points)", (1.96 + 0.8416) * null.std(), 2.7, 0.05)
summary = json.loads((RESULTS / "concept_match/summary.json").read_text())
check("complete IG, adaptive integration", summary["completeness_adaptive"]["complete"], 998, 0)
check("complete IG, 32 steps", summary["completeness_steps32"]["complete"], 36, 0)

print("\nRQ3: agreement on the 88 descriptors")
d = pd.read_csv(RESULTS / "descriptor_agreement/same_map_agreement.csv")
d = d[(d.corpora == "4 corpora") & (d.comparison == "same reference (32 recordings)")].agreement
check("IG and Shapley values, same function and reference, lowest", d.min(), 0.949, 0.0006)
check("same, highest", d.max(), 0.996, 0.0006)
d = pd.read_csv(RESULTS / "descriptor_agreement/agreement_lost.csv")
d = d[(d.network == "medium network") & (d.corpora == "4 corpora")].set_index("changed").agreement_lost
for change, paper in dict(explainer=0.002, reference=0.103, model=0.102, form=0.115, all=0.250).items():
    check(f"agreement lost: {change}", d[change], paper, 0.0006)

print("\nRQ4: agreement on 20 waveform segments")
d = pd.read_csv(RESULTS / "waveform/segments.csv.gz")
PAPER = {"XLS-R": (0.138, 0.217, 0.136), "WavLM": (0.226, 0.244, 0.281), "HuBERT": (0.209, 0.300, 0.203)}
for encoder, values in PAPER.items():
    for reference, paper in zip(("silence", "quiet noise", "matched noise"), values):
        q = d[(d.encoder == encoder) & (d.reference == reference)].pivot(index=["corpus", "recording"], columns="segment", values=["ig", "shapley"])
        r = pd.Series(rank_correlation(q["ig"].to_numpy(), q["shapley"].to_numpy()))
        check(f"IG and Shapley values, {encoder}, {reference}", r.groupby(q.index.get_level_values(0)).mean().mean(), paper, 0.0006)
d = pd.read_csv(RESULTS / "waveform/removal.csv.gz")
columns = [c for c in d if c.startswith("removed_")][1:-1]
for encoder, paper in {"XLS-R": 0.083, "WavLM": 0.128, "HuBERT": 0.419}.items():
    q = d[d.encoder == encoder].assign(score=lambda v: v[columns].mean(axis=1))
    ig = q[q.order == "IG, " + q.replaced_by].groupby(["corpus", "recording"]).score.mean()
    frames = q[q.order == "frame scores"].groupby(["corpus", "recording"]).score.mean()
    check(f"score drop, frame scores minus IG, {encoder} (logits)", (ig - frames).groupby(level=0).mean().mean(), paper, 0.0006)

print(f"\n{len(failed)} value(s) differ: {failed}" if failed else "\nAll values agree with the paper.")
raise SystemExit(bool(failed))
