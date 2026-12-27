"""Dominant concepts of TreeSHAP and IG, and the test that re-pairs them inside corpus and emotion."""

import re

import numpy as np
import pandas as pd

from common import *

TIE = 0.005  # half a percentage point


def test_recordings(work):
    m = load_recordings(work)
    m = m[m.partition == "test"].copy()
    m["local"] = [re.sub(r"[^A-Za-z0-9._-]+", "_", re.sub(r"\.[^.]+$", "", n)) for n in m.name]
    return m.sort_values(["corpus", "emotion", "local"]).reset_index(drop=True)  # fixes the order of the random draws


def load_ig_bins(work, m):
    """IG mass per bin, recordings x 100, for the two ways of integrating."""
    d = pd.concat([pd.read_csv(f) for f in sorted(Path(work).glob("adaptive_ig/bins_*.csv"))]).drop_duplicates(["recording", "bin"])
    out = {k: d.pivot(index="recording", columns="bin", values=k).loc[m.recording].to_numpy() for k in ("steps32", "adaptive")}
    return {k: v / v.sum(1, keepdims=True) for k, v in out.items()}


def load_cues(work, m):
    z = np.load(Path(work) / "cues/cues.npz")
    row = {k: i for i, k in enumerate(z["recording"].astype(str))}
    return z["cues"][[row[k] for k in m.recording]]


def treeshap_values(work, m):
    """TreeSHAP values for the labelled emotion, recordings x descriptors."""
    out = {}
    for c in CORPORA:
        z = np.load(Path(work) / f"treeshap/{c}.npz")
        out.update(zip(z["recording"].astype(str), z["values"][np.arange(len(z["label"])), :, z["label"]]))
    return np.stack([out[k] for k in m.recording])


def concept_shares(values):
    """Share of the total absolute TreeSHAP value that falls on the descriptors of each concept."""
    v = np.abs(values)
    pos = {f: i for i, f in enumerate(FEATURES)}
    return np.stack([v[:, [pos[f] for f in CONCEPT_DESCRIPTORS[c]]].sum(1) for c in CONCEPTS], 1) / v.sum(1, keepdims=True)


def event_excess(mass, cue, k):
    """IG mass in the k bins where the cue is strongest, minus the mean over the 99 circular shifts of these bins."""
    ok = np.isfinite(cue)
    if ok.sum() < k or np.ptp(cue[ok]) < 1e-12:
        return np.nan
    event = np.zeros(100, bool)
    event[np.argsort(np.where(ok, cue, -np.inf), kind="stable")[-k:]] = True
    return mass[event].sum() - np.mean([mass[np.roll(event, s)].sum() for s in range(1, 100)])


def all_excess(mass, cues, k):
    return np.array([[event_excess(m, c, k) for c in q] for m, q in zip(mass, cues)])


def groups(m):
    return [np.asarray(i) for i in m.reset_index(drop=True).groupby(["corpus", "emotion"]).indices.values()]


def per_recording(m, shares, excess):
    """Table of the recordings in which all four concepts could be measured."""
    ok = np.isfinite(excess).all(1)
    d, S, E = m.loc[ok, ["corpus", "emotion", "recording"]].reset_index(drop=True), shares[ok], excess[ok]
    rs, re_ = (np.argsort(np.argsort(v, 1), 1) - 1.5 for v in (S, E))
    s, e = np.sort(S, 1), np.sort(E, 1)
    return (
        d.assign(
            treeshap_concept=S.argmax(1),
            ig_concept=E.argmax(1),
            match=(S.argmax(1) == E.argmax(1)).astype(int),
            shared_top_two=[len(set(i) & set(j)) / 2 for i, j in zip(np.argsort(S, 1)[:, -2:], np.argsort(E, 1)[:, -2:])],
            rank_correlation=(rs * re_).sum(1) / 5,
            ig_all_negative=(E < 0).all(1),
            ig_near_tie=e[:, -1] - e[:, -2] < TIE,
            treeshap_near_tie=s[:, -1] - s[:, -2] < TIE,
        ),
        S,
        E,
    )


def two_sided(null, observed):
    return (1 + np.sum(np.abs(null - null.mean()) >= abs(observed - null.mean()) - 1e-12)) / (len(null) + 1)


def repair_test(d, S, E, B, rng):
    """Re-pair the IG results with the TreeSHAP results inside corpus and emotion; returns the table by group and the overall test."""
    s2, e2 = np.argsort(S, 1)[:, -2:], np.argsort(E, 1)[:, -2:]
    s1, e1 = S.argmax(1), E.argmax(1)
    rs, rr = (np.argsort(np.argsort(v, 1), 1) - 1.5 for v in (S, E))

    def measure(i):
        return dict(
            match=(s1 == e1[i]).astype(float), shared_top_two=(s2[:, :, None] == e2[i][:, None]).sum((1, 2)) / 2, rank_correlation=(rs * rr[i]).sum(1) / 5
        )

    names, strata = list(d.groupby(["corpus", "emotion"]).indices), groups(d)
    observed = measure(np.arange(len(d)))
    null, total = {q: np.empty((B, len(strata))) for q in observed}, {q: np.empty(B) for q in observed}
    for b in range(B):
        i = np.arange(len(d))
        for ix in strata:
            i[ix] = rng.permutation(ix)
        for q, v in measure(i).items():
            total[q][b] = v.mean()
            null[q][b] = [v[ix].mean() for ix in strata]
    table = pd.DataFrame([dict(corpus=c, emotion=e, n=len(ix)) for (c, e), ix in zip(names, strata)])
    overall = {}
    for q, v in observed.items():
        o = np.array([v[ix].mean() for ix in strata])
        table[q], table[f"{q}_null"] = o, null[q].mean(0)
        table[f"{q}_null_low"], table[f"{q}_null_high"] = np.quantile(null[q], [0.025, 0.975], axis=0)
        table[f"{q}_p"] = [two_sided(null[q][:, j], o[j]) for j in range(len(strata))]
        table[f"{q}_q"] = bh(table[f"{q}_p"])
        overall[q] = dict(observed=v.mean(), null_mean=total[q].mean(), null_sd=total[q].std(ddof=1), p=two_sided(total[q], v.mean()))
    return table, overall
