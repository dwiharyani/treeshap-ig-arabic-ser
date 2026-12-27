#!/usr/bin/env python3
"""Can the comparison detect agreement where agreement exists? Position of the event bins. CPU only.

ceiling     largest number of matches that the concept counts allow, and Cohen's kappa
same method TreeSHAP labels from two halves of the descriptors; IG labels with 10, 20 and 30 event bins
injected    a share of IG labels is replaced by the TreeSHAP labels
mappings    all 24 assignments of descriptor families to acoustic events
positions   where the event bins lie in the recording and in its amplitude envelope
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from common import *
from matching import *


def match_test(s, e, strata, B, rng):
    null = np.empty(B)
    for b in range(B):
        i = np.arange(len(e))
        for ix in strata:
            i[ix] = rng.permutation(ix)
        null[b] = (s == e[i]).mean()
    o = (s == e).mean()
    return dict(observed=100 * o, null_mean=100 * null.mean(), excess=100 * (o - null.mean()), null_sd=100 * null.std(ddof=1), p=two_sided(null, o))


def ceiling(s, e, strata):
    counts = [(np.bincount(s[ix], minlength=4), np.bincount(e[ix], minlength=4)) for ix in strata]
    top, chance = sum(np.minimum(i, j).sum() for i, j in counts) / len(s), sum((i * j).sum() / i.sum() for i, j in counts) / len(s)
    o = (s == e).mean()
    return dict(observed=100 * o, ceiling=100 * top, chance=100 * chance, kappa=(o - chance) / (1 - chance), kappa_at_ceiling=(top - chance) / (1 - chance))


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--B", type=int, default=20000)
    a = p.parse_args()
    out, rng, seed = folder(a.work, "positive_controls"), np.random.default_rng(20261112), 20261112
    m = test_recordings(a.work)
    mass, cues, values = load_ig_bins(a.work, m)["adaptive"], load_cues(a.work, m), treeshap_values(a.work, m)
    shares = concept_shares(values)
    excess = {k: all_excess(mass, cues, k) for k in (10, 20, 30)}
    d, S, E = per_recording(m, shares, excess[20])
    s, e, strata = S.argmax(1), E.argmax(1), groups(d)
    res = dict(recordings=len(d), ceiling=ceiling(s, e, strata))
    pd.DataFrame(
        [
            dict(corpus=c, emotion=q, n=len(ix), **ceiling(s[ix], e[ix], [np.arange(len(ix))]))
            for (c, q), ix in zip(d.groupby(["corpus", "emotion"]).indices, strata)
        ]
    ).to_csv(out / "ceiling_by_group.csv", index=False)

    # TreeSHAP labels from two halves of the descriptors of each concept
    row, pos = m.recording.isin(d.recording).to_numpy(), {f: i for i, f in enumerate(FEATURES)}
    half = [np.stack([np.abs(values[row])[:, [pos[f] for f in sorted(CONCEPT_DESCRIPTORS[c])[h::2]]].mean(1) for c in CONCEPTS], 1).argmax(1) for h in (0, 1)]
    res["treeshap_two_halves"] = dict(match_test(*half, strata, a.B // 4, rng), **{k: v for k, v in ceiling(*half, strata).items() if k != "observed"})
    res["treeshap_half_and_ig"] = match_test(half[0], e, strata, a.B // 4, rng)
    for k in (10, 30):
        q, _, F = per_recording(m, shares, excess[k])
        both = d[["recording", "corpus", "emotion"]].assign(first=e).merge(pd.DataFrame(dict(recording=q.recording, second=F.argmax(1))), on="recording")
        res[f"ig_20_and_{k}_bins"] = dict(recordings=len(both), **match_test(both["first"].to_numpy(), both["second"].to_numpy(), groups(both), a.B // 4, rng))

    rows = []
    for share in (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50):
        t = []
        for rep in range(5):
            r = np.random.default_rng(seed + rep)
            x, pick = e.copy(), r.choice(len(e), int(round(share * len(e))), replace=False)
            x[pick] = s[pick]
            t.append(match_test(s, x, strata, 2000, r))
        rows.append(
            dict(
                share=share,
                median_excess=np.median([x["excess"] for x in t]),
                median_p=np.median([x["p"] for x in t]),
                detected_of_5=sum(x["p"] < 0.05 for x in t),
            )
        )
    pd.DataFrame(rows).to_csv(out / "injected_agreement.csv", index=False)

    rows = [
        dict(mapping="".join(CONCEPTS[i][0] for i in q), stated=q == (0, 1, 2, 3), **match_test(s, np.array(q)[e], strata, 2000, rng))
        for q in itertools.permutations(range(4))
    ]
    pd.DataFrame(rows).drop(columns=["null_mean", "null_sd"]).sort_values("observed", ascending=False).to_csv(out / "alternative_mappings.csv", index=False)
    rows = []
    for c, g in d.groupby("corpus"):
        rows.append(dict(corpus=c, n=len(g), **match_test(s[g.index], e[g.index], groups(g), 4000, rng)))
    rows = pd.DataFrame(rows)
    rows.to_csv(out / "match_by_corpus.csv", index=False)
    res["corpora_weighted_equally"] = rows[["observed", "null_mean", "excess"]].mean().to_dict()

    # position of the event bins
    envelope = np.load(a.work / "cues/cues.npz")
    order = {k: i for i, k in enumerate(envelope["recording"].astype(str))}
    envelope, position = envelope["envelope"][[order[k] for k in m.recording]], {}
    level = rankdata(envelope, axis=1) / 100
    for j, c in enumerate(CONCEPTS):
        ok = np.isfinite(excess[20][:, j])
        bins = np.stack([np.argsort(np.where(np.isfinite(q), q, -np.inf), kind="stable")[-20:] for q in cues[ok, j]])
        x = 100 * excess[20][ok, j]
        position[c] = dict(
            mean_bin=bins.mean(),
            amplitude_percentile=100 * np.take_along_axis(level[ok], bins, 1).mean(),
            mean_excess=x.mean(),
            negative=100 * (x < 0).mean(),
            correlation_of_bin_and_excess=spearmanr(bins.mean(1), x).statistic,
        )
    res["event_positions"] = dict(centre_of_ig_mass=(mass @ np.arange(100)).mean(), concepts=position)
    save_json(res, out / "summary.json")
    print(json.dumps(res, indent=1, default=float))
