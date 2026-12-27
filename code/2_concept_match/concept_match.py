#!/usr/bin/env python3
"""RQ1 and RQ2: concentration of IG in time, and match of the dominant concepts of TreeSHAP and IG. CPU only.

TreeSHAP points to the concept with the largest share of absolute contribution. IG points to the concept whose events hold
the most attribution beyond circular shifts of the same events. Matches are compared with re-paired recordings.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from common import *
from matching import *


def speaker_interval(d, speaker, B, rng):
    """Matches beyond the expectation under re-pairing, with an interval from resampling speakers inside each corpus."""
    expected = np.empty(len(d))
    for ix in groups(d):
        expected[ix] = (np.bincount(d.ig_concept.iloc[ix], minlength=4) / len(ix))[d.treeshap_concept.iloc[ix]]
    beyond = d.match.to_numpy() - expected
    clusters = {c: [beyond[g.index[i]] for i in g.groupby(speaker[g.index]).indices.values()] for c, g in d.groupby("corpus")}
    boot = np.empty(B)
    for b in range(B):
        boot[b] = np.concatenate([v[i] for v in clusters.values() for i in rng.integers(0, len(v), len(v))]).mean()
    return dict(
        points=100 * beyond.mean(), ci_low=100 * np.quantile(boot, 0.025), ci_high=100 * np.quantile(boot, 0.975), speakers=sum(map(len, clusters.values()))
    )


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--B", type=int, default=20000)
    a = p.parse_args()
    out, rng = folder(a.work, "concept_match"), np.random.default_rng(20261112)
    m = test_recordings(a.work)
    mass, cues, shares, summary = load_ig_bins(a.work, m), load_cues(a.work, m), concept_shares(treeshap_values(a.work, m)), {}

    # completeness of IG
    f = (
        pd.concat([pd.read_csv(f) for f in sorted(a.work.glob("adaptive_ig/summary_*.csv"))])
        .drop_duplicates("recording")
        .set_index("recording")
        .loc[m.recording]
        .reset_index()
    )
    limit = np.maximum(0.05, 0.05 * f.endpoint_gap.abs())
    for k in mass:
        f[f"error_{k}"] = (f[f"{k}_sum"] - f.endpoint_gap).abs()
        f[f"complete_{k}"] = f[f"error_{k}"] <= limit
        summary[f"completeness_{k}"] = dict(
            recordings=len(f), complete=int(f[f"complete_{k}"].sum()), median_error=f[f"error_{k}"].median(), largest_error=f[f"error_{k}"].max()
        )
    f.groupby("corpus").agg(
        recordings=("recording", "size"),
        median_gap=("endpoint_gap", lambda v: v.abs().median()),
        median_error_steps32=("error_steps32", "median"),
        complete_steps32=("complete_steps32", "mean"),
        median_error_adaptive=("error_adaptive", "median"),
        complete_adaptive=("complete_adaptive", "mean"),
        median_evaluations=("adaptive_evaluations", "median"),
    ).to_csv(out / "completeness_by_corpus.csv")

    # match of the dominant concepts, 20 event bins
    excess = {(k, n): all_excess(mass[k], cues, n) for k, n in (("steps32", 20), ("adaptive", 10), ("adaptive", 20), ("adaptive", 30))}
    for k in ("steps32", "adaptive"):
        d, S, E = per_recording(m, shares, excess[k, 20])
        summary[f"match_{k}"] = repair_test(d, S, E, a.B, rng)[1]
        d.to_csv(out / f"match_per_recording_{k}.csv", index=False)
        summary[f"match_{k}"].update(
            recordings=len(d), matches=int(d.match.sum()), detectable_points=100 * (1.96 + 0.8416) * summary[f"match_{k}"]["match"]["null_sd"]
        )
    who = d[["recording"]].merge(m[["recording", "corpus", "draw_group", "local", "name"]], on="recording")
    speaker = who.draw_group.where(~who.draw_group.str.startswith("misc"), "UNKNOWN")
    speaker = speaker.where(who.corpus != "SAUDI", who.local).where(who.corpus != "KEDAS", who.name.str.split("__").str[0])
    summary["match_beyond_repairing"] = speaker_interval(d, speaker, 5000, rng)

    # tables by corpus and emotion for 10, 20 and 30 event bins, with a quarter of the re-pairings
    rows = []
    for n in (10, 20, 30):
        d, S, E = per_recording(m, shares, excess["adaptive", n])
        table, t = repair_test(d, S, E, a.B // 4, rng)
        table.to_csv(out / f"match_by_group_{n}_bins.csv", index=False)
        rows.append(
            dict(
                event_bins=n,
                recordings=len(d),
                **{f"{q}_{s}": t[q][s] for q in t for s in ("observed", "null_mean", "p")},
                groups_below_05=int((table.match_q < 0.05).sum()),
            )
        )
    pd.DataFrame(rows).to_csv(out / "event_bin_sensitivity.csv", index=False)

    # group means shown in the figures
    key = [m.corpus, m.emotion]
    top = pd.Series(100 * np.sort(mass["adaptive"], 1)[:, -20:].sum(1), name="mass_in_top_20_bins")
    pd.concat([top, pd.DataFrame(100 * excess["adaptive", 20], columns=CONCEPTS)], axis=1).groupby(key).mean().to_csv(out / "ig_by_group.csv")
    d, S, _ = per_recording(m, shares, excess["adaptive", 20])
    pd.DataFrame(100 * S, columns=CONCEPTS).groupby([d.corpus, d.emotion]).mean().to_csv(out / "treeshap_shares_by_group.csv")
    long = pd.DataFrame(excess["adaptive", 20], columns=CONCEPTS).assign(corpus=m.corpus, emotion=m.emotion, recording=m.recording)
    long.melt(["corpus", "emotion", "recording"], var_name="concept", value_name="excess").to_csv(out / "event_excess.csv", index=False)
    pd.DataFrame(mass["adaptive"], columns=[f"bin_{b:02d}" for b in range(100)]).assign(corpus=m.corpus, emotion=m.emotion, recording=m.recording).to_csv(
        out / "ig_mass_100_bins.csv.gz", index=False
    )

    # speakers of the test partition that also occur in the development partition; SAUDI has no speaker information
    r, rows = load_recordings(a.work), []
    r = r[~r.speaker.str.contains("unlabelled")]
    for c in CORPORA[1:]:
        dev, test = (r[(r.corpus == c) & (r.partition == q)].speaker for q in ("development", "test"))
        rows.append(
            dict(
                corpus=c,
                test_recordings=len(test),
                test_speakers=test.nunique(),
                development_speakers=dev.nunique(),
                test_speakers_in_development=len(set(test) & set(dev)),
                test_recordings_of_these_speakers=int(test.isin(set(dev)).sum()),
            )
        )
    pd.DataFrame(rows).to_csv(out / "speaker_overlap.csv", index=False)
    save_json(summary, out / "summary.json")
    print(json.dumps(summary, indent=1, default=float))
