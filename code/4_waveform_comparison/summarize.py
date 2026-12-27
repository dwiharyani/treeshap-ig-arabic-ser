#!/usr/bin/env python3
"""RQ4: agreement of IG and Shapley values on the waveform, and score drop when segments are removed. CPU only."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from common import *

REFERENCES = ("silence", "quiet noise", "matched noise")
COMPARISONS = {
    "IG vs Shapley": ("ig", "shapley"),
    "Shapley, two parts": ("shapley_a", "shapley_b"),
    "IG vs frame scores": ("ig", "frame_score"),
    "Shapley vs frame scores": ("shapley", "frame_score"),
}


def read(source, name, encoder):
    """From the working folder, or from the published tables if `source` is results/waveform."""
    f = source / f"{name}.csv.gz"
    if f.exists():
        return pd.read_csv(f).query("encoder == @encoder")
    return pd.concat([pd.read_csv(f) for f in sorted(source.glob(f"{name}_{encoder}_*.csv"))])


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--source", type=Path, help="folder with the per-recording tables (default: work/waveform)")
    a = p.parse_args()
    source, out = a.source or a.work / "waveform", folder(a.work, "waveform_agreement")
    seg = {e: read(source, "segments", e).sort_values(["reference", "corpus", "recording", "segment"]) for e in ENCODERS}
    removal = {e: read(source, "removal", e) for e in ENCODERS}
    K, W = int(seg["XLS-R"].segment.max()) + 1, {}
    for e, r in itertools.product(ENCODERS, REFERENCES):
        d = seg[e][seg[e].reference == r]
        W[e, r] = {k: d[k].to_numpy().reshape(-1, K) for k in ("ig", "shapley", "shapley_a", "shapley_b", "frame_score")}
        W[e, r]["info"] = d.iloc[::K].reset_index(drop=True)
    info = W["XLS-R", "silence"]["info"]
    keys = list(zip(info.corpus, info.recording))
    if any(list(zip(w["info"].corpus, w["info"].recording)) != keys for w in W.values()):
        raise RuntimeError("the encoders were not run on the same recordings")
    mean, rows, V = Speakers(info.corpus, info.speaker), [], {}

    def by_corpus(v):
        return {c: v[i].mean() for c, i in mean.rows.items()}

    for (e, r), (name, (p, q)) in itertools.product(W, COMPARISONS.items()):
        v = V[e, r, name] = (rank_rows(W[e, r][p]) * rank_rows(W[e, r][q])).sum(1)
        rows.append(dict(encoder=e, reference=r, comparison=name, recordings=len(v), **mean(v), **by_corpus(v)))
    pd.DataFrame(rows).to_csv(out / "agreement.csv", index=False)
    pd.DataFrame(
        [dict(encoder=e, reference=r, **mean(V[e, r, "IG vs Shapley"] - V[e, "silence", "IG vs Shapley"])) for e in ENCODERS for r in REFERENCES[1:]]
    ).to_csv(out / "change_from_silence.csv", index=False)

    columns, rows = [f"removed_{k:02d}" for k in range(1, K)], []
    for e in ENCODERS:
        P = {k: g.set_index(["corpus", "recording"]).loc[keys, columns].to_numpy() for k, g in removal[e].groupby(["replaced_by", "order"])}

        def drop(replaced_by, order):
            """Mean score below random removal, over all numbers of removed segments."""
            return (P[replaced_by, "random"] - P[replaced_by, order]).mean(1)

        def same(x):
            return np.mean([drop(r, f"{x}, {r}") for r in REFERENCES], 0)

        def other(x):
            return np.mean([drop(r, f"{x}, {q}") for r in REFERENCES for q in REFERENCES if q != r], 0)

        frames = np.mean([drop(r, "frame scores") for r in REFERENCES], 0)
        D = {
            "Shapley, same reference": same("Shapley"),
            "Shapley, other references": other("Shapley"),
            "frame scores": frames,
            "IG, same reference": same("IG"),
            "IG, other references": other("IG"),
            "Shapley minus IG, other references": other("Shapley") - other("IG"),
            "frame scores minus IG, same reference": frames - same("IG"),
        }
        rows += [dict(encoder=e, order=k, **mean(v), **by_corpus(v)) for k, v in D.items()]
    pd.DataFrame(rows).to_csv(out / "removal.csv", index=False)

    rows = []
    for (e, r), w in W.items():
        d, gap = w["info"], w["info"].score_gap.abs()
        rows.append(
            dict(
                encoder=e,
                reference=r,
                recordings=len(d),
                complete=int((d.ig_residual <= np.maximum(0.05, 0.05 * gap)).sum()),
                precise_per_segment=int((d.ig_segment_error <= np.maximum(0.05, 0.02 * gap) + 1e-9).sum()),
                median_gap=gap.median(),
                median_evaluations=d.evaluations.median(),
            )
        )
    pd.DataFrame(rows).to_csv(out / "ig_precision.csv", index=False)
    print(f"{len(info)} recordings per encoder, tables in {out}")
