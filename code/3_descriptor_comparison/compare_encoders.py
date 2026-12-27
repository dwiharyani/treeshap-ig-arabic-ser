#!/usr/bin/env python3
"""RQ3 and RQ4: the descriptor comparison repeated with WavLM and HuBERT in place of XLS-R. CPU only."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from common import *

NETS = ("small network", "medium network", "large network")
SETS = {"4 corpora": CORPORA, "without KEDAS": CORPORA[:3], **{c: (c,) for c in CORPORA}}
CHANGES = ("explainer", "reference", "model", "form", "all")
BOTH, H = ("IG set", "Shapley set"), (0, 1)


if __name__ == "__main__":
    a = parser(__doc__).parse_args()
    out, m = folder(a.work, "descriptor_agreement"), load_recordings(a.work)
    V, index = {}, []  # contributions by "scores|map|half|explainer"
    for c in CORPORA:
        for name in ("CatBoost",) + ENCODERS:
            z = np.load(a.work / f"maps/{name}_{c}.npz")
            if name == "CatBoost":
                index.append(z["index"])
            elif not np.array_equal(z["index"], index[-1]):
                raise RuntimeError(f"{name} {c}: recordings differ between the score maps")
            for k in z.files:
                if k != "index":
                    V.setdefault(f"{name}|{k}", []).append(z[k])
    V, index = {k: np.concatenate(v).astype(float) for k, v in V.items()}, np.concatenate(index)
    ok = np.all([np.isfinite(v[:, 0]) for v in V.values()], 0)
    V, m = {k: v[ok] for k, v in V.items()}, m.iloc[index[ok]]
    R, mean = {k: rank_rows(v).astype(np.float32) for k, v in V.items()}, Speakers(m.corpus, m.draw_group)

    def agree(pairs):
        return np.mean([(R["|".join(p)] * R["|".join(q)]).sum(1) for p, q in pairs], 0).astype(float)

    # the same map, both explainers
    rows = []
    same = {"same 32 references": ("IG set", "Shapley set"), "different references": ("IG mean", "Shapley set")}
    for e, f, (name, (p, q)) in itertools.product(ENCODERS, ("trees",) + NETS, same.items()):
        rows.append(dict(encoder=e, map=f, comparison=name, **mean(agree([((e, f, str(h), p), (e, f, str(h), q)) for h in H]))))
    pd.DataFrame(rows).to_csv(out / "same_map_by_encoder.csv", index=False)

    # one change at a time, always between maps fitted on different halves of the speakers
    rows = []
    for e, net in itertools.product(ENCODERS, NETS):
        two, forms = ("CatBoost", e), ("trees", net)
        v = dict(
            nothing=agree([((u, f, "0", x), (u, f, "1", x)) for f in forms for u in two for x in BOTH]),
            explainer=agree([((u, f, str(h), "IG set"), (u, f, str(1 - h), "Shapley set")) for f in forms for u in two for h in H]),
            reference=agree([((u, f, str(h), "IG mean"), (u, f, str(1 - h), "IG set")) for f in forms for u in two for h in H]),
            model=agree([(("CatBoost", f, str(h), x), (e, f, str(1 - h), x)) for f in forms for h in H for x in BOTH]),
            form=agree([((u, "trees", str(h), x), (u, net, str(1 - h), x)) for u in two for h in H for x in BOTH]),
            all=agree([(("CatBoost", "trees", str(h), "TreeSHAP"), (e, net, str(1 - h), "IG mean")) for h in H]),
        )
        for s, cs in SETS.items():
            row = dict(encoder=e, network=net, corpora=s)
            rows.append(dict(**row, changed="nothing", quantity="agreement", **mean(v["nothing"], cs)))
            rows += [dict(**row, changed=c, quantity="agreement lost", **mean(v["nothing"] - v[c], cs)) for c in CHANGES]
            rows += [dict(**row, changed=c, quantity="lost beyond explainer", **mean(v["explainer"] - v[c], cs)) for c in ("reference", "model", "form")]
    pd.DataFrame(rows).to_csv(out / "agreement_lost_by_encoder.csv", index=False)

    # agreement between the four classifiers
    pd.DataFrame(
        [
            dict(first=u, second=w, network=n, **mean(agree([((u, f, str(h), x), (w, f, str(1 - h), x)) for f in ("trees", n) for h in H for x in BOTH])))
            for n in NETS
            for u, w in itertools.combinations_with_replacement(("CatBoost",) + ENCODERS, 2)
        ]
    ).to_csv(out / "agreement_between_models.csv", index=False)

    print(f"{len(m)} recordings, tables in {out}")
