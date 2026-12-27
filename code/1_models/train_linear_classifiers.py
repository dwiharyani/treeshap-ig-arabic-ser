#!/usr/bin/env python3
"""Linear classifiers on the hidden states of XLS-R, WavLM and HuBERT.

RQ1, RQ2 and RQ4: one classifier per corpus, fitted on the development partition and applied to the test partition.
RQ3: five classifiers per corpus, each applied to a fold whose speakers it has not seen.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from common import *
from encoders import fit_linear

if __name__ == "__main__":
    a = parser(__doc__).parse_args()
    torch.set_num_threads(threads())
    m = load_recordings(a.work)
    y, corpus, fold, partition = m.label.to_numpy(), m.corpus.to_numpy(), m.fold.to_numpy(), m.partition.to_numpy()
    weights, rows = {}, []
    for name in ENCODERS:
        H, scores, predictions = load_hidden(a.work, m, name), np.full((len(m), 4), np.nan), []
        for c in CORPORA:
            dev, test = (np.flatnonzero((corpus == c) & (partition == p)) for p in ("development", "test"))
            W, b = fit_linear(H[dev], y[dev], SETTINGS["linear_classifier"])
            weights[f"{name}_{c}_W"], weights[f"{name}_{c}_b"] = W, b
            pred = (H[test] @ W.T + b).argmax(1)
            predictions.append(pd.DataFrame(dict(recording=m.recording.iloc[test], corpus=c, label=y[test], prediction=pred)))
            rows.append(dict(encoder=name, corpus=c, setting="test partition", recordings=len(test), macro_f1=f1_score(y[test], pred, average="macro")))
            used = np.flatnonzero((corpus == c) & (fold >= 0))
            for k in range(5):
                tr, te = used[fold[used] != k], used[fold[used] == k]
                W, b = fit_linear(H[tr], y[tr], SETTINGS["linear_classifier"])
                scores[te] = H[te] @ W.T + b
            rows.append(
                dict(
                    encoder=name, corpus=c, setting="unseen speakers", recordings=len(used), macro_f1=f1_score(y[used], scores[used].argmax(1), average="macro")
                )
            )
        pd.concat(predictions).to_csv(folder(a.work, "predictions") / f"{name}.csv", index=False)
        np.savez_compressed(folder(a.work, "scores") / f"{name}.npz", scores=scores)
    np.savez(folder(a.work, "models") / "linear_classifiers.npz", **weights)
    rows = pd.DataFrame(rows)
    rows.to_csv(folder(a.work, "tables") / "performance_encoders.csv", index=False)
    print(rows.pivot_table(index=["setting", "encoder"], columns="corpus", values="macro_f1").round(3).to_string())
