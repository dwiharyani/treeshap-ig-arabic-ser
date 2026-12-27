#!/usr/bin/env python3
"""CatBoost classifiers on the 88 descriptors, with TreeSHAP values of the test recordings.

RQ1 and RQ2: one classifier per corpus, fitted on the development partition and applied to the test partition.
RQ3: five classifiers per corpus, each applied to a fold whose speakers it has not seen.
Tree number, depth, learning rate and regularisation were selected by cross-validation inside the development partition.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from common import *


def fit(corpus, X, y):
    return CatBoostClassifier(
        loss_function="MultiClass", random_seed=42, thread_count=threads(), verbose=0, allow_writing_files=False, **SETTINGS["catboost"][corpus]
    ).fit(X, y)


if __name__ == "__main__":
    a = parser(__doc__).parse_args()
    m = load_recordings(a.work)
    X, y, corpus = load_features(a.work, m), m.label.to_numpy(), m.corpus.to_numpy()
    fold, partition, models = m.fold.to_numpy(), m.partition.to_numpy(), folder(a.work, "models")
    predictions, scores, rows = [], np.full((len(m), 4), np.nan), []
    for c in CORPORA:
        dev, test = (np.flatnonzero((corpus == c) & (partition == p)) for p in ("development", "test"))
        model = fit(c, X[dev], y[dev])
        model.save_model(str(models / f"catboost_{c}.cbm"))
        pred = model.predict(X[test]).ravel().astype(int)
        shap = np.asarray(model.get_feature_importance(Pool(X[test], y[test]), type="ShapValues"))[:, :, :-1]
        np.savez_compressed(
            folder(a.work, "treeshap") / f"{c}.npz",
            recording=m.recording.iloc[test].to_numpy(str),
            label=y[test],
            prediction=pred,
            values=shap.transpose(0, 2, 1),
        )  # recordings x descriptors x emotions
        predictions.append(pd.DataFrame(dict(recording=m.recording.iloc[test], corpus=c, label=y[test], prediction=pred)))
        rows.append(dict(corpus=c, setting="test partition", recordings=len(test), macro_f1=f1_score(y[test], pred, average="macro")))
        used = np.flatnonzero((corpus == c) & (fold >= 0))
        for k in range(5):
            tr, te = used[fold[used] != k], used[fold[used] == k]
            model = fit(c, X[tr], y[tr])
            model.save_model(str(models / f"catboost_{c}_fold{k}.cbm"))
            scores[te] = model.predict(X[te], prediction_type="RawFormulaVal")
        rows.append(dict(corpus=c, setting="unseen speakers", recordings=len(used), macro_f1=f1_score(y[used], scores[used].argmax(1), average="macro")))
        print(f"{c}: done", flush=True)
    pd.concat(predictions).to_csv(folder(a.work, "predictions") / "CatBoost.csv", index=False)
    np.savez_compressed(folder(a.work, "scores") / "CatBoost.npz", scores=scores)
    rows = pd.DataFrame(rows)
    rows.to_csv(folder(a.work, "tables") / "performance_CatBoost.csv", index=False)
    print(rows.round(3).to_string(index=False))
