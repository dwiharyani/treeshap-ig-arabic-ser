"""Shared settings, input tables and statistics."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
CORPORA = ("SAUDI", "YSED", "ERDMA", "KEDAS")
EMOTIONS = ("Angry", "Happy", "Neutral", "Sad")
CONCEPTS = ("Loudness change", "Pitch movement", "Spectral change", "Voicing transition")
ENCODERS = ("XLS-R", "WavLM", "HuBERT")
SETTINGS = json.loads((REPO / "data/model_settings.json").read_text())
FEATURES = SETTINGS["descriptors"]
CONCEPT_DESCRIPTORS = json.loads((REPO / "data/concept_descriptors.json").read_text())


def parser(description):
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, default=Path(os.environ.get("WORK", "work")), help="folder for audio, models and results")
    return p


def threads():
    return int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))


def folder(work, name):
    d = Path(work) / name
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- recordings
def recording_ids(sha256):
    """First 16 characters of the SHA-256 of the prepared audio file; a second identical file gets the ending "-2"."""
    s = pd.Series(sha256).str[:16]
    return s + s.duplicated().map({True: "-2", False: ""})


def speaker_label(corpus, name):
    """Speaker (or source clip for SAUDI) from the published file name. It only fixes the order in which speakers are drawn."""
    s = name.split("::")[-1]
    if corpus == "YSED":
        return s.split("-")[4][:2]
    if corpus == "KEDAS":
        return s.split("__")[1].split("-")[0].strip()
    if corpus == "SAUDI":
        return "_clip".join(s.split("-")[:2])
    p = s.split("-")[0].split("_")
    if len(p) < 4:
        return "misc_chunk" if "chunk" in s else "misc_x"
    return f"{'female' if p[1].lower().startswith('f') else 'male'}_age{p[2]}_u{p[3]}"


def prompt(corpus, name):
    """Number of the spoken sentence: five per emotion in YSED, two in KEDAS; SAUDI and ERDMA are natural speech."""
    return name.split("-")[1] if corpus == "YSED" else name[-1] if corpus == "KEDAS" else ""


def load_recordings(work):
    """One row per recording: ID, corpus, emotion, partition, fold, speaker, local name and audio path.

    data/recordings.csv holds what the repository publishes; work/recordings.csv links the IDs to the local files.
    """
    public = pd.read_csv(REPO / "data/recordings.csv", dtype=dict(speaker=str))
    local = pd.read_csv(Path(work) / "recordings.csv", dtype=str)
    m = local.merge(public, on=["recording", "corpus"], how="left", validate="1:1")
    if len(m) != len(public) or m.emotion.isna().any():
        raise RuntimeError(f"{len(m)} local recordings, {m.emotion.isna().sum()} without an entry in data/recordings.csv; expected {len(public)}")
    m["label"] = m.emotion.map({e: i for i, e in enumerate(EMOTIONS)}).astype(int)
    m["draw_group"] = [speaker_label(c, n) for c, n in zip(m.corpus, m.name)]
    return m


def load_features(work, m):
    X = np.full((len(m), 88), np.nan)
    for c in CORPORA:
        i = np.flatnonzero(m.corpus == c)
        X[i] = pd.read_csv(Path(work) / f"features/{c}.csv").set_index("recording").loc[m.recording.iloc[i], FEATURES].to_numpy(float)
    if not np.isfinite(X).all():
        raise RuntimeError("non-finite descriptor values")
    return X


def load_hidden(work, m, encoder):
    """Mean of the last hidden states of one encoder, one row per recording."""
    H = np.full((len(m), 1024), np.nan, np.float32)
    for c in CORPORA:
        z = np.load(Path(work) / f"hidden/{encoder}_{c}.npz")
        row = {k: i for i, k in enumerate(z["recording"].astype(str))}
        i = np.flatnonzero(m.corpus == c)
        H[i] = z["mean"][[row[k] for k in m.recording.iloc[i]]]
    if not np.isfinite(H).all():
        raise RuntimeError(f"{encoder}: missing hidden states")
    return H


# ---------------------------------------------------------------- statistics
def center(S):
    """Class contrast of a score matrix (n x 4): subtract the mean over emotions."""
    return S - S.mean(axis=1, keepdims=True)


def rank_rows(V):
    """Ranks inside each row, scaled so that the product of two rows sums to their rank correlation."""
    from scipy.stats import rankdata

    R = rankdata(V, axis=1)
    R = R - R.mean(1, keepdims=True)
    return R / np.sqrt((R**2).sum(1, keepdims=True) + 1e-12)


def bh(p):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = np.empty(len(p))
    q[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    return np.minimum(q, 1)


class Speakers:
    """Mean over corpora with equal weight, with intervals from resampling speakers inside each corpus.

    Every quantity uses the same draws, so differences between quantities are paired.
    """

    def __init__(self, corpus, speaker, B=2000):
        corpus, speaker = np.asarray(corpus), np.asarray(speaker).astype(str)
        self.rows = {c: np.flatnonzero(corpus == c) for c in CORPORA if (corpus == c).any()}
        self.group = {c: np.unique(speaker[i], return_inverse=True)[1] for c, i in self.rows.items()}
        self.draws = {}
        for k, (c, g) in enumerate(self.group.items()):
            n = g.max() + 1
            self.draws[c] = np.random.default_rng(7 + k).integers(0, n, (B, n))

    def __call__(self, v, corpora=CORPORA):
        mean, boot = [], []
        for c in corpora:
            if c in self.rows:
                x, g, q = v[self.rows[c]], self.group[c], self.draws[c]
                total, n = np.bincount(g, x), np.bincount(g)
                mean.append(x.mean())
                boot.append(total[q].sum(1) / n[q].sum(1))
        boot = np.mean(boot, 0)
        return dict(value=float(np.mean(mean)), ci_low=float(np.quantile(boot, 0.025)), ci_high=float(np.quantile(boot, 0.975)))


def save_json(o, path):
    Path(path).write_text(json.dumps(o, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v)) + "\n")
