#!/usr/bin/env python3
"""Convert the corpora to mono 16 kHz WAV files and link them to the recording IDs of data/recordings.csv.

Expected input: one folder per corpus, <audio>/SAUDI, <audio>/YSED, <audio>/ERDMA and <audio>/KEDAS, with the WAV files
under their published names at any depth. The corpora must be obtained from their providers.

The ID of a recording is computed from the converted audio, so it can only be found by someone who has the corpus.
Files that are not part of the study are ignored. Output: work/audio/ and work/recordings.csv (local names, not published).
"""

import hashlib
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from common import *


def convert(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    info = sf.info(source)
    if info.samplerate == 16000 and info.channels == 1 and info.subtype == "PCM_16":
        shutil.copyfile(source, target)
        return
    x, sr = sf.read(source, dtype="float32", always_2d=True)
    x = np.mean(x, axis=1).astype(np.float32)
    if sr != 16000:
        g = math.gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    sf.write(target, np.clip(x, -1, 1), 16000, format="WAV", subtype="PCM_16")  # no loudness normalisation


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--audio", type=Path, required=True)
    a = p.parse_args()
    public = pd.read_csv(REPO / "data/recordings.csv", dtype=str).set_index("recording")
    rows = []
    for c in CORPORA:
        for f in sorted((a.audio / c).rglob("*.[wW][aA][vV]")):
            target = Path("audio") / c / f.relative_to(a.audio / c).with_suffix(".wav")
            if not (a.work / target).exists():
                convert(f, a.work / target)
            stem = f"{f.parent.name}__{f.stem}" if c == "KEDAS" and "__" not in f.stem else f.stem  # actor-01/001-f-01-E1-01.wav
            rows.append(dict(corpus=c, stem=stem, audio=str(target), sha256=hashlib.sha256((a.work / target).read_bytes()).hexdigest()))
    d = pd.DataFrame(rows)
    known = public.emotion.to_dict()
    d["emotion"] = d.sha256.str[:16].map(known)
    print(f"{d.emotion.isna().sum()} files are not part of the study and are ignored")
    d = d.dropna(subset=["emotion"])
    d["name"] = np.where(d.corpus.isin(["SAUDI", "ERDMA"]), d.emotion + "::" + d.stem, d.stem)
    d["part"] = np.where(d.corpus == "SAUDI", d.sha256.str[:16].map(public.partition), "")  # fixed order of the recordings
    d = pd.concat([d[d.corpus == c].sort_values(["part", "emotion", "name"]) for c in CORPORA])
    d["recording"] = recording_ids(d.sha256.to_numpy()).to_numpy()
    d = d[d.recording.isin(public.index)]
    for c, n in public.corpus.value_counts()[list(CORPORA)].items():
        print(f"{c}: {(d.corpus == c).sum()} of {n} recordings found")
    if len(d) != len(public):
        sys.exit("[STOP] The audio files are incomplete or differ from the published ones.")
    d[["recording", "corpus", "name", "audio"]].to_csv(a.work / "recordings.csv", index=False)
