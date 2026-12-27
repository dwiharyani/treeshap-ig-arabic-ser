#!/usr/bin/env python3
"""The 88 eGeMAPS v02 functionals of every recording, computed with openSMILE."""

import sys
from pathlib import Path

import opensmile
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from common import *

if __name__ == "__main__":
    a = parser(__doc__).parse_args()
    m = load_recordings(a.work)
    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02, feature_level=opensmile.FeatureLevel.Functionals)
    for c in CORPORA:
        s = m[m.corpus == c]
        d = pd.concat([smile.process_file(str(a.work / f)) for f in s.audio], ignore_index=True)
        if set(d.columns) != set(FEATURES):
            raise RuntimeError("the installed openSMILE returns other descriptors than the paper uses")
        d.insert(0, "recording", s.recording.to_numpy())
        d.to_csv(folder(a.work, "features") / f"{c}.csv", index=False)
        print(f"{c}: {len(d)} recordings", flush=True)
