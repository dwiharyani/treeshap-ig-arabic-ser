#!/usr/bin/env python3
"""Time course of the four acoustic concepts in every test recording, in 100 equal bins. CPU only."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from acoustic_events import acoustic_tracks
from common import *
from encoders import load_waveform

if __name__ == "__main__":
    a = parser(__doc__).parse_args()
    m = load_recordings(a.work)
    m = m[m.partition == "test"]
    cues, envelope = [], []
    for f in m.audio:
        tracks, series, _ = acoustic_tracks(load_waveform(a.work, f), 16000)
        cues.append([series[c] for c in CONCEPTS])
        envelope.append(tracks["waveform_max"] - tracks["waveform_min"])
    np.savez_compressed(folder(a.work, "cues") / "cues.npz", recording=m.recording.to_numpy(str), cues=np.array(cues), envelope=np.array(envelope))
    print(f"{len(m)} recordings")
