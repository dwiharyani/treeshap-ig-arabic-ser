#!/usr/bin/env python3
"""Mean of the last hidden states of one encoder for all recordings."""

import time
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from common import *
from encoders import device, load_encoder, load_waveform

if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--encoder", required=True, choices=ENCODERS)
    a = p.parse_args()
    m, dev, encoder = load_recordings(a.work), device(), None
    for c in CORPORA:
        out = folder(a.work, "hidden") / f"{a.encoder}_{c}.npz"
        if out.exists():
            print(f"[SKIP] {c}", flush=True)
            continue
        encoder = encoder or load_encoder(a.work, a.encoder, dev)
        s, H, t0 = m[m.corpus == c], [], time.time()
        for f in s.audio:
            x = torch.as_tensor(load_waveform(a.work, f), device=dev)[None]
            mask = dict(attention_mask=torch.ones_like(x, dtype=torch.long)) if a.encoder == "XLS-R" else {}
            with torch.no_grad():
                H.append(encoder(x, return_dict=True, **mask).last_hidden_state[0].double().mean(0).float().cpu().numpy())
        H = np.stack(H)
        if not np.isfinite(H).all():
            raise RuntimeError(f"{c}: non-finite values")
        np.savez(out, mean=H, recording=s.recording.to_numpy(str))
        print(f"{c}: {len(s)} recordings, {time.time() - t0:.0f} s", flush=True)
