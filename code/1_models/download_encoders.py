#!/usr/bin/env python3
"""Download XLS-R 300M, WavLM-Large and HuBERT-Large from Hugging Face and check that every weight fits."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from common import *
from encoders import FILES, SOURCES, load_encoder

if __name__ == "__main__":
    a = parser(__doc__).parse_args()
    for name, (repo, _) in SOURCES.items():
        d = folder(a.work, f"pretrained/{name}")
        if not all((d / f).exists() for f in FILES):
            from huggingface_hub import snapshot_download

            snapshot_download(repo, local_dir=str(d), allow_patterns=list(FILES))
        if not json.loads((d / "preprocessor_config.json").read_text())["do_normalize"]:
            sys.exit(f"[STOP] {name} expects waveforms without normalisation")
        with torch.no_grad():
            h = load_encoder(a.work, name)(torch.randn(1, 8000)).last_hidden_state
        if h.shape[-1] != 1024 or not torch.isfinite(h).all():
            sys.exit(f"[STOP] {name}: unexpected output {tuple(h.shape)}")
        print(f"{name}: ready", flush=True)
