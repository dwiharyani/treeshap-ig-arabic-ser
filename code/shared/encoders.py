"""Frozen speech encoders with a linear classifier on the mean of the last hidden states."""

import re
from pathlib import Path

import numpy as np
import torch

SOURCES = {
    "XLS-R": ("facebook/wav2vec2-xls-r-300m", "Wav2Vec2"),
    "WavLM": ("microsoft/wavlm-large", "WavLM"),
    "HuBERT": ("facebook/hubert-large-ll60k", "Hubert"),
}
FILES = ("config.json", "preprocessor_config.json", "pytorch_model.bin")


def device():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        print("[WARN] no GPU visible, running on CPU", flush=True)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_encoder(work, name, dev="cpu"):
    """Build the encoder from its configuration and load the published weights, checking every weight by name and shape."""
    import transformers

    d, cls = Path(work) / "pretrained" / name, SOURCES[name][1]
    model = getattr(transformers, cls + "Model")(getattr(transformers, cls + "Config").from_json_file(str(d / "config.json")))
    want, new = model.state_dict(), {}
    for k, v in torch.load(d / "pytorch_model.bin", map_location="cpu", weights_only=True).items():
        k = re.sub(r"^(wav2vec2|wavlm|hubert)\.", "", k)
        if k not in want:  # two spellings of the same weight-normalised layer
            for a, b in (("weight_g", "parametrizations.weight.original0"), ("weight_v", "parametrizations.weight.original1")):
                if k.replace(a, b) in want:
                    k = k.replace(a, b)
                elif k.replace(b, a) in want:
                    k = k.replace(b, a)
        new[k] = v
    missing = [k for k in want if k not in new and k != "masked_spec_embed"]
    shape = [k for k in want if k in new and new[k].shape != want[k].shape]
    unused = [k for k in new if k not in want and k.startswith(("encoder.", "feature_"))]
    if missing or shape or unused:
        raise RuntimeError(f"{name}: checkpoint does not fit the model; missing {missing[:4]}, wrong shape {shape[:4]}, not used {unused[:4]}")
    model.load_state_dict({k: new.get(k, v) for k, v in want.items()}, strict=True)
    return model.float().eval().requires_grad_(False).to(dev)


def normalise(x):
    """Zero mean and unit variance, as the feature extractors of the three encoders do."""
    x = np.asarray(x, np.float32)
    return ((x - x.mean()) / np.sqrt(x.var() + 1e-7)).astype(np.float32)


def load_waveform(work, path):
    import soundfile as sf

    x, sr = sf.read(Path(work) / path, dtype="float32")
    if sr != 16000 or x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise RuntimeError(f"{path}: expected a mono 16 kHz recording")
    return normalise(x)


class Classifier(torch.nn.Module):
    """Recordings are processed one length at a time and never padded."""

    def __init__(self, encoder, W, b, attention_mask=False):
        super().__init__()
        self.encoder, self.attention_mask = encoder, attention_mask
        self.head = torch.nn.Linear(W.shape[1], W.shape[0])
        self.head.load_state_dict(dict(weight=torch.as_tensor(W, dtype=torch.float32), bias=torch.as_tensor(b, dtype=torch.float32)))
        self.eval().requires_grad_(False)

    def hidden(self, x):
        mask = torch.ones_like(x, dtype=torch.long) if self.attention_mask else None
        return self.encoder(x, attention_mask=mask, return_dict=True).last_hidden_state

    def forward(self, x):
        return self.head(self.hidden(x).mean(1))

    @torch.no_grad()
    def frame_scores(self, x, label):
        """Score of every frame for one emotion; their mean is the score of the recording."""
        s = (self.hidden(x[None])[0].double() @ self.head.weight.double().T + self.head.bias.double())[:, label].cpu().numpy()
        score = float(self(x[None])[0, label])
        if abs(s.mean() - score) > 1e-2:
            raise RuntimeError(f"frame scores do not average to the score of the recording ({s.mean():.4f}, {score:.4f})")
        return s


def load_classifier(work, name, corpus, dev, encoder=None):
    z = np.load(Path(work) / "models/linear_classifiers.npz")
    encoder = load_encoder(work, name, dev) if encoder is None else encoder
    return Classifier(encoder, z[f"{name}_{corpus}_W"], z[f"{name}_{corpus}_b"], attention_mask=name == "XLS-R").to(dev)


def fit_linear(X, y, p):
    """Full-batch AdamW on all training recordings with a fixed number of epochs."""
    torch.manual_seed(p["seed"])
    net = torch.nn.Linear(X.shape[1], 4)
    opt = torch.optim.AdamW(net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    x, t = torch.tensor(np.asarray(X, np.float32)), torch.tensor(np.asarray(y, np.int64))
    loss = torch.nn.CrossEntropyLoss()
    for _ in range(p["epochs"]):
        opt.zero_grad(set_to_none=True)
        loss(net(x), t).backward()
        opt.step()
    return net.weight.detach().numpy().copy(), net.bias.detach().numpy().copy()
