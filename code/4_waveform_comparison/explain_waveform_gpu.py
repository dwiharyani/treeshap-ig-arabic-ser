#!/usr/bin/env python3
"""RQ4: IG and Shapley values of 20 equal time segments of the waveform, with three references.

References: silence (all zero), quiet noise (white, 40 dB below the recording) and matched noise (the recording with random
phases: same spectrum and level, no time structure). IG and Shapley values always share the reference. Segments are also
removed in the order given by each explanation, to see which order lowers the score fastest. Up to 12 test recordings per
corpus and emotion, the same for every encoder.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from common import *
from encoders import device, load_classifier, load_encoder, load_waveform
from segment_ig import nodes, refine


def select(m, per_group):
    """Up to `per_group` test recordings per corpus and emotion, without second copies of identical files."""
    m = m[(m.partition == "test") & ~m.recording.str.endswith("-2")]
    rng = np.random.default_rng(SETTINGS["seed"])
    keep = [g if len(g) <= per_group else g.iloc[rng.choice(len(g), per_group, replace=False)] for _, g in m.groupby(["corpus", "emotion"])]
    m = pd.concat(keep).reset_index(drop=True)
    return m.assign(row=m.index)


class Segments:
    """Scores and gradients of one recording with time segments replaced by a reference."""

    def __init__(self, model, x, label, K, batch):
        self.x, self.K, self.batch = x, K, batch
        self.score = lambda v: model(v)[:, label]
        self.segment = torch.as_tensor(np.minimum(np.arange(len(x)) * K // len(x), K - 1), device=x.device)

    def run(self, v, gradient=False):
        try:
            if not gradient:
                with torch.no_grad():
                    return self.score(v).double()
            v = v.detach().requires_grad_(True)
            return torch.autograd.grad(self.score(v).sum(), v)[0].double()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(v) == 1:
                raise
            h = len(v) // 2
            self.batch = max(1, min(self.batch, h))
            return torch.cat([self.run(v[:h], gradient), self.run(v[h:], gradient)])

    def masked(self, masks, ref):
        """Score with the marked segments of the recording and the reference elsewhere."""
        k, n = torch.as_tensor(np.asarray(masks, bool), device=self.x.device), 2 * self.batch
        return torch.cat([self.run(torch.where(k[i : i + n][:, self.segment], self.x, ref)) for i in range(0, len(k), n)]).cpu().numpy()

    def ig(self, ref, gap, silent, max_evals):
        d, dev = self.x - ref, self.x.device

        def estimate(intervals):
            t, w, which = nodes(intervals)
            t, w, which = (
                torch.as_tensor(t, device=dev, dtype=torch.float32)[:, None],
                torch.as_tensor(w, device=dev)[:, None],
                torch.as_tensor(which, device=dev),
            )
            out, j = torch.zeros((len(intervals), self.K), dtype=torch.float64, device=dev), 0
            while j < len(t):
                n = self.batch
                g = self.run(ref + t[j : j + n] * d, True) * d.double()
                s = torch.zeros((len(g), self.K), dtype=torch.float64, device=dev).index_add_(1, self.segment, g)
                out.index_add_(0, which[j : j + n], w[j : j + n] * s)
                j += n
            return out.cpu().numpy()

        return refine(estimate, silent, max(0.02, 0.01 * abs(gap)), max(0.05, 0.02 * abs(gap)), max_evals)

    def shapley(self, ref, f0, f1, permutations, rng):
        """Antithetic permutations, split into two independent halves."""
        K, total, n = self.K, np.zeros((2, self.K)), np.zeros(2)
        for q in range(0, permutations, 2):
            o = rng.permutation(K)
            both = np.stack([o, o[::-1]])
            v = self.masked(np.concatenate([r[None] < np.arange(1, K)[:, None] for r in np.argsort(both, 1)]), ref).reshape(2, K - 1)
            for e in (0, 1):
                total[q // 2 % 2, both[e]] += np.diff(np.r_[f0, v[e], f1])
            n[q // 2 % 2] += 2
        return total.sum(0) / n.sum(), total[0] / n[0], total[1] / n[1]


def references(x, rng):
    spectrum = torch.fft.rfft(x)
    phase = torch.as_tensor(rng.uniform(0, 2 * np.pi, len(spectrum)), device=x.device, dtype=torch.float32)
    matched = torch.fft.irfft(spectrum.abs() * torch.exp(1j * phase), n=len(x))
    quiet = torch.as_tensor(rng.normal(size=len(x)), device=x.device, dtype=torch.float32) * x.std() * 0.01
    return {"silence": torch.zeros_like(x), "quiet noise": quiet, "matched noise": matched * x.std() / matched.std()}


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--encoder", required=True, choices=ENCODERS)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--per-group", type=int, default=12)
    p.add_argument("--segments", type=int, default=20)
    p.add_argument("--permutations", type=int, default=160)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--max-evals", type=int, default=30000)
    a = p.parse_args()
    K, dev, todo = a.segments, device(), select(load_recordings(a.work), a.per_group).iloc[a.shard :: a.nshards]
    f_seg, f_rem = (folder(a.work, "waveform") / f"{n}_{a.encoder}_{a.shard:02d}.csv" for n in ("segments", "removal"))
    done = set(pd.read_csv(f_rem).recording) if f_rem.exists() else set()
    if f_seg.exists():  # drop a recording that was cut off half-way
        d = pd.read_csv(f_seg)
        d[d.recording.isin(done)].to_csv(f_seg, index=False)
    encoder, current = load_encoder(a.work, a.encoder, dev), None
    for r in todo[~todo.recording.isin(done)].itertuples():
        t0 = time.time()
        if r.corpus != current:
            model, current = load_classifier(a.work, a.encoder, r.corpus, dev, encoder), r.corpus
        x, rng = torch.as_tensor(load_waveform(a.work, r.audio), device=dev), np.random.default_rng([SETTINGS["seed"], int(r.row)])
        game, refs = Segments(model, x, r.label, K, a.batch), references(x, rng)
        frames = model.frame_scores(x, r.label)
        frames = np.bincount(np.minimum(np.arange(len(frames)) * K // len(frames), K - 1), frames, K) / len(frames)
        base, orders, rows = dict(corpus=r.corpus, emotion=r.emotion, recording=r.recording, speaker=r.speaker), {"frame scores": frames}, []
        for name, ref in refs.items():
            f0, f1 = game.masked([[0] * K, [1] * K], ref)
            (loose, _), (ig, evals), error = game.ig(ref, f1 - f0, name == "silence", a.max_evals)
            sh, sh_a, sh_b = game.shapley(ref, f0, f1, a.permutations, rng)
            orders[f"IG, {name}"], orders[f"Shapley, {name}"] = ig, sh
            rows.append(
                pd.DataFrame(
                    dict(
                        **base,
                        reference=name,
                        segment=np.arange(K),
                        ig=ig,
                        ig_total_only=loose,
                        shapley=sh,
                        shapley_a=sh_a,
                        shapley_b=sh_b,
                        frame_score=frames,
                        score_gap=f1 - f0,
                        ig_residual=abs(ig.sum() - (f1 - f0)),
                        ig_segment_error=error,
                        evaluations=evals,
                    )
                )
            )
        removal = []
        for name, ref in refs.items():
            for order, v in orders.items():
                o = np.argsort(-v)
                removal.append((name, order, game.masked([np.isin(np.arange(K), o[:k], invert=True) for k in range(K + 1)], ref)))
            o = [rng.permutation(K) for _ in range(10)]
            removal.append(
                (name, "random", game.masked([np.isin(np.arange(K), q[:k], invert=True) for q in o for k in range(K + 1)], ref).reshape(10, K + 1).mean(0))
            )
        pd.concat(rows).to_csv(f_seg, mode="a", index=False, header=not f_seg.exists())
        pd.DataFrame([dict(**base, replaced_by=n, order=o, **{f"removed_{k:02d}": q[k] for k in range(K + 1)}) for n, o, q in removal]).to_csv(
            f_rem, mode="a", index=False, header=not f_rem.exists()
        )
        print(f"{r.corpus} {r.recording}: {time.time() - t0:.0f} s", flush=True)
