#!/usr/bin/env python3
"""Draw Figures 2 to 10 of the paper from the tables in this repository.

    python3 figures/make_figures.py                 # all figures
    python3 figures/make_figures.py --only 5 6      # selected figures

Output: figures/out/*.pdf, 6.84 in wide with text of at least 7 pt. Needs numpy, pandas and matplotlib.
Figure 1 is LaTeX (fig_methodology.tex).
"""

import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
sys.path.insert(0, str(HERE))
import theme as th
from theme import *
import matplotlib, matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch
from matplotlib.text import Text

W = 6.84
CO = ["SAUDI", "YSED", "ERDMA", "KEDAS"]
EM = ["Angry", "Happy", "Neutral", "Sad"]
ROW = [(c, e) for c in CO for e in EM]
PX = ["Loudness change", "Pitch movement", "Spectral change", "Voicing transition"]
BASE = {
    "font.size": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "savefig.bbox": "standard",
    "ytick.color": NAVY,
    "xtick.color": NAVY,
}
sg = lambda x: (f"{x:+.1f}" if abs(x) >= 0.05 else "0.0").replace("-", "−")
s2 = lambda x: f"{x:+.2f}".replace("-", "−")
SEQ = LinearSegmentedColormap.from_list("wp", ["#FBFBFD", PINK])
SEQB = LinearSegmentedColormap.from_list("wb", ["#FBFBFD", BLUE])
CC = dict(SAUDI="#5E9AC4", YSED="#D9749F", ERDMA="#A0755E", KEDAS="#2E5279")
MK = dict(SAUDI="o", YSED="s", ERDMA="^", KEDAS="D")
NM = [
    "Loudness range",
    "F1 bandwidth",
    "Loudness variability",
    "Loudness peaks per second",
    "Shimmer",
    "Jitter",
    "Voiced-segment length, SD",
    "Spectral flux, voiced",
    "F2 variability",
    "Loudness falling slope",
    "Spectral slope, unvoiced",
    "F0, 80th percentile",
]
RN = {
    "F0semitoneFrom27.5Hz_sma3nz_stddevRisingSlope": ("F0 rising slope, SD", PINK, "-", "o"),
    "slopeUV500-1500_sma3nz_amean": ("Spectral slope, unvoiced", BLUE, "-", "s"),
    "spectralFluxV_sma3nz_amean": ("Spectral flux, voiced", SLATE, "--", "^"),
    "logRelF0-H1-H2_sma3nz_amean": ("H1–H2 difference", LAV, "-", "D"),
    "F0semitoneFrom27.5Hz_sma3nz_percentile20.0": ("F0, 20th percentile", NAVY, "--", "v"),
    "alphaRatioV_sma3nz_stddevNorm": ("Alpha ratio, voiced (variability)", "#A77F86", "-", "P"),
    "alphaRatioUV_sma3nz_amean": ("Alpha ratio, unvoiced", "#6C9DB4", ":", "X"),
}
ABS = LinearSegmentedColormap.from_list("abs_mass", ["#FBFBFD", "#F1DBE7", PINK], 256)
ECO = dict(Angry=PINK, Happy=BLUE, Neutral="#8C9CAF", Sad="#AE93CC")
F8 = {
    "loudness": "Loudness",
    "F0semitoneFrom27.5Hz": "Pitch",
    "alphaRatio": "Spectral shape",
    "hammarbergIndex": "Spectral shape",
    "slope0-500": "Spectral shape",
    "slope500-1500": "Spectral shape",
    "voiced segments": "Voicing and timing",
    "spectralFlux": "Spectral dynamics",
}


def fam8(d):
    if d in F8:
        return F8[d]
    if d.startswith("mfcc"):
        return "MFCC"
    if d.startswith(("F1", "F2", "F3")):
        return "Formants"
    return "Voice quality" if d.startswith(("jitter", "shimmer", "HNR", "logRel")) else "??"


FO = ["Loudness", "Pitch", "Spectral shape", "Spectral dynamics", "MFCC", "Formants", "Voice quality", "Voicing and timing"]


def heat(ax, M, fmt, cmap, vmin, vmax, rows=None, cols=None, div=False, seps=()):
    A = np.asarray(M, float)
    n, m = A.shape
    ax.imshow(A, aspect="auto", cmap=cmap, norm=TwoSlopeNorm(0, vmin, vmax) if div else None, **({} if div else dict(vmin=vmin, vmax=vmax)))
    for i in range(n):
        for j in range(m):
            ax.text(j, i, fmt(A[i, j]), ha="center", va="center", fontsize=7, color=NAVY)
    for x in np.arange(0.5, m - 1):
        ax.axvline(x, c="w", lw=1.2)
    for y in np.arange(0.5, n - 1):
        ax.axhline(y, c="w", lw=2.6 if y in seps else 1)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=3)
    ax.set_xticks(range(m), cols if cols is not None else [])
    ax.set_yticks(range(n), rows if rows is not None else ["" for _ in range(n)])


def figure2():
    """Acoustics and TreeSHAP relevance for Angry"""
    TT = dict(loc="left", fontsize=7.5, fontweight="bold", color=NAVY, pad=5)
    na = [10, 43, 48, 150]
    nt = [26, 179, 195, 600]
    ca = [f"{c}\nn = {n}" for c, n in zip(CO, na)]
    ct = [f"{c}\nn = {n}" for c, n in zip(CO, nt)]
    sel = pd.read_csv(RES / "acoustics/angry_descriptors.csv").dropna(subset=["figure_order"])
    order = sel.sort_values("figure_order").feature.drop_duplicates().tolist()
    f2 = {
        k: sel.pivot(index="feature", columns="corpus", values=v).loc[order, CO]
        for k, v in dict(z="median_robust_z", g="hedges_g", s="importance_share").items()
    }
    rho = pd.read_csv(RES / "acoustics/angry_rank_correlation.csv", index_col=0).loc[CO, CO]
    fig, ax = plt.subplots(
        2, 2, figsize=(W, 4.75), gridspec_kw=dict(left=0.235, right=0.992, top=0.955, bottom=0.072, wspace=0.17, hspace=0.33)
    )
    heat(ax[0, 0], f2["z"], sg, CMAP, -3, 3, NM, ca, True)
    ax[0, 0].set_title("A. Shift of Angry recordings (robust z)", **TT)
    heat(ax[0, 1], f2["g"], sg, CMAP, -2.2, 2.2, None, ca, True)
    ax[0, 1].set_title("B. Angry vs. other emotions (g)", **TT)
    heat(ax[1, 0], f2["s"], lambda x: f"{x:.1f}", SEQ, 0, 9, NM, ct)
    ax[1, 0].set_title("C. TreeSHAP share for Angry (%)", **TT)
    R = rho.values.copy()
    a = ax[1, 1]
    a.imshow(np.where(np.eye(4) > 0, 0, R), aspect="auto", cmap=CMAP, vmin=-0.4, vmax=0.4)
    for i in range(4):
        for j in range(4):
            a.text(j, i, "1" if i == j else s2(R[i, j]), ha="center", va="center", fontsize=7, color=GREY if i == j else NAVY)
    for x in (0.5, 1.5, 2.5):
        a.axvline(x, c="w", lw=1.2)
        a.axhline(x, c="w", lw=1.2)
    a.spines[:].set_visible(False)
    a.tick_params(length=0, pad=3)
    a.set_xticks(range(4), CO)
    a.set_yticks(range(4), CO)
    a.set_title("D. Rank similarity (Spearman ρ)", **TT)
    q_ = a.get_position()
    a.set_position([q_.x0 + 0.06, q_.y0, q_.width - 0.06, q_.height])
    return fig


def figure3():
    """TreeSHAP rankings across corpora"""
    TT = dict(loc="left", fontsize=7.5, fontweight="bold", color=NAVY, pad=5)
    rk = pd.read_csv(RES / "acoustics/treeshap_ranks.csv")
    PAIR = [("SAUDI", "YSED"), ("SAUDI", "ERDMA"), ("SAUDI", "KEDAS"), ("YSED", "ERDMA"), ("YSED", "KEDAS"), ("ERDMA", "KEDAS")]
    sr = pd.DataFrame(index=[f"{a}–{b}" for a, b in PAIR], columns=EM, dtype=float)
    jc = sr.copy()
    for a, b in PAIR:
        for em in EM:
            x = rk[(rk.corpus == a) & (rk.emotion == em)].set_index("feature")["rank"]
            y = rk[(rk.corpus == b) & (rk.emotion == em)].set_index("feature")["rank"].loc[x.index]
            A = set(x[x <= 10].index)
            B = set(y[y <= 10].index)
            sr.loc[f"{a}–{b}", em] = np.corrcoef(x.rank(), y.rank())[0, 1]
            jc.loc[f"{a}–{b}", em] = len(A & B) / len(A | B)
    sr7 = rk[rk.emotion == "Angry"].pivot(index="feature", columns="corpus", values="rank").loc[list(RN), CO]
    fig = plt.figure(figsize=(W, 3.75))
    g1 = fig.add_gridspec(1, 2, left=0.128, right=0.992, top=0.945, bottom=0.60, wspace=0.06)
    A, B = [fig.add_subplot(g1[i]) for i in (0, 1)]
    heat(A, sr, s2, CMAP, -0.4, 0.4, sr.index, EM, True)
    A.set_title("A. Similarity of 88 ranks (Spearman ρ)", **TT)
    heat(B, jc, lambda x: f"{x:.2f}", SEQB, 0, 0.45, None, EM)
    B.set_title("B. Overlap of the top 10 (Jaccard)", **TT)
    a = fig.add_axes([0.075, 0.07, 0.64, 0.385])
    a.axhspan(0.0, 10.5, color=BAND_BLUE, lw=0, zorder=0)
    for f, (n, c, l, m) in RN.items():
        a.plot(range(4), sr7.loc[f], c=c, ls=l, marker=m, ms=4, lw=1.3, label=n, zorder=3)
    for j, co in enumerate(CO):
        o = sr7[co].sort_values()
        y = o.values.astype(float)
        d = 7.6
        for _ in range(400):
            for i in range(len(y) - 1):
                if y[i + 1] - y[i] < d:
                    e_ = (d - (y[i + 1] - y[i])) / 2
                    y[i] -= e_
                    y[i + 1] += e_
            y = np.clip(y, 1, None) if y[0] < 1 else y
        for f, yy in zip(o.index, y):
            a.text(
                j + 0.06,
                yy,
                int(sr7.loc[f, co]),
                fontsize=7,
                color=NAVY if RN[f][1] == NAVY else tuple(np.array(matplotlib.colors.to_rgb(RN[f][1])) * 0.62),
                va="center",
                ha="left",
                zorder=5,
                path_effects=[pe.withStroke(linewidth=1.6, foreground="w")],
            )
    a.set_ylim(90, -3)
    a.set_xlim(-0.15, 3.25)
    a.set_yticks([1, 10, 20, 40, 60, 80])
    a.set_xticks(range(4), CO)
    style(a, "y")
    a.set_ylabel("Rank (1 = most important)", fontweight="normal")
    a.set_title("C. Rank of seven Angry descriptors in each corpus", **TT)
    a.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), handlelength=2.6, labelspacing=0.75)
    return fig


def figure4():
    """Measured acoustics of the 16 corpus-emotion groups"""
    TT = dict(loc="left", fontsize=7.5, fontweight="bold", color=NAVY, pad=5)
    ac = pd.read_csv(RES / "acoustics/acoustics_by_group.csv").set_index(["corpus", "emotion"])
    fig, ax = plt.subplots(
        2, 2, figsize=(W, 3.55), gridspec_kw=dict(left=0.07, right=0.992, top=0.885, bottom=0.062, wspace=0.17, hspace=0.38)
    )
    for a, (k, t, yl) in zip(
        ax.flat,
        [
            ("f0_semitone_mean", "A. Mean F0", "Semitones above 27.5 Hz"),
            ("loudness_mean", "B. Mean loudness", "eGeMAPS value"),
            ("spectral_flux_mean", "C. Mean spectral flux", "eGeMAPS value"),
            ("voiced_segments_per_second", "D. Voiced segments", "Segments per second"),
        ],
    ):
        for i, c in enumerate(CO):
            d = ac.loc[c].loc[EM]
            x = np.arange(4) + (i - 1.5) * 0.17
            a.vlines(x, d[k + "_q25"], d[k + "_q75"], color=CC[c], lw=1.8, alpha=0.55)
            a.plot(x, d[k + "_median"], MK[c], c=CC[c], ms=4.6, mec="w", mew=0.5, label=c)
        style(a, "y")
        a.set_xticks(range(4), EM)
        a.set_xlim(-0.5, 3.5)
        a.set_ylabel(yl, fontweight="normal")
        a.set_title(t, **TT)
        a.margins(y=0.06)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.53, 1.01), columnspacing=2)
    return fig


def figure5():
    """Temporal Integrated Gradients of the XLS-R classifier"""
    plt.rcParams["axes.labelweight"] = "bold"
    TT = dict(loc="left", fontsize=8, fontweight="bold", color=NAVY, pad=6)
    T = pd.read_csv(RES / "concept_match/ig_mass_100_bins.csv.gz").merge(
        pd.read_csv(RES / "performance/test_predictions.csv")[["recording", "XLS-R"]], on="recording"
    )
    T["correct"] = (T["XLS-R"] == T.emotion).astype(int)
    bins = [c for c in T if c.startswith("bin_")]
    dens = 100 * T.groupby(["corpus", "emotion"])[bins].mean().loc[ROW]
    top = T[["corpus", "emotion", "correct"]].assign(top=100 * np.sort(T[bins].to_numpy(), axis=1)[:, -20:].sum(axis=1))
    tg = (
        top.groupby(["corpus", "emotion"])
        .top.agg(mean="mean", p10=lambda x: np.percentile(x, 10), p90=lambda x: np.percentile(x, 90))
        .loc[ROW]
    )
    ex = pd.read_csv(RES / "concept_match/ig_by_group.csv").set_index(["corpus", "emotion"]).loc[ROW, PX]
    H = 5.15
    fig = plt.figure(figsize=(W, H))
    x1, x2, w1, w2 = 0.150, 0.632, 0.292, 0.292
    y1, y2, hh = 0.570, 0.075, 0.392
    A = fig.add_axes([x1, y1, w1, hh])
    B = fig.add_axes([x2, y1, w2 + 0.066, hh])
    Cx = fig.add_axes([x1 - 0.065, y2, w1 + 0.065, hh - 0.02])
    D = fig.add_axes([x2, y2, w2, hh - 0.02])
    lab = [f"{c} · {e}" for c, e in ROW]
    seps = (3.5, 7.5, 11.5)
    im = A.imshow(dens.values, aspect="auto", cmap=CMAP, norm=TwoSlopeNorm(1, 0, 3), extent=(0, 100, 15.5, -0.5), interpolation="nearest")
    A.set_yticks(range(16), lab)
    A.set_xticks([0, 20, 40, 60, 80, 100])
    A.set_xlabel("Relative recording time (%)")
    A.set_title("A. Temporal IG density by emotion", **TT)
    for z in seps:
        A.axhline(z, c="w", lw=2)

    def cbar(ax, im, label, ticks, tl):
        cx = ax.inset_axes([1.025, 0.10, 0.030, 0.80])
        cb = fig.colorbar(im, cax=cx)
        cb.outline.set_visible(False)
        cb.set_ticks(ticks, labels=tl)
        cx.tick_params(length=0, pad=2, labelsize=7, colors=GREY)
        cb.set_label(label, fontsize=7, color=NAVY, labelpad=2, fontweight="normal")

    cbar(A, im, "IG mass (% per bin)", [0, 1, 2, 3], ["0", "1", "2", "3"])
    for g in (0, 2):
        B.axhspan(g * 4 - 0.5, g * 4 + 3.5, color="#F6F8FB", lw=0, zorder=0)
    B.axvline(20, c=SLATE, lw=1, ls=(0, (3, 2)), zorder=1)
    for i, ((c, e), r) in enumerate(tg.iterrows()):
        B.plot([r.p10, r.p90], [i, i], c=ECO[e], lw=3.4, alpha=0.45, solid_capstyle="round", zorder=2)
        B.plot(r["mean"], i, "o", c=ECO[e], ms=5, mec="w", mew=0.7, zorder=4)
        B.text(r.p90 + 2, i, f"{r['mean']:.1f}%", ha="left", va="center", fontsize=7, fontweight="bold")
    for g, c in enumerate(CO):
        B.text(21.5, g * 4, c, fontsize=7, fontweight="bold", color=GREY, va="center")
    for z in seps:
        B.axhline(z, c="#CBD5E3", lw=0.8, zorder=1)
    B.set_yticks(range(16), [e for _, e in ROW])
    B.set_ylim(15.5, -0.5)
    B.set_xlim(16, 86)
    B.set_xticks([20, 40, 60, 80])
    B.grid(axis="x", color=GRID, lw=0.7)
    B.set_axisbelow(True)
    B.set_xlabel("Top-20-bin IG mass (%)")
    B.set_title("B. Temporal concentration by emotion", **TT)
    lbl = []
    for i, c in enumerate(CO):
        n = []
        for ok, col, dc, s_ in ((True, BLUE, DEEP_BLUE, -1), (False, PINK, DEEP_PINK, 1)):
            v_ = top[(top.corpus == c) & (top.correct.astype(bool) == ok)].top.values
            n.append(len(v_))
            b = Cx.violinplot([v_], positions=[i], widths=0.86, showextrema=False, bw_method=0.24, points=90)["bodies"][0]
            V = b.get_paths()[0].vertices
            V[:, 0] = np.minimum(V[:, 0], i) if s_ < 0 else np.maximum(V[:, 0], i)
            b.set(facecolor=col, edgecolor="none", alpha=0.4)
            q1, md, q3 = np.percentile(v_, [25, 50, 75])
            Cx.plot([i + s_ * 0.1] * 2, [q1, q3], c=col, lw=4, solid_capstyle="round", zorder=5)
            Cx.plot(i + s_ * 0.1, md, "o", c="w", mec=dc, ms=4.4, mew=1, zorder=6)
        lbl.append(f"{c}\nn={n[0]}/{n[1]}")
    Cx.set_xticks(range(4), lbl)
    Cx.set_xlim(-0.5, 3.5)
    Cx.set_ylim(32, 97)
    Cx.set_yticks([40, 60, 80])
    Cx.grid(axis="y", color=GRID, lw=0.8)
    Cx.set_axisbelow(True)
    Cx.set_ylabel("Top-20-bin IG mass (%)")
    Cx.set_title("C. Correct versus incorrect predictions", **TT)
    Cx.spines[:].set_visible(False)
    Cx.tick_params(length=0, pad=3)
    Cx.legend(
        handles=[Patch(fc=BLUE, alpha=0.6, label="Correct"), Patch(fc=PINK, alpha=0.6, label="Incorrect")],
        loc="upper left",
        bbox_to_anchor=(0, 1.01),
        ncol=2,
        columnspacing=1.5,
        borderpad=0.2,
    )
    lim = np.percentile(np.abs(ex.values), 97)
    d = D.imshow(ex.values, aspect="auto", cmap=CMAP, norm=TwoSlopeNorm(0, -lim, lim))
    D.set_yticks(range(16), lab)
    D.set_xticks(range(4), ["Loudness\nchange", "Pitch\nmovement", "Spectral\nchange", "Voicing\ntransition"])
    D.set_title("D. IG mass at events vs. shifted null", **TT)
    for i in range(16):
        for j in range(4):
            D.text(j, i, sg(ex.values[i, j]), ha="center", va="center", fontsize=7, fontweight="bold")
        if i < 15:
            D.axhline(i + 0.5, c="w", lw=2 if i + 0.5 in seps else 0.9)
    for x in (0.5, 1.5, 2.5):
        D.axvline(x, c="w", lw=1.2)
    cbar(D, d, "Excess IG mass (points)", [-6, -4, -2, 0, 2, 4, 6], ["−6", "−4", "−2", "0", "2", "4", "6"])
    for a in (A, B, Cx, D):
        a.spines[:].set_visible(False)
        a.tick_params(length=0, pad=3)
    return fig


def figure6():
    """Dominant concepts of TreeSHAP and Integrated Gradients"""
    plt.rcParams["axes.labelweight"] = "bold"
    sp = pd.read_csv(RES / "concept_match/match_by_group_20_bins.csv").set_index(["corpus", "emotion"]).loc[ROW]
    pr = pd.read_csv(RES / "concept_match/match_per_recording_adaptive.csv")
    ts, ti = [
        pd.DataFrame({c: pr[pr.corpus == c][k].value_counts(normalize=True).reindex(range(4), fill_value=0) * 100 for c in CO})
        for k in ("treeshap_concept", "ig_concept")
    ]
    H = 4.15
    fig = plt.figure(figsize=(W, H))
    w = 0.196
    xs = [0.068 + i * 0.2425 for i in range(4)]
    wb = 0.158
    xb = [0.087 + i * 0.2475 for i in range(4)]
    for i, c in enumerate(CO):
        a = fig.add_axes([xs[i], 0.625, w, 0.262])
        d = sp.loc[c].loc[EM]
        x = np.arange(4)
        a.fill_between(x, 100 * d.match_null_low, 100 * d.match_null_high, color=PINK, alpha=0.22, lw=0, zorder=1)
        (l2,) = a.plot(x, 100 * d.match_null, "s--", c=PINK, ms=3.6, lw=1.2, mec="w", mew=0.4, zorder=3)
        (l1,) = a.plot(x, 100 * d.match, "o-", c=BLUE, ms=4.4, lw=1.5, mec="w", mew=0.4, zorder=4)
        style(a, "y")
        a.set_ylim(0, 100)
        a.set_xlim(-0.18, 3.18)
        a.set_yticks([0, 25, 50, 75, 100])
        a.set_xticks(x, EM, rotation=18)
        a.set_title(c, loc="left", fontsize=8, fontweight="bold", color=NAVY, pad=4)
        a.tick_params(length=0, pad=2)
        if i == 0:
            a.set_ylabel("Paired top-1 match (%)", labelpad=2)
            a.legend(
                [l1, l2],
                ["Observed", "Shuffled mean"],
                loc="upper left",
                bbox_to_anchor=(-0.02, 1.03),
                handlelength=2,
                labelspacing=0.25,
                borderpad=0.2,
            )
        b = fig.add_axes([xb[i], 0.098, wb, 0.352])
        y = np.arange(4)
        b.hlines(y, np.minimum(ts[c], ti[c]), np.maximum(ts[c], ti[c]), color=LINK, lw=2, zorder=2)
        (h1,) = b.plot(ts[c], y, "o", c=PINK, ms=5.4, mec="w", mew=0.6, ls="", zorder=3)
        (h2,) = b.plot(ti[c], y, "o", c=BLUE, ms=5.4, mec="w", mew=0.6, ls="", zorder=4)
        for j in y:
            b.text(ti[c][j], j - 0.27, f"{ti[c][j]:.0f}%", ha="center", va="center", fontsize=7, fontweight="bold", color=DEEP_BLUE)
            b.text(ts[c][j], j + 0.28, f"{ts[c][j]:.0f}%", ha="center", va="center", fontsize=7, fontweight="bold", color=DEEP_PINK)
        style(b)
        b.set_ylim(3.6, -0.6)
        b.set_xlim(-10, 90)
        b.set_xticks([0, 20, 40, 60, 80])
        b.set_yticks(y, ["Loudness\n/ Energy", "Pitch\n/ F0", "Spectral", "Voicing"])
        b.tick_params(length=0, pad=3)
        b.set_xlabel("Recordings (%)", labelpad=2)
        b.set_title(c, loc="left", fontsize=8, fontweight="bold", color=NAVY, pad=4)
    fig.text(
        0.008, 0.972, "A. Observed TreeSHAP–IG agreement versus within-group shuffled pairing", fontsize=8, fontweight="bold", va="center"
    )
    fig.text(0.008, 0.525, "B. Dominant acoustic concepts: TreeSHAP versus IG", fontsize=8, fontweight="bold", va="center")
    fig.legend(
        [h1, h2],
        ["TreeSHAP family", "IG event"],
        loc="center right",
        bbox_to_anchor=(0.998, 0.525),
        ncol=2,
        columnspacing=1.5,
        handletextpad=0.3,
        borderpad=0,
    )
    return fig


def figure7():
    """One YSED recording in detail"""
    TT = dict(loc="left", fontsize=7.5, fontweight="bold", color=NAVY, pad=5)
    v = pd.read_csv(RES / "example_recording/bins.csv")
    q = v.ig_mass.to_numpy()
    mk = {c: v["event_" + c.split()[0].lower()].to_numpy(bool) for c in PX}
    sh = 100 * pd.read_csv(RES / "example_recording/treeshap_shares.csv").set_index("concept").treeshap_share[PX].to_numpy()
    exc = np.array([100 * (q[mk[c]].sum() - np.mean([q[np.roll(mk[c], k)].sum() for k in range(1, 100)])) for c in PX])
    fig = plt.figure(figsize=(W, 4.0))
    x = np.arange(100)
    SH = ["Loudness", "Pitch", "Spectral", "Voicing"]
    a = fig.add_axes([0.075, 0.835, 0.915, 0.115])
    lo, hi = v.waveform_min.values, v.waveform_max.values
    a.fill_between(x, lo, hi, color=SOFT_BLUE, lw=0)
    a.axhline(0, c=SLATE, lw=0.6)
    a.set_xlim(0, 99)
    style(a, "y")
    a.set_xticks([0, 20, 40, 60, 80])
    a.set_ylabel("Amplitude", fontweight="normal")
    a.set_title("A. Waveform envelope of the recording", **TT)
    a = fig.add_axes([0.075, 0.475, 0.40, 0.225])
    for b in np.flatnonzero(mk["Pitch movement"]):
        a.axvspan(b - 0.5, b + 0.5, color=PINK, alpha=0.28, lw=0)
    a.fill_between(x, 0, 100 * q, color="#D7E3F0", lw=0)
    a.plot(x, 100 * q, c=NAVY, lw=1)
    a.set_xlim(0, 99)
    a.set_ylim(0, None)
    style(a, "y")
    a.set_xticks([0, 20, 40, 60, 80])
    a.set_xlabel("Relative time (%)", fontweight="normal")
    a.set_ylabel("IG mass (% per bin)", fontweight="normal")
    a.set_title("B. IG over time, pitch events shaded", **TT)
    a = fig.add_axes([0.60, 0.475, 0.39, 0.225])
    for i, c in enumerate(PX):
        a.axhspan(i - 0.38, i + 0.38, color="#EEF3F9", lw=0)
        for b in np.flatnonzero(mk[c]):
            a.add_patch(plt.Rectangle((b - 0.5, i - 0.38), 1, 0.76, fc=PINK, lw=0))
    a.set_xlim(0, 99)
    a.set_ylim(3.6, -0.6)
    a.set_yticks(range(4), SH)
    a.set_xticks([0, 20, 40, 60, 80])
    a.spines[["top", "right", "left"]].set_visible(False)
    a.spines["bottom"].set_color(SPINE)
    a.tick_params(length=0, pad=4)
    a.set_xlabel("Relative time (%)", fontweight="normal")
    a.set_title("C. Detected acoustic events", **TT)
    a = fig.add_axes([0.105, 0.095, 0.37, 0.205])
    a.barh(range(4), sh, color=[PINK if i == sh.argmax() else SOFT_BLUE for i in range(4)], height=0.62)
    for i, z_ in enumerate(sh):
        a.text(z_ + 0.8, i, f"{z_:.1f}", va="center", fontsize=7, fontweight="bold" if i == sh.argmax() else "normal")
    a.set_xlim(0, 48)
    a.set_ylim(3.6, -0.6)
    a.set_yticks(range(4), SH)
    style(a)
    a.set_xlabel("Share of all 88 descriptors (%)", fontweight="normal")
    a.set_title("D. TreeSHAP: loudness is dominant", **TT)
    a = fig.add_axes([0.60, 0.095, 0.39, 0.205])
    a.barh(range(4), exc, color=[PINK if i == exc.argmax() else SOFT_BLUE for i in range(4)], height=0.62)
    for i, z_ in enumerate(exc):
        a.text(
            z_ + (0.12 if z_ > 0 else -0.12),
            i,
            f"{z_:+.1f}".replace("-", "−"),
            va="center",
            ha="left" if z_ > 0 else "right",
            fontsize=7,
            fontweight="bold" if i == exc.argmax() else "normal",
        )
    a.axvline(0, c=SLATE, lw=0.8)
    a.set_xlim(-4.4, 4.4)
    a.set_ylim(3.6, -0.6)
    a.set_yticks(range(4), SH)
    style(a)
    a.set_xlabel("IG mass at events minus shifted reference (points)", fontweight="normal")
    a.set_title("E. IG: pitch is dominant", **TT)
    return fig


def figure8():
    """Agreement on the 88 descriptors"""
    plt.rcParams.update({"axes.labelsize": 8, "axes.labelweight": "bold", "xtick.color": GREY, "ytick.labelsize": 8})
    X = RES / "descriptor_agreement"
    s = pd.read_csv(X / "same_map_agreement.csv")
    a = pd.read_csv(X / "agreement_lost.csv")
    S4 = s[s.corpora == "4 corpora"].set_index(["map", "comparison"])
    mm = a[a.network == "medium network"].set_index(["corpora", "changed"])
    SAME, DIFF = "same reference (32 recordings)", "different references"
    VIO = "#7A5FA0"
    rw = [
        ("CatBoost classifier", "CatBoost classifier", th.PINK, th.DEEP_PINK),
        ("trees", "Tree maps", th.PINK, th.DEEP_PINK),
        ("small network", "Small network", th.BLUE, th.DEEP_BLUE),
        ("medium network", "Medium network", th.BLUE, th.DEEP_BLUE),
        ("large network", "Large network", th.BLUE, th.DEEP_BLUE),
    ]
    LB = [
        ("explainer", "Explainer", "IG to Shapley values", th.BLUE, th.DEEP_BLUE),
        ("reference", "Reference", "mean to 32 recordings", th.LAV, VIO),
        ("model", "Model", "CatBoost to XLS-R", th.LAV, VIO),
        ("form", "Form", "trees to network", th.LAV, VIO),
        ("all", "All four", "TreeSHAP against IG", th.PINK, th.DEEP_PINK),
    ]
    ch = np.mean([S4.loc[(r[0], SAME), "re_paired"] for r in rw])
    W, H = 6.84, 2.8
    fig = plt.figure(figsize=(W, H))
    ax_ = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])
    x = ax_(1.16, 0.62, 2.1, 1.82)
    z = ax_(4.86, 0.62, 1.92, 1.82)
    fig.text(0.04 / W, 2.68 / H, "A. Same function: IG against Shapley values", fontsize=7.5, fontweight="bold", color=th.NAVY, va="center")
    fig.text(3.62 / W, 2.68 / H, "B. Agreement lost when one thing changes", fontsize=7.5, fontweight="bold", color=th.NAVY, va="center")
    L = lambda **k: plt.Line2D([], [], ls=k.pop("ls", ""), **k)
    for k, (m_, l, c1, c2) in enumerate(rw):
        q = 4 - k
        p = S4.loc[(m_, SAME), "agreement"]
        d = S4.loc[(m_, DIFF), "agreement"]
        x.plot([d, p], [q, q], color=c1, lw=2.6, zorder=2)
        th.dots(x, [d], [q], c2, open_=True, s=32)
        th.dots(x, [p], [q], c2, s=38)
        x.text(d - 0.045, q, f"{d:.3f}", ha="right", va="center", fontsize=7, color=c2, zorder=5)
        x.text(1.04, q, f"{p:.3f}", ha="left", va="center", fontsize=7.5, fontweight="bold", color=c2)
    x.axvline(ch, color=th.NAVY, lw=1, ls=(0, (3, 2)), zorder=1)
    x.text(
        ch + 0.025,
        2.5,
        f"chance\nlevel\n({ch:.2f})",
        ha="left",
        va="center",
        fontsize=7,
        color=th.NAVY,
        linespacing=1.15,
        bbox=dict(fc="white", ec="none", pad=0.8),
        zorder=3,
    )
    x.set_ylim(-0.5, 4.7)
    x.set_xlim(0, 1.25)
    x.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    x.set_yticks(range(4, -1, -1), [r[1] for r in rw])
    th.style(x)
    x.tick_params(axis="y", labelsize=7.2)
    x.spines["bottom"].set_bounds(0, 1)
    x.set_xlabel("Rank correlation of 88 contributions", fontsize=7.2)
    x.xaxis.set_label_coords(0.4, -0.13)
    for k, (c, l, sub, c1, c2) in enumerate(LB):
        q = 4 - k
        r_ = mm.loc[("4 corpora", c)]
        z.barh(q, r_.agreement_lost, height=0.4, color=c1, alpha=0.8, zorder=2)
        z.plot([r_.ci_low, r_.ci_high], [q, q], color=th.NAVY, lw=1.3, zorder=5)
        v = [mm.loc[(e, c)].agreement_lost for e in CO]
        z.scatter(v, [q - 0.35] * 4, s=9, facecolors="white", edgecolors=c2, linewidths=0.8, zorder=4, clip_on=False)
        z.text(r_.ci_high + 0.012, q, f"{r_.agreement_lost:.3f}", ha="left", va="center", fontsize=7.5, fontweight="bold", color=c2)
        z.text(-0.012, q + 0.15, l, ha="right", va="center", fontsize=7.2, fontweight="bold", color=th.NAVY)
        z.text(-0.012, q - 0.2, sub, ha="right", va="center", fontsize=7, color=th.GREY)
    z.set_yticks([])
    z.set_ylim(-0.5, 4.7)
    z.set_xlim(0, 0.43)
    z.set_xticks([0, 0.1, 0.2, 0.3, 0.4], ["0", "0.1", "0.2", "0.3", "0.4"])
    th.style(z)
    z.set_xlabel("Loss in rank correlation (from 0.543)", fontsize=7.2)
    z.xaxis.set_label_coords(0.42, -0.13)
    fig.legend(
        handles=[
            L(marker="o", mfc="white", mec=th.SLATE, mew=1.2, ms=5, label="different references"),
            L(marker="o", color=th.SLATE, ms=5.5, label="same reference"),
        ],
        loc="center",
        bbox_to_anchor=(2.0 / W, 0.1 / H),
        ncol=2,
        fontsize=7,
        columnspacing=1.2,
        handletextpad=0.4,
    )
    fig.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, fc=th.LAV, alpha=0.8, label="mean of four corpora"),
            L(marker="o", mfc="white", mec=th.SLATE, mew=0.8, ms=3.4, label="one corpus"),
        ],
        loc="center",
        bbox_to_anchor=(5.66 / W, 0.1 / H),
        ncol=2,
        fontsize=7,
        columnspacing=1.2,
        handletextpad=0.4,
        handlelength=1.3,
        handleheight=0.7,
    )
    return fig


def figure9():
    """Contribution of the descriptor families"""
    plt.rcParams.update({"axes.labelsize": 8, "axes.labelweight": "bold", "xtick.color": GREY, "ytick.labelsize": 8})
    f_ = pd.read_csv(RES / "descriptor_agreement/importance_shares.csv")
    f_["fam8"] = f_.descriptor.map(fam8)
    g = f_.groupby(["map", "explainer", "corpus", "fam8"]).share.sum().div(4)
    fig, ax = plt.subplots(1, 4, figsize=(6.84, 2.6), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.155, right=0.99, bottom=0.245, top=0.91, wspace=0.1)
    for x, c in zip(ax, CO):
        for k, f in enumerate(FO):
            q = 7 - k
            t_, n_ = [g[mp, "Shapley set", c, f] for mp in ("trees", "medium network")]
            x.plot([t_, n_], [q, q], color=th.LINK, lw=2, zorder=1)
            for mp, cl in (("trees", th.PINK), ("medium network", th.BLUE)):
                x.scatter([g[mp, "Shapley set", c, f]], [q], marker="s", s=46, facecolors="none", edgecolors=cl, linewidths=1.2, zorder=3)
                x.scatter([g[mp, "IG set", c, f]], [q], s=15, color=cl, zorder=4)
        th.style(x)
        x.set_title(c, loc="left", pad=6, fontsize=7.5, fontweight="bold", color=th.NAVY)
        x.set_xlim(0, 28)
    ax[0].set_yticks(range(7, -1, -1), FO)
    ax[0].tick_params(axis="y", labelsize=7.2)
    fig.text(0.572, 0.118, "Share of total contribution (%)", ha="center", fontsize=7.2, fontweight="bold", color=th.NAVY)
    fig.legend(
        handles=[
            plt.Line2D([], [], marker="s", ls="", mfc="none", mec=th.PINK, ms=6.3, label="trees, Shapley"),
            plt.Line2D([], [], marker="o", ls="", color=th.PINK, ms=4, label="trees, IG"),
            plt.Line2D([], [], marker="s", ls="", mfc="none", mec=th.BLUE, ms=6.3, label="network, Shapley"),
            plt.Line2D([], [], marker="o", ls="", color=th.BLUE, ms=4, label="network, IG"),
        ],
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.572, -0.025),
        fontsize=7,
    )
    return fig


def figure10():
    """Waveform explanations of the three speech encoders"""
    plt.rcParams.update(
        {"font.size": 8, "axes.labelsize": 8, "axes.labelweight": "bold", "xtick.color": GREY, "ytick.labelsize": 8, "legend.fontsize": 7.5}
    )
    WA = pd.read_csv(RES / "waveform_agreement/agreement.csv")
    WR = pd.read_csv(RES / "waveform_agreement/removal.csv")
    ENC = ("XLS-R", "WavLM", "HuBERT")
    REF = ("silence", "quiet noise", "matched noise")
    wa = lambda e, r, c: WA[(WA.encoder == e) & (WA.reference == r) & (WA.comparison == c)].iloc[0]
    wr = lambda e, o: WR[(WR.encoder == e) & (WR.order == o)].iloc[0]
    SH = {"XLS-R": "o", "WavLM": "s", "HuBERT": "D"}
    OFF = {"XLS-R": 0.24, "WavLM": 0, "HuBERT": -0.24}
    mk = lambda ax, v, q, col, e, o=False: ax.scatter(
        [v], [q], s=34, marker=SH[e], c="white" if o else col, edgecolors=col if o else "white", linewidth=1.3 if o else 0.7, zorder=4
    )
    fig, (x, z) = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw=dict(width_ratios=[1, 1.05]))
    fig.subplots_adjust(left=0.135, right=0.985, bottom=0.24, top=0.9, wspace=0.72)
    for i, r in enumerate(REF):
        for e in ENC:
            q = 2 - i + OFF[e]
            u = wa(e, r, "IG vs Shapley")
            s2 = wa(e, r, "Shapley, two parts")["value"]
            lim = np.sqrt(max(2 * s2 / (1 + s2), 0))
            x.plot([u["value"], lim], [q, q], color=LINK, lw=1.4, zorder=2)
            x.plot([u.ci_low, u.ci_high], [q, q], color=DEEP_BLUE, lw=1.5, zorder=3)
            mk(x, u["value"], q, BLUE, e)
            mk(x, lim, q, PINK, e, True)
            x.text(
                u.ci_high + 0.025,
                q,
                f"{u['value']:.2f}",
                va="center",
                fontsize=7,
                fontweight="bold",
                color=DEEP_BLUE,
                zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5),
            )
    x.axvline(0, color=SLATE, ls="--", lw=1)
    x.set_yticks([2, 1, 0], ["Silence", "Quiet noise", "Matched noise"], fontweight="bold")
    x.set_ylim(-0.5, 2.5)
    x.set_xlim(min(-0.04, WA[WA.comparison == "IG vs Shapley"].ci_low.min() - 0.04), 1.06)
    style(x)
    x.set_xlabel("Rank correlation over\ntime segments")
    title(x, "A. IG and Shapley agreement", x=-0.42)
    OR = (
        ("Shapley, same reference", PINK),
        ("Shapley, other references", PINK),
        ("frame scores", NAVY),
        ("IG, same reference", BLUE),
        ("IG, other references", BLUE),
    )
    hi = max(WR[WR.order == o].ci_high.max() for o, _ in OR)
    lo = min(WR[WR.order == o].ci_low.min() for o, _ in OR)
    for i, (o, col) in enumerate(OR):
        for e in ENC:
            u = wr(e, o)
            q = 4 - i + OFF[e]
            z.plot([u.ci_low, u.ci_high], [q, q], color=col, lw=1.5, zorder=3)
            mk(z, u["value"], q, col, e, "other" in o)
            z.text(u.ci_high + 0.025 * (hi - min(lo, 0)), q, f"{u['value']:.2f}", va="center", fontsize=7, fontweight="bold")
    z.set_yticks(range(4, -1, -1), [o[0].upper() + o[1:] for o, _ in OR], fontweight="bold")
    z.set_ylim(-0.5, 4.5)
    z.set_xlim(min(0, lo) - (0.03 * hi if lo < 0 else 0), hi * 1.16)
    z.axvline(0, color=SLATE, ls="--", lw=1)
    style(z)
    z.set_xlabel("Score drop beyond\nrandom removal (logits)")
    title(z, "B. Removing the top segments", x=-0.62)
    leg = [plt.Line2D([], [], marker=SH[e], ls="", color=GREY, mec="white", ms=6, label=e) for e in ENC]
    fig.legend(
        handles=leg
        + [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=PINK, mew=1.3, ms=6, label="A: highest value that sampling allows")],
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 0),
    )
    for q in (x, z):
        q._left_title.set_fontsize(8)
    return fig


FIGURES = {
    2: (figure2, "fig_angry_acoustic_treeshap"),
    3: (figure3, "fig_rank_similarity"),
    4: (figure4, "fig_acoustics_by_group"),
    5: (figure5, "fig_ig_temporal"),
    6: (figure6, "fig_concept_match"),
    7: (figure7, "fig_paired_case"),
    8: (figure8, "fig_descriptor_agreement"),
    9: (figure9, "fig_family_shares"),
    10: (figure10, "fig_waveform_encoders"),
}

def show_corpus_name():
    """The tables use the key ERDMA; figures show the published name ERD-MA."""
    set_text = Text.set_text
    Text.set_text = lambda self, s: set_text(self, s.replace("ERDMA", "ERD-MA") if isinstance(s, str) else s)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--only", type=int, nargs="+", choices=FIGURES)
    p.add_argument("--out", type=Path, default=HERE / "out")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    default = dict(plt.rcParams)
    show_corpus_name()
    for k in a.only or FIGURES:
        draw, name = FIGURES[k]
        plt.rcParams.update(default)
        plt.rcParams.update(BASE | {"axes.labelweight": "normal"})
        fig = draw()
        f = a.out / f"{name}.pdf"
        fig.savefig(f, bbox_inches="tight" if k == 10 else None)
        plt.close(fig)
        print(f"Figure {k}: {f}")
