"""Colours and type of the manuscript figures: TreeSHAP and trees pink, Integrated Gradients and networks blue, navy text."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

NAVY, BLUE, PINK, SOFT_BLUE, SOFT_PINK = "#173A5E", "#7FA9E6", "#D989A9", "#A9C7ED", "#E9B0C7"
SLATE, LAV, GREY, GRID, SPINE, LINK, DEEP_BLUE, DEEP_PINK = (
    "#8293A8",
    "#AA94C4",
    "#52677E",
    "#E3EAF2",
    "#BBC9D9",
    "#BAC9DA",
    "#426E9F",
    "#AB4D73",
)
BAND_BLUE, BAND_PINK = "#F1F5FB", "#FDF2F6"
CMAP = LinearSegmentedColormap.from_list("blue_white_pink", [BLUE, "#FBFBFD", PINK], 256)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.size": 8,
        "axes.labelcolor": NAVY,
        "axes.labelsize": 8,
        "axes.labelweight": "bold",
        "xtick.color": GREY,
        "ytick.color": NAVY,
        "xtick.labelsize": 7,
        "ytick.labelsize": 8,
        "text.color": NAVY,
        "legend.fontsize": 7.5,
        "legend.frameon": False,
    }
)


def style(ax, grid="x"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(SPINE)
    ax.tick_params(length=0, pad=4)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=GRID, lw=0.8)


def title(ax, text, x=0.0, **k):
    ax.set_title(text, loc="left", x=x, pad=8, fontsize=9, fontweight="bold", color=NAVY, **k)


def dots(ax, x, y, color, open_=False, s=42, **k):
    ax.scatter(
        x, y, s=s, c="white" if open_ else color, edgecolors=color if open_ else "white", linewidth=1.4 if open_ else 0.8, zorder=4, **k
    )


def save(fig, stem):
    for e in ("png", "pdf"):
        fig.savefig(f"{stem}.{e}", dpi=400, bbox_inches="tight")
    plt.close(fig)
