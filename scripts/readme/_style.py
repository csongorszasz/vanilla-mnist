"""Shared look for the README figures: black background, white/grey, one accent."""
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG = "#000000"
FG = "#e6e6e6"
DIM = "#808080"
FAINT = "#303030"
ACCENT = "#ff7f0e"

OUT_DIR = Path("docs/img")

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "savefig.facecolor": BG,
    "axes.edgecolor": DIM,
    "axes.labelcolor": FG,
    "text.color": FG,
    "xtick.color": DIM,
    "ytick.color": DIM,
    "axes.grid": True,
    "grid.color": FAINT,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "monospace",
    "font.size": 9,
    "legend.frameon": False,
})


def save(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"saved {path}")
    return path


def signed_rgb(a, vmax=None):
    """Signed array -> RGB: positive white, negative accent, black at zero."""
    import numpy as np
    a = np.asarray(a, dtype=float)
    vmax = vmax or (np.abs(a).max() or 1.0)
    t = np.clip(np.abs(a) / vmax, 0, 1)[..., None]
    pos = np.array([1.0, 1.0, 1.0])
    neg = np.array(matplotlib.colors.to_rgb(ACCENT))
    return np.where(a[..., None] >= 0, t * pos, t * neg)
