"""Learning curves of the final run, parsed from its training.log."""
import re
from pathlib import Path
import numpy as np
from matplotlib.ticker import FuncFormatter, NullFormatter
from _style import plt, save, FG, DIM, ACCENT

LOG = Path("models/20251222_190250/training.log")
BEST_EPOCH = 54
LECUN_ERR = 1.7  # % test error, LeCun et al. 1998, LeNet-1

pat = re.compile(
    r"epoch=\s*(\d+) \|\| train_accuracy=([\d.]+)% \| train_loss=([\d.]+) \|\| "
    r"test_accuracy=\s*([\d.]+)% \| test_loss=([\d.]+)"
)
rows = [tuple(map(float, m.groups())) for m in map(pat.search, LOG.read_text().splitlines()) if m]
ep, tr_acc, tr_loss, te_acc, te_loss = map(np.array, zip(*rows))
tr_err, te_err = 100 - tr_acc, 100 - te_acc

fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7, 5.2), sharex=True,
                              gridspec_kw=dict(height_ratios=[2.2, 1], hspace=0.12))

ax.plot(ep, tr_err, color=DIM, lw=1.2, label="train")
ax.plot(ep, te_err, color=FG, lw=1.2, label="test")
ax.axhline(LECUN_ERR, color=ACCENT, lw=1, ls="--")
ax.text(ep[-1], LECUN_ERR * 0.93, "LeCun 1998: 1.7 %", color=ACCENT, ha="right", va="top")
i = int(np.where(ep == BEST_EPOCH)[0][0])
ax.plot(ep[i], te_err[i], "o", ms=6, mfc="none", mec=ACCENT, mew=1.3)
ax.annotate(f"epoch {BEST_EPOCH}: {te_err[i]:.2f} %", (ep[i], te_err[i]), xytext=(8, 14),
            textcoords="offset points", color=FG)
ax.set_yscale("log")
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} %"))
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_yticks([0.5, 1, 2, 5, 10])
ax.set_ylabel("error")
ax.legend(loc="upper right")

ax2.plot(ep, tr_loss, color=DIM, lw=1.2)
ax2.plot(ep, te_loss, color=FG, lw=1.2)
ax2.set_ylabel("MSE loss")
ax2.set_xlabel("epoch")
ax2.set_xlim(0, ep[-1] + 1)

print(f"epochs={len(ep)} best test err={te_err.min():.2f}% at epoch {int(ep[te_err.argmin()])}; "
      f"epoch {BEST_EPOCH}: train {tr_err[i]:.2f}% test {te_err[i]:.2f}%")
save(fig, "learning-curves.png")
