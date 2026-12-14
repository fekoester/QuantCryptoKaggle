"""Hero figure for the README. Numbers are copied from the README and results/mlp_gpu_results.md.

    python docs/make_hero.py   # -> docs/media/hero.png
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

models = ["Naive -ret_15m\n(10 chunks)", "Rolling global\nridge (folds 3-9)", "Enhanced global\nridge (folds 3-9)",
          "Global MLP\n(folds 6-9)"]
corr = [0.023366, 0.031154, 0.044532, 0.051753]

folds = [6, 7, 8, 9]
mlp = [0.045439, 0.047253, 0.053706, 0.060615]
naive = [0.018026, 0.027357, 0.004554, 0.029873]

C_BASE, C_RIDGE, C_MLP = "#9aa0a6", "#4c6ef5", "#d9480f"
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})

bars = ax1.bar(range(4), corr, color=[C_BASE, C_RIDGE, C_RIDGE, C_MLP], width=0.6)
ax1.bar_label(bars, labels=[f"{c:.4f}" for c in corr], fontsize=9, padding=2)
ax1.set_xticks(range(4), models, fontsize=9)
ax1.set_ylabel("mean weighted Pearson correlation")
ax1.set_ylim(0, 0.062)
ax1.set_title("Walk-forward validation, 14 crypto assets")

x = np.arange(len(folds))
w = 0.36
b1 = ax2.bar(x - w / 2, naive, w, color=C_BASE, label="naive -ret_15m")
b2 = ax2.bar(x + w / 2, mlp, w, color=C_MLP, label="global MLP")
ax2.bar_label(b2, labels=[f"{v:.3f}" for v in mlp], fontsize=8, padding=2)
ax2.bar_label(b1, labels=[f"{v:.3f}" for v in naive], fontsize=8, padding=2)
ax2.set_xticks(x, [f"fold {f}" for f in folds])
ax2.set_ylabel("weighted Pearson correlation")
ax2.set_ylim(0, 0.072)
ax2.set_title("Global MLP vs same-fold naive baseline")
ax2.legend(frameon=False, fontsize=8, loc="upper left")
for ax in (ax1, ax2):
    ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "media", "hero.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=120)
print(out)
