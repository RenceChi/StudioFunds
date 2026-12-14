"""Shared figure style (same reference palette as src/08_backtest.py)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, GRIDC, REF = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
CAT = {"logit_plain": "#257de0", "logit_regularized": "#f47230", "random_forest": "#00b894", "lightgbm": "#f2a600"}
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": "#bdbdbd"})


def tidy(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRIDC, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)
