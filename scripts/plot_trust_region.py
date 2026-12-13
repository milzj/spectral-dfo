"""Plot the six data profiles comparing spectral trust regions and BOBYQA."""

from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure

from spectral_dfo.plotting import _latex_available

METHOD_STYLES = {
    "tr": ("Spectral trust-region method", "#006A92", "-"),
    "bobyqa": ("BOBYQA", "#C34D0A", (0, (4, 1.7))),
}


def _draw_panel(ax, grid, fractions, epsilon_power, modified):
    for method, (label, color, style) in METHOD_STYLES.items():
        if modified and method == "tr":
            label = "Modified spectral trust-region method"
        ax.step(
            grid,
            fractions[method],
            where="post",
            linewidth=1.34,
            linestyle=style,
            color=color,
            label=label,
        )
    ax.set_xticks([0, 5, 10, 20, 30, 40, 50])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlim(-0.35, 50.35)
    ax.set_ylim(-0.03, 1.03)
    ax.tick_params(length=2.4, width=0.5, pad=3, labelsize=8)
    ax.grid(True, color="#DCE1E4", linewidth=0.4)
    ax.set_axisbelow(True)
    ax.text(
        0.953,
        0.155,
        rf"$\varepsilon_{{\mathrm{{abs}}}} = 10^{{{epsilon_power}}}$",
        ha="right",
        va="center",
        transform=ax.transAxes,
        fontsize=9.3,
        bbox={"fc": "white", "ec": "none", "pad": 1.2},
    )


def plot_profiles(profiles, savepath: Path, *, modified=False) -> None:
    """Arrange the error widths by row and the target tolerances by column."""
    settings = {
        "text.usetex": _latex_available(),
        "font.family": "serif",
        "font.size": 9,
        "axes.linewidth": 0.5,
        "axes.edgecolor": "#6F767C",
        "path.simplify": False,
    }
    with mpl.rc_context(settings):
        fig = Figure(figsize=(6.34, 4.52))
        axes = fig.subplots(3, 2, sharex=True, sharey=True)
        fig.subplots_adjust(
            left=0.095, right=0.982, top=0.861, bottom=0.116, hspace=0.13, wspace=0.08
        )
        for col, tau_power in enumerate((-1, -2)):
            axes[0, col].set_title(rf"$\tau = 10^{{{tau_power}}}$", fontsize=10.1, pad=5)
            for row, epsilon_power in enumerate((-1, -2, -3)):
                grid, fractions = profiles[10**epsilon_power, 10**tau_power]
                _draw_panel(axes[row, col], grid, fractions, epsilon_power, modified)

        fig.legend(
            *axes[0, 0].get_legend_handles_labels(),
            loc="upper center",
            ncol=2,
            handlelength=2.8,
            columnspacing=2.5,
            frameon=False,
            fontsize=10,
            bbox_to_anchor=(0.536, 0.982),
            borderpad=0,
        )
        fig.text(
            0.015,
            0.492,
            "Fraction of problems solved",
            ha="center",
            va="center",
            rotation=90,
            fontsize=10,
        )
        fig.text(
            0.538,
            0.018,
            r"Distinct function evaluations / $(d+1)$",
            ha="center",
            va="bottom",
            fontsize=10,
        )
        savepath = Path(savepath)
        savepath.parent.mkdir(parents=True, exist_ok=True)
        title = "Spectral trust-region method and BOBYQA on deterministic BenDFO problems"
        if modified:
            title = (
                "Modified spectral trust-region method and BOBYQA on deterministic BenDFO problems"
            )
        fig.savefig(savepath, metadata={"Title": title})
