"""Draw data profiles for the paper and the response letter."""

import shutil
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure

METHOD_STYLES = {
    "spectral": ("-", "tab:blue", "DFD + spectral design"),
    "coordinate": ("-.", "tab:purple", "DFD + coordinate design"),
    "forward": ("--", "tab:orange", "DFD + forward differences"),
}


@lru_cache(maxsize=1)
def _latex_available() -> bool:
    """Check that the local TeX installation can render the PDF axis label."""
    if shutil.which("latex") is None:
        return False
    probe = Figure(figsize=(1, 0.4))
    probe.text(0, 0, r"$(d+1)$", usetex=True)
    try:
        probe.savefig(BytesIO(), format="pdf")
    except (OSError, RuntimeError):
        return False
    return True


def draw_data_profile(ax, grid, fractions, styles) -> None:
    """Use the same axes, step convention and legend in every data profile."""
    for method, (style, color, label) in styles.items():
        ax.step(
            grid,
            fractions[method],
            where="post",
            color=color,
            linestyle=style,
            linewidth=1.8,
            label=label,
        )
    ax.set_xlabel(r"Function evaluations / $(d+1)$")
    ax.set_ylabel("Fraction of problems solved")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)


def plot_data_profile(grid, fractions, savepath: Path) -> None:
    """Draw each step at its first qualifying evaluation."""
    with mpl.rc_context({"text.usetex": _latex_available(), "path.simplify": False}):
        fig = Figure(figsize=(5.8, 3.6))
        ax = fig.subplots()
        draw_data_profile(ax, grid, fractions, METHOD_STYLES)
        fig.tight_layout()
        savepath.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(savepath, bbox_inches="tight")
