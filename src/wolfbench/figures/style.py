"""Data-free layout and visual identity retained from the publication code."""

import math
from contextlib import contextmanager
from numbers import Real

COLORS = {
    "ink": "#2D2730",
    "plum": "#694A78",
    "violet": "#8D6AA1",
    "mauve": "#B18DAF",
    "rose": "#C87589",
    "lilac": "#EEE7F2",
    "blush": "#F7EAEE",
    "neutral": "#817A83",
    "grid": "#E4DFE6",
    "paper": "#FFFFFF",
}
PALETTE = ("#74609A", "#8D6AA1", "#694A78", "#C87589", "#CC79A7", "#56B4E9")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")
LINESTYLES = ("-", "--", "-.", ":")


def _matplotlib():
    try:
        import matplotlib
    except ImportError as exc:
        raise ImportError(
            "Publication rendering requires the optional 'matplotlib' dependency"
        ) from exc
    return matplotlib


@contextmanager
def paper_style():
    """Apply the retained paper style locally; restore global rcParams on exit."""
    mpl = _matplotlib()
    with mpl.rc_context(
        {
            "figure.dpi": 160,
            "savefig.dpi": 300,
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Helvetica",
                "Arial",
                "Source Sans 3",
                "Liberation Sans",
                "DejaVu Sans",
            ],
            "mathtext.fontset": "dejavusans",
            "font.size": 8.0,
            # Avoid platform-specific native-font hinting failures at preview DPI.
            "text.hinting": "none",
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.4,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "axes.titleweight": "bold",
            "axes.edgecolor": COLORS["ink"],
            "axes.labelcolor": COLORS["ink"],
            "text.color": COLORS["ink"],
            "xtick.color": COLORS["ink"],
            "ytick.color": COLORS["ink"],
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.55,
            "grid.alpha": 0.72,
            "lines.linewidth": 2.0,
            "lines.markersize": 5.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "legend.frameon": False,
        }
    ):
        yield


def polish_axis(ax, *, grid_axis="y"):
    if grid_axis not in {"x", "y", "both", None}:
        raise ValueError("grid_axis must be x, y, both, or None")
    ax.set_facecolor(COLORS["paper"])
    ax.grid(False)
    if grid_axis:
        ax.grid(
            True, axis=grid_axis, which="major", color=COLORS["grid"], linewidth=0.55, alpha=0.72
        )
    ax.set_axisbelow(True)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.8)
        ax.spines[side].set_color(COLORS["ink"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=3.0, width=0.8, pad=2.0, colors=COLORS["ink"])


def panel_title(ax, label, title):
    """Letters and descriptive titles; no automatically generated claims."""
    ax.set_title(
        f"{label}  {title}" if label else str(title), loc="left", fontweight="bold", pad=5.0
    )


def make_panels(
    nrows=1, ncols=1, *, width="single", panel_height=2.42, titles=None, sharex=False, sharey=False
):
    """Return (Figure, flat tuple of Axes) using an isolated Agg canvas.

    Width presets retain the old 3.35-inch single and 7-inch double columns.
    No files are read, no pyplot figure is registered, and no backend is changed.
    """
    if any(type(v) is not int or v < 1 for v in (nrows, ncols)):
        raise ValueError("panel dimensions must be positive integers")
    if isinstance(width, str):
        if width not in {"single", "double"}:
            raise ValueError("width must be single, double, or positive inches")
        width = {"single": 3.35, "double": 7.0}[width]
    for value in (width, panel_height):
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError("figure dimensions must be finite and positive")
    if type(sharex) is not bool or type(sharey) is not bool:
        raise ValueError("sharex and sharey must be bool")
    if titles is not None:
        titles = tuple(titles)
        if len(titles) != nrows * ncols:
            raise ValueError("provide exactly one title per panel")
    with paper_style():
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        figure = Figure(figsize=(float(width), nrows * float(panel_height)), layout="constrained")
        FigureCanvasAgg(figure)
        axes = tuple(
            figure.subplots(nrows, ncols, sharex=sharex, sharey=sharey, squeeze=False).flat
        )
        for index, ax in enumerate(axes):
            polish_axis(ax)
            if titles is not None:
                label = chr(ord("A") + index) if index < 26 else str(index + 1)
                panel_title(ax, label, titles[index])
    return figure, axes
