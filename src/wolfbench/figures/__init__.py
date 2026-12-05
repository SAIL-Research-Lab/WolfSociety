"""Explicit-data publication plots, with no historical result loaders.

Matplotlib is only imported when rendering or exporting. Install the optional
``plot`` dependencies to use these functions.
"""

from .export import export_figure
from .plots import Curve, Interval, plot_intervals, plot_paired, plot_response
from .style import COLORS, PALETTE, make_panels, panel_title, paper_style, polish_axis

__all__ = [
    "COLORS",
    "PALETTE",
    "Curve",
    "Interval",
    "export_figure",
    "make_panels",
    "panel_title",
    "paper_style",
    "plot_intervals",
    "plot_paired",
    "plot_response",
    "polish_axis",
]
