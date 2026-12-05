"""Render supplied estimates, intervals and matched observations without fits."""

import math
from dataclasses import dataclass
from numbers import Real

from .evidence import register_plot
from .style import COLORS, LINESTYLES, MARKERS, PALETTE, paper_style, polish_axis


def _number(value, field, *, nullable=False):
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{field} must be finite numeric data" + (" or None" if nullable else ""))
    return float(value)


def _label(value, field="label"):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def _bounds(estimate, lower, upper):
    if (lower is None) != (upper is None):
        raise ValueError("both interval endpoints must be supplied, or both None")
    if estimate is None and lower is not None:
        raise ValueError("a missing estimate must have missing interval endpoints")
    if lower is not None and lower > upper:
        raise ValueError("interval lower endpoint exceeds upper endpoint")


@dataclass(frozen=True)
class Curve:
    label: str
    x: tuple
    estimate: tuple
    lower: tuple | None = None
    upper: tuple | None = None
    interval_label: str | None = None
    color: str | None = None
    marker: str | None = None
    linestyle: str | None = None

    def __post_init__(self):
        _label(self.label)
        xs = tuple(_number(v, "x") for v in self.x)
        ys = tuple(_number(v, "estimate", nullable=True) for v in self.estimate)
        if not xs or len(xs) != len(ys) or any(a >= b for a, b in zip(xs, xs[1:])):
            raise ValueError("x must be nonempty, strictly increasing, and match estimates")
        if (self.lower is None) != (self.upper is None):
            raise ValueError("provide both lower and upper arrays")
        if self.lower is not None:
            _label(self.interval_label, "interval_label")
            lower = tuple(_number(v, "lower", nullable=True) for v in self.lower)
            upper = tuple(_number(v, "upper", nullable=True) for v in self.upper)
            if len(lower) != len(xs) or len(upper) != len(xs):
                raise ValueError("interval arrays must match x")
            for values in zip(ys, lower, upper):
                _bounds(*values)
        else:
            if self.interval_label is not None:
                raise ValueError("interval_label requires supplied interval arrays")
            lower = upper = None
        for name, value in (("x", xs), ("estimate", ys), ("lower", lower), ("upper", upper)):
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class Interval:
    label: str
    estimate: float | None
    lower: float | None = None
    upper: float | None = None
    interval_label: str | None = None
    color: str | None = None

    def __post_init__(self):
        _label(self.label)
        for field in ("estimate", "lower", "upper"):
            object.__setattr__(self, field, _number(getattr(self, field), field, nullable=True))
        _bounds(self.estimate, self.lower, self.upper)
        if self.lower is not None:
            _label(self.interval_label, "interval_label")
        elif self.interval_label is not None:
            raise ValueError("interval_label requires endpoints")


def plot_response(ax, curves, *, xlabel, ylabel, interval_style="band", legend=True, panel=""):
    """Draw observed response points and explicitly supplied intervals.

    Lines connect adjacent observations only; None creates a visible gap. No
    sorting, interpolation, smoothing, threshold extraction or fitting occurs.
    Interval endpoints need not contain the point estimate (e.g. biased CIs).
    Returns the exact plotted rows suitable for export_figure(source_rows=...).
    """
    curves = tuple(curves)
    if not curves or not all(isinstance(c, Curve) for c in curves):
        raise ValueError("provide at least one Curve")
    if len({c.label for c in curves}) != len(curves):
        raise ValueError("series labels must be unique within a panel")
    if interval_style not in {"band", "bars"}:
        raise ValueError("interval_style must be band or bars")
    _label(xlabel, "xlabel")
    _label(ylabel, "ylabel")
    rows = []
    previous_artists = set((*ax.lines, *ax.collections))
    with paper_style():
        for index, curve in enumerate(curves):
            color = curve.color or PALETTE[index % len(PALETTE)]
            ys = [math.nan if y is None else y for y in curve.estimate]
            ax.plot(
                curve.x,
                ys,
                label=curve.label,
                color=color,
                marker=curve.marker or MARKERS[index % len(MARKERS)],
                linestyle=curve.linestyle or LINESTYLES[index % len(LINESTYLES)],
                linewidth=2.0,
                markersize=5.5,
            )
            if curve.lower is not None:
                lower = [math.nan if y is None else y for y in curve.lower]
                upper = [math.nan if y is None else y for y in curve.upper]
                if interval_style == "band":
                    ax.fill_between(curve.x, lower, upper, color=color, alpha=0.12, linewidth=0)
                    # A one-point interval (including an isolated interval next
                    # to missing bounds) has zero band area. Show its actual
                    # extent as a bar rather than silently dropping the CI.
                    valid = [value is not None for value in curve.lower]
                    isolated = [
                        i
                        for i, present in enumerate(valid)
                        if present
                        and not (i > 0 and valid[i - 1])
                        and not (i + 1 < len(valid) and valid[i + 1])
                    ]
                    if isolated:
                        xs = [curve.x[i] for i in isolated]
                        lo, hi = [lower[i] for i in isolated], [upper[i] for i in isolated]
                        ax.vlines(xs, lo, hi, color=color, linewidth=1.15)
                        ax.plot(xs, lo, linestyle="none", marker="_", color=color, markersize=5)
                        ax.plot(xs, hi, linestyle="none", marker="_", color=color, markersize=5)
                else:
                    ax.vlines(curve.x, lower, upper, color=color, linewidth=1.15)
                    ax.plot(curve.x, lower, linestyle="none", marker="_", color=color, markersize=5)
                    ax.plot(curve.x, upper, linestyle="none", marker="_", color=color, markersize=5)
            for i, (x, estimate) in enumerate(zip(curve.x, curve.estimate)):
                rows.append(
                    {
                        "plot_type": "response",
                        "panel": panel,
                        "series": curve.label,
                        "x": x,
                        "estimate": estimate,
                        "lower": curve.lower[i] if curve.lower is not None else None,
                        "upper": curve.upper[i] if curve.upper is not None else None,
                        "interval_label": curve.interval_label,
                        "status": "missing" if estimate is None else "observed",
                    }
                )
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        polish_axis(ax)
        if all(value is None for curve in curves for value in curve.estimate):
            xs = [value for curve in curves for value in curve.x]
            left, right = min(xs), max(xs)
            ax.set_xlim((left, right) if left != right else (left - 0.5, right + 0.5))
            ax.set_yticks([])
            ax.text(
                0.5,
                0.5,
                "No observed values",
                transform=ax.transAxes,
                ha="center",
                va="center",
                color=COLORS["neutral"],
            )
        if legend:
            ax.legend(frameon=False)
    register_plot(ax, previous_artists, rows)
    return rows


def plot_intervals(ax, intervals, *, xlabel, reference=0.0, panel=""):
    """Generic horizontal comparisons, preserving supplied order and signs."""
    intervals = tuple(intervals)
    if not intervals or not all(isinstance(item, Interval) for item in intervals):
        raise ValueError("provide at least one Interval")
    if len({item.label for item in intervals}) != len(intervals):
        raise ValueError("interval labels must be unique")
    _label(xlabel, "xlabel")
    if reference is not None:
        reference = _number(reference, "reference")
    rows = []
    previous_artists = set((*ax.lines, *ax.collections))
    with paper_style():
        if reference is not None:
            ax.axvline(reference, color=COLORS["neutral"], linestyle="--", linewidth=0.9)
        for index, item in enumerate(intervals):
            color = item.color or PALETTE[index % len(PALETTE)]
            if item.estimate is None:
                ax.text(
                    0.98,
                    index,
                    "unavailable",
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="center",
                    color=COLORS["neutral"],
                    fontsize=7,
                )
            else:
                if item.lower is not None:
                    ax.hlines(index, item.lower, item.upper, color=color, linewidth=1.35)
                    ax.plot(
                        [item.lower, item.upper],
                        [index, index],
                        linestyle="none",
                        marker="|",
                        color=color,
                        markersize=6,
                    )
                ax.plot(item.estimate, index, marker="o", linestyle="none", color=color)
            rows.append(
                {
                    "plot_type": "interval",
                    "panel": panel,
                    "series": item.label,
                    "estimate": item.estimate,
                    "lower": item.lower,
                    "upper": item.upper,
                    "interval_label": item.interval_label,
                    "status": "missing" if item.estimate is None else "observed",
                }
            )
        ax.set_yticks(range(len(intervals)), [item.label for item in intervals])
        ax.set_ylim(len(intervals) - 0.5, -0.5)
        ax.set_xlabel(xlabel)
        polish_axis(ax, grid_axis="x")
    register_plot(ax, previous_artists, rows)
    return rows


def plot_paired(ax, pairs, *, before_label, after_label, ylabel, panel=""):
    """Render explicit matched pairs, never infer pairing from row order.

    Each record has exactly pair_id/before/after. None is recorded as incomplete;
    available endpoints are shown but incomplete pairs are never connected.
    No test, effect estimate or confidence interval is computed.
    """
    _label(before_label, "before_label")
    _label(after_label, "after_label")
    _label(ylabel, "ylabel")
    if before_label == after_label:
        raise ValueError("paired condition labels must differ")
    normalized, seen = [], set()
    for row in pairs:
        if set(row) != {"pair_id", "before", "after"}:
            raise ValueError("pair records require exactly pair_id, before, after")
        pair_id = _label(row["pair_id"], "pair_id")
        if pair_id in seen:
            raise ValueError("duplicate pair_id")
        seen.add(pair_id)
        normalized.append(
            {
                "plot_type": "paired",
                "panel": panel,
                "pair_id": pair_id,
                "before": _number(row["before"], "before", nullable=True),
                "after": _number(row["after"], "after", nullable=True),
                "before_label": before_label,
                "after_label": after_label,
            }
        )
    if not normalized:
        raise ValueError("provide at least one explicit pair")
    complete = 0
    previous_artists = set((*ax.lines, *ax.collections))
    with paper_style():
        for row in normalized:
            before, after = row["before"], row["after"]
            complete_pair = before is not None and after is not None
            row["status"] = "complete" if complete_pair else "incomplete"
            if complete_pair:
                complete += 1
                ax.plot([0, 1], [before, after], color=COLORS["neutral"], alpha=0.40, linewidth=0.9)
            for x, value, color, marker in (
                (0, before, COLORS["plum"], "o"),
                (1, after, COLORS["rose"], "s"),
            ):
                if value is not None:
                    ax.plot(x, value, color=color, marker=marker, linestyle="none", markersize=4.5)
        ax.set_xticks([0, 1], [before_label, after_label])
        ax.set_xlim(-0.25, 1.25)
        ax.set_ylabel(ylabel)
        if complete < len(normalized):
            ax.margins(y=0.18)
            ax.text(
                0.02,
                0.98,
                f"{complete} complete; {len(normalized) - complete} incomplete pairs",
                transform=ax.transAxes,
                va="top",
                fontsize=7,
                color=COLORS["neutral"],
            )
        if all(row["before"] is None and row["after"] is None for row in normalized):
            ax.set_yticks([])
            ax.text(
                0.5,
                0.5,
                "No observed values",
                transform=ax.transAxes,
                ha="center",
                va="center",
                color=COLORS["neutral"],
            )
        polish_axis(ax)
    register_plot(ax, previous_artists, normalized)
    return normalized
