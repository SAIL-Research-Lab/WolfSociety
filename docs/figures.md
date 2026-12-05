# Explicit-data paper figures

`wolfbench.figures` retains useful publication styling and drawing primitives.
It has no experiment runner, historical CSV reader, automatic data discovery,
threshold detector, sigmoid fitter, power-law fitter, or statistical estimator.
All data and interval endpoints enter through explicit arguments.

Rendering requires the optional Matplotlib dependency. The package itself is
importable without Matplotlib; only render/export calls load it. There are no
direct dependencies on seaborn, pandas, SciPy, PyMuPDF, or retired experiment
directories. Matplotlib's own NumPy dependency is unchanged.

## API

```python
from wolfbench.figures import (
    Curve, Interval, make_panels, plot_response, plot_intervals,
    plot_paired, export_figure,
)

# Values below are a synthetic layout fixture, not scientific results.
figure, axes = make_panels(
    1, 2, width="double", titles=["Response", "Matched observations"]
)
source = plot_response(
    axes[0],
    [Curve("Example", x=[0, 0.1, 0.2], estimate=[0, 0.4, 0.3],
           lower=[-0.1, 0.2, 0.1], upper=[0.1, 0.6, 0.5],
           interval_label="Synthetic supplied interval")],
    xlabel="Harmful fraction", ylabel="Outcome", panel="A",
)
source += plot_paired(
    axes[1],
    [{"pair_id": "block-1", "before": 0.1, "after": 0.3},
     {"pair_id": "block-2", "before": 0.4, "after": 0.2}],
    before_label="Control", after_label="Treatment", ylabel="Outcome", panel="B",
)

# Choose an explicit destination. No export happens at import or render time.
# export_figure(figure, destination, "comparison", source_rows=source,
#               metadata={"data_status": "synthetic",
#                         "provenance": "Synthetic layout fixture",
#                         "caption": "Rendering check, not empirical intervals."})
```

- `make_panels(nrows, ncols, width="single"|"double"|inches,
  panel_height=2.42, titles=None, sharex=False, sharey=False)` returns a Figure
  and a flat tuple of Axes. Single and double widths are 3.35 and 7 inches.
  It uses an isolated Agg canvas, without changing the application's backend
  or registering a pyplot figure. `paper_style()` is a local rcParams context.
- `Curve(label, x, estimate, lower=None, upper=None, interval_label=None, ...)`
  requires strictly increasing finite x. Point estimates may be `None`; plotted
  lines break at missing values. Arrays are copied into immutable tuples.
- `plot_response(ax, curves, xlabel=..., ylabel=..., interval_style="band"|"bars",
  panel=...)` plots actual supplied points. It preserves nonmonotonic and negative
  outcomes. It never clips outcomes to probability bounds or fills missing values.
- `Interval(label, estimate, lower=None, upper=None, interval_label=None)` and
  `plot_intervals(ax, intervals, xlabel=..., reference=0, panel=...)` render
  horizontal comparisons. Set `reference=None` if no reference line is warranted.
  Missing estimates are visibly labelled unavailable.
- `plot_paired(ax, pairs, before_label=..., after_label=..., ylabel=..., panel=...)`
  requires explicit unique pair IDs with `before`/`after`. It connects only
  complete pairs, displays available endpoints, and labels incomplete counts.
  Pairing is never inferred from independently ordered samples.

Every plot function returns scalar source records suitable for export. Combine
records across panels using explicit panel IDs. Confidence intervals are not
computed here: provide both endpoints and a descriptive `interval_label`, and
state the confidence level, sampling unit, and method in the paper caption.
Intervals may lie away from their point estimate; they are drawn without
silently expanding them. Missing intervals are not replaced by zero-width CIs.
An isolated supplied interval is drawn with a vertical bar even in band mode,
because a one-point shaded band would otherwise have zero area and be invisible.

## Export and traceability

`export_figure(figure, out_dir, name, source_rows=..., metadata=..., dpi=300,
overwrite=False)` writes:

- `name.png`: raster preview, default 300 dpi.
- `name.pdf`: vector-friendly export with embedded TrueType fonts where supported.
- `name.source.csv`: the supplied scalar records, including missing-value status.
- `name.metadata.json`: declared provenance/caption, row count, columns, source
  record hash, Matplotlib version, file sizes and PNG/PDF/CSV SHA-256 hashes.

Metadata requires `data_status` (`synthetic`, `simulation`, or `empirical`),
`provenance`, and `caption`. Synthetic exports are visibly labelled in both
formats. Simulation records declaring an `uncalibrated...` calibration status
receive an uncalibrated marker. These are caller declarations, not proof of
validity. A plotted result never becomes empirical because it looks polished.

NaN and infinity are rejected. `None`, absent fields in heterogeneous rows, and
empty strings become empty CSV cells; explicit `status` fields distinguish
unavailable numeric observations. No absent numeric value is converted to zero.
Use the source rows returned by the plotters, concatenated in plotting-call
order. Export checks those rows against an internal copy and verifies that the
registered line/interval data have not been changed or removed. This check also
runs after rendering. Changes to fonts, colours, captions and layout are allowed.
The manifest records `source_binding.status=verified_package_data`; its stated
scope covers only package data geometry and source rows. Custom artists,
annotations and the scientific validity of the supplied data are not verified.
Fully manual Matplotlib figures may still be exported, but are explicitly
recorded as `unverified_manual`.

Files are staged before publication. Existing bundle paths raise unless an
overwrite is explicit. Temporary synthetic markers are removed from the source
Figure even when rendering fails. Export does not close the Figure.
An export lock prevents this exporter from concurrently publishing the same
bundle. Metadata is installed last. Ordinary publication failures restore prior
files (including a partially existing bundle); if recovery itself fails, the
error identifies the retained recovery directory. This is not an atomic
four-file read transaction: readers must check the manifest file hashes before
using a bundle, and a process crash can require manual recovery or lock removal.

## What was retained and removed

The extraction audited these historical source files before their retirement:

- `paper_experiments_v3/figures/make_paper_figures.py`: retained the ink/plum/rose
  palette, font fallback order, type-42 PDF fonts, restrained grids, line/marker
  widths, left panel titles, and single/double-column sizing.
- `legacy_experiments/archive2/scripts/plot_calibrated_figures.py`: retained the
  principle of redundant marker shape and line style for distinguishable series.
- `legacy_experiments/archive/scaling_theory/paper_column_figures.py`: retained
  compact multicolumn/multipanel layout principles.
- `paper_experiments/figure_rendering.py`: retained explicit source exports and
  visible synthetic-fixture identification, implemented directly in Matplotlib.

No historical row, numerical fit, collapse threshold, seed, scenario palette,
fixed size selection, intervention ranking, or teaser PDF was migrated. Generic
layouts use current supplied labels and data. The retired source paths above are
provenance notes, not runtime imports or file reads.

## Verification

Run `.venv/bin/python -m pytest tests/test_figures.py -q`. Synthetic render tests
write only to temporary directories. They verify missing/nonmonotonic values,
explicit intervals and pair IDs, scoped style settings, image formats, source
exports and file hashes, overwrite protection, and independence from the retired
directories. Failure-injection tests cover partial publication rollback and
source/artist mismatch rejection. These are rendering tests, not validation of
a scientific claim.
