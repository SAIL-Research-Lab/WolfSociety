"""Synthetic rendering/traceability checks; all exports use pytest temp paths."""

import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")
import matplotlib

from wolfbench.figures import (
    Curve,
    Interval,
    export_figure,
    make_panels,
    paper_style,
    plot_intervals,
    plot_paired,
    plot_response,
)


def test_response_preserves_nonmonotonic_negative_and_missing_values():
    figure, (ax,) = make_panels()
    rows = plot_response(
        ax,
        [
            Curve(
                "supplied",
                [0, 1, 2, 3],
                [-1, 2, None, 1],
                [-2, 1, None, 0],
                [0, 3, None, 2],
                "95% bootstrap CI",
            )
        ],
        xlabel="Dose",
        ylabel="Outcome",
    )
    assert [row["estimate"] for row in rows] == [-1, 2, None, 1]
    assert rows[2]["status"] == "missing"
    values = ax.lines[0].get_ydata()
    assert values[0] == -1 and values[1] == 2 and math.isnan(values[2]) and values[3] == 1
    # Only the supplied response joins points; any extra lines are CI caps.
    assert len([line for line in ax.lines if line.get_linestyle() != "None"]) == 1
    figure.canvas.draw()


def test_intervals_need_not_contain_the_point_and_no_interval_is_invented():
    figure, axes = make_panels(1, 2, width="double", titles=["Response", "Comparison"])
    rows = plot_response(
        axes[0],
        [Curve("biased CI", [0, 1], [2, 1], [0, -1], [1, 0], "Supplied CI")],
        xlabel="Dose",
        ylabel="Outcome",
        interval_style="bars",
    )
    comparisons = plot_intervals(
        axes[1],
        [
            Interval("supplied", 2, -1, 1, "Supplied CI"),
            Interval("point only", -2),
            Interval("unavailable", None),
        ],
        xlabel="Effect",
        reference=None,
    )
    assert rows[0]["upper"] == 1 and rows[0]["estimate"] == 2
    assert comparisons[1]["lower"] is None and comparisons[2]["estimate"] is None
    assert any(text.get_text() == "unavailable" for text in axes[1].texts)
    figure.canvas.draw()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"x": [0, 0], "estimate": [1, 2]},
        {"x": [1, 0], "estimate": [1, 2]},
        {"x": [0, 1], "estimate": [1]},
        {"x": [0], "estimate": [float("nan")]},
        {"x": [True], "estimate": [1]},
        {"x": [0], "estimate": [1], "lower": [0]},
        {"x": [0], "estimate": [1], "lower": [0], "upper": [2]},
        {"x": [0], "estimate": [None], "lower": [0], "upper": [2], "interval_label": "CI"},
        {"x": [0], "estimate": [1], "lower": [2], "upper": [0], "interval_label": "CI"},
    ],
)
def test_malformed_curves_fail_instead_of_sorting_or_imputing(kwargs):
    with pytest.raises(ValueError):
        Curve("series", **kwargs)


def test_paired_records_connect_only_explicit_complete_pairs():
    figure, (ax,) = make_panels()
    rows = plot_paired(
        ax,
        [
            {"pair_id": "a", "before": 1, "after": 3},
            {"pair_id": "b", "before": 2, "after": None},
            {"pair_id": "c", "before": None, "after": None},
        ],
        before_label="Control",
        after_label="Treatment",
        ylabel="Outcome",
    )
    assert [r["status"] for r in rows] == ["complete", "incomplete", "incomplete"]
    assert len([line for line in ax.lines if len(line.get_xdata()) == 2]) == 1
    assert "2 incomplete pairs" in ax.texts[0].get_text()
    figure.canvas.draw()
    with pytest.raises(ValueError, match="duplicate"):
        plot_paired(
            ax,
            [{"pair_id": "a", "before": 1, "after": 2}] * 2,
            before_label="Control",
            after_label="Treatment",
            ylabel="Outcome",
        )


def test_style_context_restores_globals_and_panel_dimensions():
    # Resolve Matplotlib's lazy backend sentinel before comparing settings;
    # reading an unresolved backend itself can otherwise change this value.
    matplotlib.get_backend()
    before = matplotlib.rcParams.copy()
    with paper_style():
        assert matplotlib.rcParams["pdf.fonttype"] == 42
    assert dict(matplotlib.rcParams) == dict(before)
    figure, axes = make_panels(2, 2, width="double", titles=["One", "Two", "Three", "Four"])
    assert len(axes) == 4
    assert tuple(figure.get_size_inches()) == (7.0, 4.84)
    assert axes[0].get_title(loc="left") == "A  One"
    assert dict(matplotlib.rcParams) == dict(before)


def build_fixture():
    figure, axes = make_panels(
        1, 2, width="double", titles=["Observed response", "Matched observations"]
    )
    rows = plot_response(
        axes[0],
        [
            Curve(
                "A",
                [0, 0.1, 0.2],
                [0, 0.4, 0.3],
                [-0.1, 0.2, 0.1],
                [0.1, 0.6, 0.5],
                "Synthetic 95% CI",
            )
        ],
        xlabel="Requested fraction",
        ylabel="Diagnostic value",
        panel="A",
    )
    rows += plot_paired(
        axes[1],
        [
            {"pair_id": "one", "before": 0.1, "after": 0.3},
            {"pair_id": "two", "before": 0.4, "after": 0.2},
        ],
        before_label="Control",
        after_label="Treatment",
        ylabel="Diagnostic value",
        panel="B",
    )
    return figure, rows


def test_export_contains_exact_sources_formats_hashes_and_visible_fixture_marker(tmp_path):
    figure, rows = build_fixture()
    original_texts = list(figure.texts)
    result = export_figure(
        figure,
        tmp_path,
        "fixture",
        source_rows=rows,
        metadata={
            "data_status": "synthetic",
            "provenance": "test-local numbers",
            "caption": "Layout fixture; supplied intervals have no empirical meaning.",
        },
        dpi=100,
    )
    paths = {key: Path(value) for key, value in result["paths"].items()}
    assert paths["png"].read_bytes().startswith(b"\x89PNG")
    assert paths["pdf"].read_bytes().startswith(b"%PDF")
    manifest = json.loads(paths["metadata"].read_text())
    assert manifest == result["manifest"]
    assert manifest["source_row_count"] == len(rows)
    assert manifest["visible_marker"] == "SYNTHETIC FIXTURE - NOT SCIENTIFIC RESULTS"
    for key in ("png", "pdf", "source_csv"):
        assert (
            hashlib.sha256(paths[key].read_bytes()).hexdigest() == manifest["files"][key]["sha256"]
        )
    with paths["source_csv"].open(newline="") as handle:
        exported = list(csv.DictReader(handle))
    assert len(exported) == len(rows)
    assert exported[0]["estimate"] == "0.0"
    assert exported[3]["pair_id"] == "one" and exported[3]["estimate"] == ""
    assert list(figure.texts) == original_texts
    with pytest.raises(FileExistsError):
        export_figure(
            figure,
            tmp_path,
            "fixture",
            source_rows=rows,
            metadata={"data_status": "synthetic", "provenance": "fixture", "caption": "fixture"},
        )


def test_invalid_export_fails_before_creating_files(tmp_path):
    figure, rows = build_fixture()
    metadata = {"data_status": "synthetic", "provenance": "fixture", "caption": "fixture"}
    with pytest.raises(ValueError):
        export_figure(figure, tmp_path / "new", "../escape", source_rows=rows, metadata=metadata)
    with pytest.raises(ValueError):
        export_figure(
            figure, tmp_path / "new", "bad", source_rows=[{"x": float("nan")}], metadata=metadata
        )
    with pytest.raises(ValueError):
        export_figure(
            figure, tmp_path / "new", "bad", source_rows=rows, metadata={"data_status": "empirical"}
        )
    assert not (tmp_path / "new").exists()


def test_all_missing_response_is_visible_and_stays_missing():
    figure, (ax,) = make_panels()
    rows = plot_response(
        ax, [Curve("unknown", [0, 1], [None, None])], xlabel="Dose", ylabel="Outcome"
    )
    assert all(row["estimate"] is None for row in rows)
    assert any(text.get_text() == "No observed values" for text in ax.texts)
    assert tuple(ax.get_xlim()) == (0, 1)
    assert len(ax.get_yticks()) == 0
    figure.canvas.draw()


def test_export_marks_uncalibrated_simulation_and_can_explicitly_overwrite(tmp_path):
    figure, rows = build_fixture()
    kwargs = {
        "source_rows": rows,
        "dpi": 72,
        "metadata": {
            "data_status": "simulation",
            "calibration_status": "uncalibrated_synthetic",
            "provenance": "explicit fixture",
            "caption": "Rendering only",
        },
    }
    first = export_figure(figure, tmp_path, "uncalibrated", **kwargs)
    assert first["manifest"]["visible_marker"] == "UNCALIBRATED SIMULATION"
    second = export_figure(figure, tmp_path, "uncalibrated", overwrite=True, **kwargs)
    assert second["manifest"]["source_rows_sha256"] == first["manifest"]["source_rows_sha256"]


def test_failed_render_removes_temporary_watermark_and_publishes_nothing(tmp_path, monkeypatch):
    figure, rows = build_fixture()
    original = list(figure.texts)

    def fail(*args, **kwargs):
        raise RuntimeError("render failure")

    monkeypatch.setattr(figure, "savefig", fail)
    with pytest.raises(RuntimeError, match="render failure"):
        export_figure(
            figure,
            tmp_path,
            "failure",
            source_rows=rows,
            metadata={"data_status": "synthetic", "provenance": "fixture", "caption": "fixture"},
        )
    assert list(figure.texts) == original
    assert not list(tmp_path.iterdir())


def test_new_plotting_package_does_not_import_retired_directories():
    code = """
import importlib.abc, sys
class RejectRetired(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'paper_experiments', 'paper_experiments_v3', 'legacy_experiments'}:
            raise AssertionError('retired dependency: ' + fullname)
sys.meta_path.insert(0, RejectRetired())
import wolfbench.figures
assert 'matplotlib' not in sys.modules
fig, axes = wolfbench.figures.make_panels()
wolfbench.figures.plot_response(axes[0], [wolfbench.figures.Curve('x', [0,1], [1,0])], xlabel='x', ylabel='y')
fig.canvas.draw()
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


def test_isolated_band_intervals_remain_visible_without_filling_missing_bounds():
    figure, (ax,) = make_panels()
    rows = plot_response(
        ax,
        [Curve("supplied", [0, 1, 2], [1, 2, 3], [0, None, 2], [2, None, 4], "Supplied CI")],
        xlabel="Dose",
        ylabel="Outcome",
    )
    segments = ax.collections[1].get_segments()
    assert [segment.tolist() for segment in segments] == [[[0, 0], [0, 2]], [[2, 2], [2, 4]]]
    assert rows[1]["estimate"] == 2 and rows[1]["lower"] is rows[1]["upper"] is None
    figure.canvas.draw()


@pytest.mark.parametrize("mutation", ["source", "line", "interval", "removed"])
def test_export_rejects_changed_source_or_registered_data_before_writing(tmp_path, mutation):
    figure, rows = build_fixture()
    if mutation == "source":
        rows[0]["estimate"] = 100
    elif mutation == "line":
        figure.axes[0].lines[0].set_ydata([0, 100, 0.3])
    elif mutation == "interval":
        figure.axes[0].collections[0].get_paths()[0].vertices[0, 1] = 100
    else:
        figure.axes[0].lines[0].remove()
    with pytest.raises(ValueError, match="source_rows|plot data"):
        export_figure(
            figure,
            tmp_path / "unused",
            "invalid",
            source_rows=rows,
            metadata={"data_status": "synthetic", "provenance": "fixture", "caption": "fixture"},
        )
    assert not (tmp_path / "unused").exists()


def test_package_and_manual_source_verification_scopes_are_explicit(tmp_path):
    figure, rows = build_fixture()
    kwargs = {
        "metadata": {"data_status": "synthetic", "provenance": "fixture", "caption": "fixture"},
        "dpi": 72,
    }
    result = export_figure(figure, tmp_path, "bound", source_rows=rows, **kwargs)
    assert result["manifest"]["source_binding"]["status"] == "verified_package_data"
    manual, (ax,) = make_panels()
    ax.plot([0, 1], [1, 2])
    result = export_figure(
        manual, tmp_path, "manual", source_rows=[{"x": 0, "y": 1}, {"x": 1, "y": 2}], **kwargs
    )
    assert result["manifest"]["source_binding"]["status"] == "unverified_manual"


@pytest.mark.parametrize("existing", [False, True])
def test_failed_bundle_publication_restores_exact_previous_state(tmp_path, monkeypatch, existing):
    import wolfbench.figures.export as module

    kwargs = {
        "metadata": {"data_status": "synthetic", "provenance": "fixture", "caption": "fixture"},
        "dpi": 72,
    }
    if existing:
        figure, rows = build_fixture()
        export_figure(figure, tmp_path, "rollback", source_rows=rows, **kwargs)
    previous = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    figure, (ax,) = make_panels()
    rows = plot_response(
        ax, [Curve("replacement", [0, 1], [20, 30])], xlabel="Dose", ylabel="Outcome"
    )
    operation = "replace" if existing else "link"
    original = getattr(module.os, operation)
    failed = False

    def fail_second(source, target):
        nonlocal failed
        if Path(target).name == "rollback.pdf" and not failed:
            failed = True
            raise OSError("injected mid-publication failure")
        return original(source, target)

    monkeypatch.setattr(module.os, operation, fail_second)
    with pytest.raises(OSError, match="mid-publication"):
        export_figure(figure, tmp_path, "rollback", source_rows=rows, overwrite=existing, **kwargs)
    assert failed
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == previous


def test_export_checks_data_after_custom_draw_hook(tmp_path, monkeypatch):
    figure, rows = build_fixture()
    original = figure.savefig

    def changed_by_draw(*args, **kwargs):
        original(*args, **kwargs)
        figure.axes[0].lines[0].set_ydata([0, 100, 0.3])

    monkeypatch.setattr(figure, "savefig", changed_by_draw)
    with pytest.raises(ValueError, match="plot data"):
        export_figure(
            figure,
            tmp_path,
            "invalid",
            source_rows=rows,
            dpi=72,
            metadata={"data_status": "synthetic", "provenance": "fixture", "caption": "fixture"},
        )
    assert not list(tmp_path.iterdir())
