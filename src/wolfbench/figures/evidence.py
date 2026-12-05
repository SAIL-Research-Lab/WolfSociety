"""Bind package-rendered data to their source rows, without loading Matplotlib."""

import copy
import json


def _artist_data(artist):
    # Only data geometry and visibility are checked. Fonts, colours, labels,
    # reference annotations and axis layout remain caller-controlled styling.
    if hasattr(artist, "get_xydata"):
        data = artist.get_xydata().tolist()
    else:
        data = [
            (path.vertices.tolist(), None if path.codes is None else path.codes.tolist())
            for path in artist.get_paths()
        ]
        data.append(artist.get_offsets().tolist())
    # NaN is Matplotlib's internal missing-data sentinel; source rows use None.
    return json.dumps([artist.get_visible(), data], separators=(",", ":"), allow_nan=True)


def register_plot(ax, previous_artists, rows):
    """Remember the data artists just added by one completed plot call."""
    artists = [artist for artist in (*ax.lines, *ax.collections) if artist not in previous_artists]
    entry = {
        "rows": copy.deepcopy(rows),
        "axis": ax,
        "artists": [(artist, _artist_data(artist)) for artist in artists],
    }
    ledger = getattr(ax.figure, "_wolfbench_evidence", None)
    if ledger is None:
        ledger = []
        ax.figure._wolfbench_evidence = ledger
    ledger.append(entry)


def verify_evidence(figure, rows):
    """Check package data and rows; make no claim about arbitrary custom artists."""
    ledger = getattr(figure, "_wolfbench_evidence", None)
    if not ledger:
        return {"status": "unverified_manual", "scope": "No package plot data were registered."}
    expected = [row for entry in ledger for row in entry["rows"]]
    if json.dumps(rows, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("source_rows must match plotter-returned rows in plotting-call order")
    count = 0
    for entry in ledger:
        ax = entry["axis"]
        if ax not in figure.axes:
            raise ValueError("a registered data panel was removed from the figure")
        for artist, original in entry["artists"]:
            if artist not in ax.get_children() or _artist_data(artist) != original:
                raise ValueError(
                    "registered plot data were changed after source rows were recorded"
                )
            count += 1
    return {
        "status": "verified_package_data",
        "registered_artists": count,
        "scope": "Package plot data geometry and source rows; custom artists and annotations are not verified.",
    }
