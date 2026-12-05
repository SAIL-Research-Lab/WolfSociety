import zipfile

import pytest

from wolfbench.core.market_statistics import describe_lobster_level_one


def test_price_units_event_weighting_and_execution_type(tmp_path):
    path = tmp_path / "sample.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("TEST_orderbook_1.csv", "1010000,10,990000,20\n1010000,10,990000,20\n")
        archive.writestr("TEST_message_1.csv", "34200,4,1,2,990000,1\n34200,5,2,3,1000000,-1\n")
    result = describe_lobster_level_one(path)
    assert result["row_count"] == 2  # Repeated book snapshots must be retained.
    assert result["spread_USD_quantiles"]["0.5"] == 2
    assert result["spread_basis_points_quantiles"]["0.5"] == 200
    assert result["visible_execution_events"] == result["hidden_execution_events"] == 1


def test_message_book_alignment_required(tmp_path):
    path = tmp_path / "bad.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("TEST_orderbook_1.csv", "1010000,10,990000,20\n")
        archive.writestr("TEST_message_1.csv", "34200,4,1,2,990000,1\n34200,5,2,3,1000000,-1\n")
    with pytest.raises(ValueError, match="alignment"):
        describe_lobster_level_one(path)


@pytest.mark.parametrize(
    "book,message",
    [
        ("inf,10,990000,20\n", "34200,4,1,2,990000,1\n"),
        ("1010000,-1,990000,20\n", "34200,4,1,2,990000,1\n"),
        ("1010000,10,990000,20\n", "86400,4,1,2,990000,1\n"),
        (
            "1010000,10,990000,20\n1010000,10,990000,20\n",
            "34201,4,1,2,990000,1\n34200,5,2,3,1000000,-1\n",
        ),
    ],
)
def test_invalid_numeric_units_or_event_chronology_rejected(tmp_path, book, message):
    p = tmp_path / "bad.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("TEST_orderbook_1.csv", book)
        z.writestr("TEST_message_1.csv", message)
    with pytest.raises(ValueError):
        describe_lobster_level_one(p)


def test_matching_row_counts_do_not_pair_different_dates(tmp_path):
    p = tmp_path / "bad.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("AAPL_2020-01-01_orderbook_1.csv", "1010000,10,990000,20\n")
        z.writestr("AAPL_2020-01-02_message_1.csv", "34200,4,1,2,990000,1\n")
    with pytest.raises(ValueError, match="alignment"):
        describe_lobster_level_one(p)
