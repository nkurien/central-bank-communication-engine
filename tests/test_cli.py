from pathlib import Path

import duckdb
import pytest

from cbce.cli import build_parser, main
from cbce.sources.base import FetchResult
from cbce.sources.fed.adapter import CALENDAR_URL

FIXTURES = Path(__file__).parent / "fixtures"
PAGE_2024 = (FIXTURES / "fomc_statement_2024-01-31.html").read_bytes()
URL_2024 = "https://www.federalreserve.gov/newsevents/pressreleases/monetary20240131a.htm"
CALENDAR = '<a href="/newsevents/pressreleases/monetary20240131a.htm">HTML</a>'


def fake_fetch(url: str) -> FetchResult:
    pages = {CALENDAR_URL: CALENDAR.encode(), URL_2024: PAGE_2024}
    return FetchResult(pages.get(url, b"<html></html>"), url)


@pytest.mark.parametrize(
    ("argv", "attribute", "expected"),
    [
        pytest.param(["ingest"], "first_year", 1999, id="default_first_year"),
        pytest.param(["ingest"], "interval", 3.0, id="default_interval_is_polite"),
        pytest.param(["ingest", "--limit", "10"], "limit", 10, id="limit"),
        pytest.param(["ingest", "--refetch"], "refetch", True, id="refetch"),
        pytest.param(
            ["eval-test", "--frozen-run", "run-1", "--llm", "qwen3:4b"],
            "frozen_run",
            "run-1",
            id="eval_test_frozen_run",
        ),
        pytest.param(["score", "--bank", "fed"], "doc_type", "statement", id="score_defaults"),
        pytest.param(["fetch-yields"], "interval", 1.0, id="fetch_yields_defaults"),
        pytest.param(
            ["eval-events", "--score-run", "run-1", "--score-run", "run-2"],
            "score_runs",
            ["run-1", "run-2"],
            id="eval_events_multiple_runs",
        ),
        pytest.param(
            [
                "eval-leakage",
                "--llm",
                "qwen3:4b",
                "--frozen-run",
                "r0",
                "--llm-score-run",
                "r1",
                "--baseline-score-run",
                "r2",
            ],
            "cutoff",
            "2025-05-01",
            id="eval_leakage_defaults",
        ),
        pytest.param(["site"], "out", Path("site/data"), id="site_defaults"),
    ],
)
def test_parser_options(argv: list[str], attribute: str, expected: object) -> None:
    # Arrange / Act
    args = build_parser().parse_args(argv)

    # Assert
    assert getattr(args, attribute) == expected


def test_ingest_command_reports_and_stores(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    # Arrange
    db, raw = tmp_path / "db" / "cbce.duckdb", tmp_path / "raw"
    argv = ["ingest", "--first-year", "2021", "--db", str(db), "--raw", str(raw)]

    # Act
    code = main(argv, fetch=fake_fetch)

    # Assert
    assert code == 0
    assert "new=1" in capsys.readouterr().out
    conn = duckdb.connect(str(db))
    assert conn.execute("SELECT count(*) FROM sentences").fetchone()[0] == 14
