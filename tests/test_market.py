import subprocess
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pytest

from cbce.market.event_study import (
    format_event_study_table,
    non_event_placebo,
    ols_hc3,
    run_event_study,
    student_t_crit_95,
    student_t_two_sided_p,
)
from cbce.market.events import build_events, resolve_event_window
from cbce.market.fred import fred_csv_url, ingest_fred_yields, parse_fred_csv
from cbce.sources.base import FetchResult
from cbce.store.ddl import create_schema
from cbce.store.runs import DirtyTreeError
from cbce.store.schema import Bank, DocType

NY = ZoneInfo("America/New_York")
NOW = datetime(2026, 12, 13, tzinfo=UTC)


def git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), "-c", "commit.gpgsign=false", *args],
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    git(path, "init", "-q")
    git(path, "config", "user.email", "t@example.test")
    git(path, "config", "user.name", "T")
    (path / "code.py").write_text("x = 1\n")
    git(path, "add", ".")
    git(path, "commit", "-q", "-m", "initial")
    return path


def test_parse_fred_csv_skips_missing_dots_and_parses_values() -> None:
    csv_bytes = b"observation_date,DGS2\n2024-01-01,.\n2024-01-02,4.33\n2024-01-03,4.35\n"

    obs = parse_fred_csv("DGS2", csv_bytes, NOW)

    assert [(o.series, o.date, o.value) for o in obs] == [
        ("DGS2", date(2024, 1, 2), 4.33),
        ("DGS2", date(2024, 1, 3), 4.35),
    ]


def test_ingest_fred_yields_archives_raw_and_is_idempotent(tmp_path: Path) -> None:
    conn = duckdb.connect(":memory:")
    create_schema(conn)
    payloads = {
        fred_csv_url("DGS2"): b"observation_date,DGS2\n2024-01-30,4.36\n2024-01-31,4.27\n",
        fred_csv_url("DGS10"): b"observation_date,DGS10\n2024-01-30,4.06\n2024-01-31,3.99\n",
    }

    def fake_fetch(url: str) -> FetchResult:
        return FetchResult(payloads[url], url)

    first = ingest_fred_yields(conn, tmp_path / "raw", fake_fetch, now=lambda: NOW)
    second = ingest_fred_yields(conn, tmp_path / "raw", fake_fetch, now=lambda: NOW)

    assert first.series_counts == {"DGS2": 2, "DGS10": 2}
    assert first.raw_hashes == second.raw_hashes
    assert conn.execute("SELECT count(*) FROM yield_obs").fetchone()[0] == 4


@pytest.mark.parametrize(
    ("event_ts", "precision", "expected"),
    [
        pytest.param(
            datetime(2020, 3, 13, 14, 0, tzinfo=NY),
            "minute",
            (date(2020, 3, 12), date(2020, 3, 13)),
            id="weekday_2pm_et",
        ),
        pytest.param(
            datetime(2020, 3, 15, 17, 0, tzinfo=NY),
            "minute",
            (date(2020, 3, 13), date(2020, 3, 16)),
            id="sunday_covid_emergency_cut",
        ),
        pytest.param(
            datetime(2020, 3, 13, 17, 30, tzinfo=NY),
            "minute",
            (date(2020, 3, 13), date(2020, 3, 16)),
            id="weekday_after_close",
        ),
        pytest.param(
            datetime(2020, 3, 13, 23, 59, 59, tzinfo=NY),
            "day",
            (date(2020, 3, 12), date(2020, 3, 13)),
            id="legacy_day_precision_uses_same_day",
        ),
    ],
)
def test_resolve_event_window_handles_point_in_time_edge_cases(
    event_ts: datetime, precision: str, expected: tuple[date, date]
) -> None:
    trading_days = [
        date(2020, 3, 11),
        date(2020, 3, 12),
        date(2020, 3, 13),
        date(2020, 3, 16),
        date(2020, 3, 17),
    ]
    assert resolve_event_window(event_ts, precision, trading_days) == expected


def test_student_t_matches_known_critical_values() -> None:
    # Classic two-sided 5% critical values: df=10 -> 2.2281, df=200 -> 1.9719
    assert student_t_two_sided_p(2.228139, 10) == pytest.approx(0.05, abs=1e-4)
    assert student_t_crit_95(10) == pytest.approx(2.228139, abs=1e-3)
    assert student_t_crit_95(200) == pytest.approx(1.9719, abs=1e-3)


def test_ols_hc3_recovers_slope_and_distinguishes_signal_from_null() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 0.3, size=80)
    y_signal = 1.0 + 15.0 * x + rng.normal(0.0, 2.0, size=80)
    y_null = rng.normal(0.0, 5.0, size=80)

    sig = ols_hc3(x, y_signal, n_permutations=1000, seed=1)
    null = ols_hc3(x, y_null, n_permutations=1000, seed=1)

    assert sig.beta_bps == pytest.approx(15.0, abs=2.5)
    assert sig.ci_low_bps < sig.beta_bps < sig.ci_high_bps
    assert sig.p_value_hc3 < 0.001 and sig.perm_p_value < 0.005
    assert null.perm_p_value > 0.05


def test_non_event_placebo_flags_real_signal_against_noise_pool() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 0.4, size=40)
    pool = rng.normal(0.0, 4.0, size=500)

    placebo = non_event_placebo(x, observed_beta_bps=20.0, non_event_changes_bps=pool, n_draws=500)

    assert placebo.p_value < 0.01
    assert abs(placebo.beta_mean_bps) < 1.5


def test_build_events_and_run_event_study_end_to_end(repo: Path) -> None:
    conn = duckdb.connect(":memory:")
    create_schema(conn)

    # Create 200 synthetic weekdays of yields and 12 FOMC statements spaced 14 days apart.
    start = date(2020, 1, 2)
    trading_days: list[date] = []
    cur = start
    while len(trading_days) < 200:
        if cur.weekday() < 5:
            trading_days.append(cur)
        cur += timedelta(days=1)

    rng = np.random.default_rng(123)
    dgs2_vals = [2.0]
    dgs10_vals = [2.5]
    event_indices = [15 + 14 * i for i in range(12)]
    stance_diffs = [0.4, -0.5, 0.3, -0.2, 0.6, -0.4, 0.2, -0.3, 0.5, -0.6, 0.4, -0.2]
    event_signal = dict(zip(event_indices, stance_diffs, strict=True))

    for i in range(1, len(trading_days)):
        shock = 0.20 * event_signal.get(i, 0.0)  # +20 bps per +1.0 stance diff on event days
        dgs2_vals.append(dgs2_vals[-1] + shock + float(rng.normal(0, 0.02)))
        dgs10_vals.append(dgs10_vals[-1] + 0.5 * shock + float(rng.normal(0, 0.02)))

    obs_rows = []
    for dt, v2, v10 in zip(trading_days, dgs2_vals, dgs10_vals, strict=True):
        obs_rows.append(["DGS2", dt, v2, NOW])
        obs_rows.append(["DGS10", dt, v10, NOW])
    conn.executemany("INSERT INTO yield_obs VALUES (?, ?, ?, ?)", obs_rows)

    for k, idx in enumerate(event_indices):
        dt = trading_days[idx]
        ts = datetime(dt.year, dt.month, dt.day, 14, 0, tzinfo=NY)
        doc_id = f"doc-{k:02d}"
        conn.execute(
            "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [doc_id, "fed", "statement", ts, "minute", ts, f"https://ex/{k}", f"raw/{k}", NOW],
        )
        conn.execute(
            "INSERT INTO doc_scores VALUES (?, ?, ?, ?, ?, ?)",
            [doc_id, "encoder", None, stance_diffs[k], stance_diffs[k], "run-score-1"],
        )

    events = build_events(conn, bank=Bank.FED, doc_type=DocType.STATEMENT)
    assert len(events) == 12

    metrics, run = run_event_study(
        conn,
        repo,
        ["run-score-1"],
        n_permutations=500,
        n_placebo_draws=500,
    )

    assert run is not None
    dgs2 = metrics["results"]["encoder"]["DGS2"]
    assert dgs2["primary"]["n"] == 12
    assert dgs2["primary"]["beta_bps"] > 10.0
    assert dgs2["primary"]["perm_p_value"] < 0.02
    assert dgs2["pre_release_placebo"]["perm_p_value"] > 0.05
    assert dgs2["non_event_placebo"]["p_value"] < 0.02
    assert "DGS2:" in format_event_study_table(metrics)


def test_run_event_study_refuses_dirty_tree(repo: Path) -> None:
    conn = duckdb.connect(":memory:")
    create_schema(conn)
    (repo / "code.py").write_text("x = 2\n")

    with pytest.raises(DirtyTreeError, match="--no-record"):
        run_event_study(conn, repo, ["run-1"])
