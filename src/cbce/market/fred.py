"""Fetch and store daily Treasury yield series from FRED (public CSV endpoint, no API key).

Raw CSV bytes are stored immutably in `data/raw/` (hard rule 1) before parsed observations
are written into `yield_obs`.
"""

import csv
import io
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import duckdb

from cbce.sources.base import Fetcher
from cbce.store import raw
from cbce.store.schema import YieldObs

FRED_SERIES: tuple[str, ...] = ("DGS2", "DGS10")
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"


@dataclass(frozen=True)
class YieldIngestReport:
    series_counts: dict[str, int]
    raw_hashes: dict[str, str]


def fred_csv_url(series: str) -> str:
    return FRED_CSV_URL.format(series=series)


def parse_fred_csv(series: str, content: bytes, fetched_at: datetime) -> list[YieldObs]:
    """Parse a FRED CSV (`observation_date,<series>` or `DATE,<series>`), skipping `.` rows."""
    text = content.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames or series not in reader.fieldnames:
        raise ValueError(f"FRED CSV missing column {series!r}; found {reader.fieldnames!r}")
    date_col = next((c for c in reader.fieldnames if c.lower() in ("observation_date", "date")), "")
    if not date_col:
        raise ValueError(f"FRED CSV missing date column; found {reader.fieldnames!r}")

    observations: list[YieldObs] = []
    for row in reader:
        raw_value = (row.get(series) or "").strip()
        if not raw_value or raw_value == ".":
            continue
        obs_date = date.fromisoformat(row[date_col].strip())
        observations.append(
            YieldObs(
                series=series,
                date=obs_date,
                value=float(raw_value),
                fetched_at=fetched_at,
            )
        )
    return observations


def upsert_yield_obs(conn: duckdb.DuckDBPyConnection, observations: Sequence[YieldObs]) -> int:
    """Idempotently store yield observations in `yield_obs`."""
    if not observations:
        return 0
    conn.executemany(
        "INSERT OR REPLACE INTO yield_obs VALUES (?, ?, ?, ?)",
        [[o.series, o.date, o.value, o.fetched_at] for o in observations],
    )
    return len(observations)


def ingest_fred_yields(
    conn: duckdb.DuckDBPyConnection,
    raw_root: Path,
    fetcher: Fetcher,
    *,
    series: Sequence[str] = FRED_SERIES,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> YieldIngestReport:
    """Fetch public FRED CSVs, archive raw bytes, and populate `yield_obs`."""
    series_counts: dict[str, int] = {}
    raw_hashes: dict[str, str] = {}
    for code in series:
        fetched_at = now()
        result = fetcher(fred_csv_url(code))
        digest, _ = raw.put(raw_root, result.content)
        observations = parse_fred_csv(code, result.content, fetched_at)
        conn.execute("BEGIN TRANSACTION")
        try:
            count = upsert_yield_obs(conn, observations)
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        series_counts[code] = count
        raw_hashes[code] = digest
    return YieldIngestReport(series_counts=series_counts, raw_hashes=raw_hashes)
