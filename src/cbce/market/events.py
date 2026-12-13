"""Align central bank releases to trading-day yield windows (`events` table).

Point-in-time rule (hard rule 2):
- `window_start` is always the last bond-market trading day strictly before the release could
  move the close.
- `window_end` is always the first bond-market trading day close at or after the release.
- Weekend/holiday releases (e.g. Sunday 2020-03-15) and minute-precision releases at/after
  16:00 ET map to `(last trading day <= release date, first trading day > release date)`.
- Legacy `day`-precision releases store a synthetic `23:59:59 ET` timestamp; their local NY
  date is the release date itself and is never shifted forward unless it is a non-trading day.
"""

from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from typing import Literal
from zoneinfo import ZoneInfo

import duckdb

from cbce.store.schema import Bank, DocType, Event

NEW_YORK = ZoneInfo("America/New_York")
MARKET_CLOSE_HOUR_ET = 16


def resolve_event_window(
    event_ts: datetime,
    precision: Literal["minute", "day"],
    trading_dates: Sequence[date],
) -> tuple[date, date] | None:
    """Return `(window_start, window_end)` from sorted `trading_dates`, or None if out of range."""
    if len(trading_dates) < 2:
        return None
    local_ts = event_ts.astimezone(NEW_YORK)
    release_day = local_ts.date()
    after_close = precision == "minute" and local_ts.hour >= MARKET_CLOSE_HOUR_ET

    if after_close:
        # Release happened after `release_day`'s close (or on a weekend evening):
        # pre-window is last trading day <= release_day; post-window is first trading day > it.
        end_idx = bisect_right(trading_dates, release_day)
        start_idx = end_idx - 1
    else:
        # Release happened during the day (or day-precision on `release_day`):
        # post-window is first trading day >= release_day; pre-window is the trading day before it.
        end_idx = bisect_left(trading_dates, release_day)
        start_idx = end_idx - 1

    if start_idx < 0 or end_idx >= len(trading_dates):
        return None
    return trading_dates[start_idx], trading_dates[end_idx]


def load_yield_series(conn: duckdb.DuckDBPyConnection, series: str) -> dict[date, float]:
    rows = conn.execute(
        "SELECT date, value FROM yield_obs WHERE series = ? ORDER BY date", [series]
    ).fetchall()
    return {row[0]: float(row[1]) for row in rows}


def _diff_for_window(obs: Mapping[date, float], start: date, end: date) -> float | None:
    if start in obs and end in obs:
        return obs[end] - obs[start]
    return None


def build_events(
    conn: duckdb.DuckDBPyConnection,
    *,
    bank: Bank = Bank.FED,
    doc_type: DocType = DocType.STATEMENT,
) -> list[Event]:
    """Compute and upsert `events` for every ingested release covered by stored yield data."""
    dgs2 = load_yield_series(conn, "DGS2")
    dgs10 = load_yield_series(conn, "DGS10")
    trading_dates = sorted(set(dgs2) | set(dgs10))
    if len(trading_dates) < 2:
        return []

    doc_rows = conn.execute(
        """
        SELECT doc_id, CAST(event_ts AS VARCHAR), published_at_precision
        FROM documents
        WHERE bank = ? AND doc_type = ?
        ORDER BY published_at, doc_id
        """,
        [bank.value, doc_type.value],
    ).fetchall()

    events: list[Event] = []
    for doc_id, event_ts_raw, precision in doc_rows:
        event_ts = datetime.fromisoformat(event_ts_raw)
        window = resolve_event_window(event_ts, precision, trading_dates)
        if window is None:
            continue
        start, end = window
        events.append(
            Event(
                event_id=f"{bank.value}-{doc_id[:16]}",
                bank=bank,
                doc_id=doc_id,
                release_ts=event_ts,
                window_start=start,
                window_end=end,
                yield_change_2y=_diff_for_window(dgs2, start, end),
                yield_change_10y=_diff_for_window(dgs10, start, end),
            )
        )

    conn.execute("BEGIN TRANSACTION")
    try:
        conn.executemany(
            "INSERT OR REPLACE INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                [
                    e.event_id,
                    e.bank.value,
                    e.doc_id,
                    e.release_ts,
                    e.window_start,
                    e.window_end,
                    e.yield_change_2y,
                    e.yield_change_10y,
                ]
                for e in events
            ],
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise

    return events
