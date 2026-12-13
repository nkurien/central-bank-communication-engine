"""FOMC yield event study: OLS with HC3 robust SEs, permutation tests and placebo tests.

Primary specification: daily Treasury yield change (in basis points) regressed on meeting-to-meeting
stance diff (`diff_vs_previous`, overall document score). Null results are reported as prominently
as positive ones.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from cbce.market.events import load_yield_series
from cbce.store.runs import DirtyTreeError, git_state, new_run_id, record_run
from cbce.store.schema import Bank, DocType, Run

EVENT_STUDY_SEED = 20261213
N_PERMUTATIONS = 5000
N_PLACEBO_DRAWS = 2000


@dataclass(frozen=True)
class OLSResult:
    n: int
    alpha_bps: float
    beta_bps: float
    se_hc3_bps: float
    t_stat: float
    p_value_hc3: float
    ci_low_bps: float
    ci_high_bps: float
    r_squared: float
    perm_p_value: float


@dataclass(frozen=True)
class NonEventPlacebo:
    n_draws: int
    p_value: float
    beta_mean_bps: float
    beta_sd_bps: float


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularized incomplete beta function (Lentz's method)."""
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p(t_stat: float, df: int) -> float:
    """Exact two-sided p-value for a Student-t statistic with `df` degrees of freedom."""
    if df <= 0:
        raise ValueError("df must be positive")
    x = df / (df + t_stat * t_stat)
    return float(_regularized_incomplete_beta(df / 2.0, 0.5, x))


def student_t_crit_95(df: int) -> float:
    """Two-sided 95% critical value for Student-t(df) via bisection."""
    lo, hi = 1.9, 13.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if student_t_two_sided_p(mid, df) > 0.05:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def ols_hc3(
    x: Sequence[float],
    y_bps: Sequence[float],
    *,
    n_permutations: int = N_PERMUTATIONS,
    seed: int = EVENT_STUDY_SEED,
) -> OLSResult:
    """Simple OLS `y_bps = alpha + beta * x` with HC3 robust SE and permutation p-value."""
    xv = np.asarray(x, dtype=float)
    yv = np.asarray(y_bps, dtype=float)
    n = len(xv)
    if n != len(yv) or n < 4:
        raise ValueError(f"need matching x and y with n >= 4 (got {n} and {len(yv)})")
    xc = xv - xv.mean()
    sxx = float(np.dot(xc, xc))
    if sxx <= 0.0:
        raise ValueError("zero variance in regressor x")

    design = np.column_stack([np.ones(n), xv])
    xtx_inv = np.linalg.inv(design.T @ design)
    coef = xtx_inv @ (design.T @ yv)
    alpha, beta = float(coef[0]), float(coef[1])

    resid = yv - design @ coef
    leverage = np.sum((design @ xtx_inv) * design, axis=1)
    weights = (resid**2) / np.maximum(1.0 - leverage, 1e-12) ** 2
    vcov = xtx_inv @ (design.T * weights) @ design @ xtx_inv
    se_hc3 = float(math.sqrt(max(vcov[1, 1], 0.0)))

    df = n - 2
    t_stat = beta / se_hc3 if se_hc3 > 0.0 else 0.0
    p_hc3 = student_t_two_sided_p(t_stat, df) if se_hc3 > 0.0 else 1.0
    t_crit = student_t_crit_95(df)
    ci_low = beta - t_crit * se_hc3
    ci_high = beta + t_crit * se_hc3

    yc = yv - yv.mean()
    sst = float(np.dot(yc, yc))
    ssr = float(np.dot(resid, resid))
    r_squared = 1.0 - ssr / sst if sst > 0.0 else 0.0

    rng = np.random.default_rng(seed)
    exceed = 0
    abs_beta = abs(beta)
    for _ in range(n_permutations):
        y_perm = rng.permutation(yc)
        b_perm = float(np.dot(xc, y_perm)) / sxx
        if abs(b_perm) >= abs_beta - 1e-15:
            exceed += 1
    perm_p = (1 + exceed) / (1 + n_permutations)

    return OLSResult(
        n=n,
        alpha_bps=alpha,
        beta_bps=beta,
        se_hc3_bps=se_hc3,
        t_stat=t_stat,
        p_value_hc3=p_hc3,
        ci_low_bps=ci_low,
        ci_high_bps=ci_high,
        r_squared=r_squared,
        perm_p_value=perm_p,
    )


def non_event_placebo(
    x: Sequence[float],
    observed_beta_bps: float,
    non_event_changes_bps: Sequence[float],
    *,
    n_draws: int = N_PLACEBO_DRAWS,
    seed: int = EVENT_STUDY_SEED + 1,
) -> NonEventPlacebo:
    """Regress random non-FOMC daily yield changes on `x` to build a placebo beta distribution."""
    xv = np.asarray(x, dtype=float)
    pool = np.asarray(non_event_changes_bps, dtype=float)
    n = len(xv)
    if len(pool) < n:
        raise ValueError(f"need at least {n} non-event trading days, got {len(pool)}")
    xc = xv - xv.mean()
    sxx = float(np.dot(xc, xc))
    if sxx <= 0.0:
        raise ValueError("zero variance in regressor x")

    rng = np.random.default_rng(seed)
    betas = np.empty(n_draws, dtype=float)
    for i in range(n_draws):
        sample = rng.choice(pool, size=n, replace=False)
        betas[i] = float(np.dot(xc, sample - sample.mean())) / sxx
    exceed = int(np.sum(np.abs(betas) >= abs(observed_beta_bps) - 1e-15))
    return NonEventPlacebo(
        n_draws=n_draws,
        p_value=(1 + exceed) / (1 + n_draws),
        beta_mean_bps=float(betas.mean()),
        beta_sd_bps=float(betas.std(ddof=1)),
    )


def _daily_changes_bps(obs: Mapping[date, float]) -> dict[date, float]:
    """Map each trading day `t` to `(obs[t] - obs[t-1]) * 100` (basis points)."""
    dates = sorted(obs)
    return {dates[i]: (obs[dates[i]] - obs[dates[i - 1]]) * 100.0 for i in range(1, len(dates))}


def _load_event_rows(
    conn: duckdb.DuckDBPyConnection,
    score_run_ids: Sequence[str],
    bank: Bank,
    doc_type: DocType,
) -> dict[str, list[tuple[str, date, date, str, float, float | None, float | None]]]:
    """Load `(doc_id, window_start, window_end, precision, diff, dy2, dy10)` grouped by scorer."""
    placeholders = ", ".join(["?"] * len(score_run_ids))
    rows = conn.execute(
        f"""
        SELECT ds.scorer, ds.doc_id, e.window_start, e.window_end, d.published_at_precision,
               ds.diff_vs_previous, e.yield_change_2y, e.yield_change_10y
        FROM doc_scores ds
        JOIN events e ON e.doc_id = ds.doc_id
        JOIN documents d ON d.doc_id = ds.doc_id
        WHERE ds.run_id IN ({placeholders})
          AND ds.topic IS NULL
          AND ds.diff_vs_previous IS NOT NULL
          AND d.bank = ?
          AND d.doc_type = ?
        ORDER BY ds.scorer, d.published_at, ds.doc_id
        """,
        [*score_run_ids, bank.value, doc_type.value],
    ).fetchall()
    by_scorer: dict[str, list[tuple[str, date, date, str, float, float | None, float | None]]] = {}
    for scorer, doc_id, w_start, w_end, prec, diff, dy2, dy10 in rows:
        by_scorer.setdefault(scorer, []).append(
            (doc_id, w_start, w_end, prec, float(diff), dy2, dy10)
        )
    return by_scorer


def run_event_study(
    conn: duckdb.DuckDBPyConnection,
    repo: Path,
    score_run_ids: Sequence[str],
    *,
    bank: Bank = Bank.FED,
    doc_type: DocType = DocType.STATEMENT,
    record: bool = True,
    n_permutations: int = N_PERMUTATIONS,
    n_placebo_draws: int = N_PLACEBO_DRAWS,
    seed: int = EVENT_STUDY_SEED,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> tuple[dict[str, Any], Run | None]:
    """Run the FOMC yield event study across all scorers in `score_run_ids`."""
    if not score_run_ids:
        raise ValueError("at least one score_run_id is required")
    started_at = now()
    state = git_state(repo)
    if record and state.dirty:
        raise DirtyTreeError("uncommitted changes: commit them first, or pass --no-record")

    by_scorer = _load_event_rows(conn, score_run_ids, bank, doc_type)
    if not by_scorer:
        raise ValueError("no matched (doc_scores, events) rows found for the given score_run_ids")

    series_map = {
        "DGS2": (load_yield_series(conn, "DGS2"), 5),
        "DGS10": (load_yield_series(conn, "DGS10"), 6),
    }
    daily_changes = {name: _daily_changes_bps(obs) for name, (obs, _) in series_map.items()}
    event_end_dates = {row[2] for rows in by_scorer.values() for row in rows}

    results: dict[str, dict[str, Any]] = {}
    for scorer in sorted(by_scorer):
        rows = by_scorer[scorer]
        scorer_out: dict[str, Any] = {}
        min_date = min(r[1] for r in rows)
        max_date = max(r[2] for r in rows)

        for series_name, (_, col_idx) in series_map.items():
            changes = daily_changes[series_name]
            valid = [r for r in rows if r[col_idx] is not None]
            if len(valid) < 4:
                continue

            x_all = [r[4] for r in valid]
            y_all_bps = [float(r[col_idx]) * 100.0 for r in valid]
            primary = ols_hc3(x_all, y_all_bps, n_permutations=n_permutations, seed=seed)

            # Pre-release placebo: trading day strictly BEFORE window_start -> window_start.
            pre_pairs = [(r[4], changes[r[1]]) for r in valid if r[1] in changes]
            pre_placebo = (
                ols_hc3(
                    [p[0] for p in pre_pairs],
                    [p[1] for p in pre_pairs],
                    n_permutations=n_permutations,
                    seed=seed + 2,
                )
                if len(pre_pairs) >= 4
                else None
            )

            # Non-FOMC random trading days within the sample date span.
            non_event_pool = [
                val
                for dt, val in changes.items()
                if min_date <= dt <= max_date and dt not in event_end_dates
            ]
            non_event = (
                non_event_placebo(
                    x_all,
                    primary.beta_bps,
                    non_event_pool,
                    n_draws=n_placebo_draws,
                    seed=seed + 1,
                )
                if len(non_event_pool) >= len(x_all)
                else None
            )

            # Precision split: pre-2016 day-precision vs 2016+ minute-precision.
            by_precision: dict[str, Any] = {}
            for prec in ("day", "minute"):
                sub = [r for r in valid if r[3] == prec]
                if len(sub) >= 4:
                    sub_res = ols_hc3(
                        [r[4] for r in sub],
                        [float(r[col_idx]) * 100.0 for r in sub],
                        n_permutations=n_permutations,
                        seed=seed + 3,
                    )
                    by_precision[prec] = asdict(sub_res)

            scorer_out[series_name] = {
                "primary": asdict(primary),
                "pre_release_placebo": asdict(pre_placebo) if pre_placebo else None,
                "non_event_placebo": asdict(non_event) if non_event else None,
                "by_precision": by_precision,
            }
        results[scorer] = scorer_out

    config: dict[str, Any] = {
        "kind": "event_study",
        "bank": bank.value,
        "doc_type": doc_type.value,
        "score_run_ids": list(score_run_ids),
        "regressor": "diff_vs_previous",
        "units": "bps_per_unit_stance_diff",
        "se": "HC3",
        "n_permutations": n_permutations,
        "n_placebo_draws": n_placebo_draws,
        "seed": seed,
    }
    metrics = {"bank": bank.value, "doc_type": doc_type.value, "results": results}

    run: Run | None = None
    if record:
        run_id = new_run_id(state.sha, started_at)
        run = record_run(conn, repo, run_id, config, metrics, started_at, state.sha)
    return metrics, run


def format_event_study_table(metrics: Mapping[str, Any]) -> str:
    """Human-readable summary table of event study betas, HC3 CIs, and placebo checks."""
    lines = ["Event study: daily yield change (bps) on meeting-to-meeting stance diff (HC3 SE)"]
    results: Mapping[str, Mapping[str, Any]] = metrics["results"]
    for series in ("DGS2", "DGS10"):
        lines.append(f"\n{series}:")
        lines.append(
            "  scorer         n   beta(bps)   95% HC3 CI         p(perm)   R2     "
            "pre-day beta (p)   non-FOMC p"
        )
        for scorer, series_data in sorted(results.items()):
            entry = series_data.get(series)
            if not entry:
                continue
            p = entry["primary"]
            pre = entry.get("pre_release_placebo")
            ne = entry.get("non_event_placebo")
            pre_str = f"{pre['beta_bps']:+6.2f} ({pre['perm_p_value']:.3f})" if pre else "n/a"
            ne_str = f"{ne['p_value']:.3f}" if ne else "n/a"
            ci_str = f"[{p['ci_low_bps']:+6.2f}, {p['ci_high_bps']:+6.2f}]"
            lines.append(
                f"  {scorer:13s} {p['n']:3d}  {p['beta_bps']:+7.2f}    {ci_str}   "
                f"{p['perm_p_value']:.3f}   {p['r_squared']:.3f}   {pre_str:16s}   {ne_str}"
            )
    return "\n".join(lines)
