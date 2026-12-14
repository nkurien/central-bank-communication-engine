"""Command line entry point: `python -m cbce.cli ingest`."""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import duckdb

from cbce.eval.dev_report import (
    ExcludedSentencesError,
    dev_config,
    eval_dev,
    format_table,
    real_predictions,
)
from cbce.eval.labelled import load_labelled
from cbce.eval.leakage import (
    DEFAULT_CUTOFF,
    PROBE_PROMPT_PATH,
    format_leakage_report,
    run_leakage_suite,
)
from cbce.eval.test_report import (
    FrozenRunError,
    eval_test,
    eval_test_config,
    real_test_predictions,
)
from cbce.ingest import ingest
from cbce.market.event_study import format_event_study_table, run_event_study
from cbce.market.events import build_events
from cbce.market.fred import ingest_fred_yields
from cbce.reparse import reparse
from cbce.scoring import encoder
from cbce.scoring.llm import CallCache, LLMScorer, Prompt
from cbce.scoring.llm_client import OllamaClient
from cbce.scoring.statements import build_real_scorers, score_corpus, score_run_config
from cbce.site.export import export_site_data
from cbce.sources.base import Fetcher
from cbce.sources.fed.adapter import FedAdapter
from cbce.sources.fetch import http_fetch, rate_limited
from cbce.store.ddl import create_schema
from cbce.store.runs import DirtyTreeError
from cbce.store.schema import Bank, DocType


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cbce")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("ingest", help="discover, fetch, parse and register Fed statements")
    run.add_argument("--first-year", type=int, default=1999)
    run.add_argument("--last-year", type=int, default=None)
    run.add_argument("--limit", type=int, default=None, help="only the newest N releases")
    run.add_argument("--interval", type=float, default=3.0, help="seconds between requests")
    run.add_argument("--refetch", action="store_true", help="re-check pages already stored")
    run.add_argument("--db", type=Path, default=Path("data/processed/cbce.duckdb"))
    run.add_argument("--raw", type=Path, default=Path("data/raw"))
    redo = commands.add_parser(
        "reparse", help="re-derive documents and sentences from stored raw files (no network)"
    )
    redo.add_argument("--db", type=Path, default=Path("data/processed/cbce.duckdb"))
    dev = commands.add_parser(
        "eval-dev", help="score every baseline on the dev split and record the run"
    )
    dev.add_argument("--no-record", action="store_true", help="print only; never reaches the site")
    dev.add_argument("--no-encoder", action="store_true", help="skip the slow supervised encoder")
    dev.add_argument("--db", type=Path, default=Path("data/processed/cbce.duckdb"))
    dev.add_argument("--raw", type=Path, default=Path("data/raw"))
    dev.add_argument("--cache", type=Path, default=Path("data/processed/cache"))
    dev.add_argument("--llm", metavar="MODEL", help="also score with this local Ollama model")
    dev.add_argument("--prompt", type=Path, default=Path("prompts/stance_v1.md"))
    test = commands.add_parser(
        "eval-test",
        help="score a frozen prompt and all baselines once on the held-out test split",
    )
    test.add_argument("--frozen-run", required=True, help="recorded dev run_id to verify against")
    test.add_argument("--no-encoder", action="store_true", help="skip the supervised encoder")
    test.add_argument("--db", type=Path, default=Path("data/processed/cbce.duckdb"))
    test.add_argument("--raw", type=Path, default=Path("data/raw"))
    test.add_argument("--cache", type=Path, default=Path("data/processed/cache"))
    test.add_argument("--llm", metavar="MODEL", help="local Ollama model matching the frozen run")
    test.add_argument("--prompt", type=Path, default=Path("prompts/stance_v2.md"))
    sc = commands.add_parser(
        "score",
        help="score ingested documents into stance_scores and doc_scores",
    )
    sc.add_argument("--bank", default="fed", choices=[b.value for b in Bank])
    sc.add_argument("--doc-type", default="statement", choices=[d.value for d in DocType])
    sc.add_argument("--no-record", action="store_true", help="score only; write no run or scores")
    sc.add_argument(
        "--no-baselines", action="store_true", help="skip lm_tone, hand_list_v1 and finbert"
    )
    sc.add_argument("--no-encoder", action="store_true", help="skip the supervised encoder")
    sc.add_argument("--llm", metavar="MODEL", help="also score with this frozen local Ollama model")
    sc.add_argument("--prompt", type=Path, default=Path("prompts/stance_v2.md"))
    sc.add_argument(
        "--frozen-run", help="recorded dev run_id to verify --llm against (required with --llm)"
    )
    sc.add_argument("--db", type=Path, default=Path("data/processed/cbce.duckdb"))
    sc.add_argument("--raw", type=Path, default=Path("data/raw"))
    sc.add_argument("--cache", type=Path, default=Path("data/processed/cache"))
    fy = commands.add_parser(
        "fetch-yields", help="fetch FRED DGS2/DGS10 daily yields and build FOMC event windows"
    )
    fy.add_argument("--interval", type=float, default=1.0, help="seconds between FRED requests")
    fy.add_argument("--bank", default="fed", choices=[b.value for b in Bank])
    fy.add_argument("--doc-type", default="statement", choices=[d.value for d in DocType])
    fy.add_argument("--db", type=Path, default=Path("data/processed/cbce.duckdb"))
    fy.add_argument("--raw", type=Path, default=Path("data/raw"))
    ev = commands.add_parser(
        "eval-events", help="run FOMC yield event study on recorded document scores"
    )
    ev.add_argument(
        "--score-run",
        action="append",
        required=True,
        dest="score_runs",
        help="run_id from `score` (pass multiple times to combine baseline + LLM runs)",
    )
    ev.add_argument("--bank", default="fed", choices=[b.value for b in Bank])
    ev.add_argument("--doc-type", default="statement", choices=[d.value for d in DocType])
    ev.add_argument("--no-record", action="store_true", help="print only; do not record a run")
    ev.add_argument("--db", type=Path, default=Path("data/processed/cbce.duckdb"))
    lk = commands.add_parser(
        "eval-leakage",
        help="run pre/post cutoff split, masking ablation, and memorisation probe",
    )
    lk.add_argument("--llm", required=True, metavar="MODEL", help="local Ollama model")
    lk.add_argument("--prompt", type=Path, default=Path("prompts/stance_v2.md"))
    lk.add_argument("--probe-prompt", type=Path, default=PROBE_PROMPT_PATH)
    lk.add_argument("--frozen-run", required=True, help="recorded dev run_id to verify against")
    lk.add_argument("--llm-score-run", required=True, help="recorded statement score run for llm")
    lk.add_argument(
        "--baseline-score-run", required=True, help="recorded statement score run for encoder"
    )
    lk.add_argument("--cutoff", default=DEFAULT_CUTOFF.isoformat(), help="YYYY-MM-DD model cutoff")
    lk.add_argument("--mask-samples", type=int, default=100)
    lk.add_argument("--probe-per-group", type=int, default=25)
    lk.add_argument(
        "--no-encoder-control", action="store_true", help="skip encoder masking control"
    )
    lk.add_argument("--no-record", action="store_true", help="print only; do not record a run")
    lk.add_argument("--db", type=Path, default=Path("data/processed/cbce.duckdb"))
    lk.add_argument("--raw", type=Path, default=Path("data/raw"))
    st = commands.add_parser("site", help="export run-traceable JSON files for the static site")
    st.add_argument("--db", type=Path, default=Path("data/processed/cbce.duckdb"))
    st.add_argument("--out", type=Path, default=Path("site/data"))
    return parser


def _build_llm(
    conn: duckdb.DuckDBPyConnection, model: str | None, prompt_path: Path
) -> tuple[LLMScorer | None, dict[str, object] | None]:
    if not model:
        return None, None
    client = OllamaClient.connect(model)
    prompt = Prompt.load(prompt_path)
    llm_scorer = LLMScorer(client, prompt, CallCache(conn))
    llm_config: dict[str, object] = {
        "model": client.model,
        "model_version": client.model_version,
        "prompt_version": prompt.version,
        "prompt_sha256": prompt.sha256,
        "temperature": 0,
        "seed": 0,
        "think": False,
    }
    return llm_scorer, llm_config


def main(argv: Sequence[str] | None = None, *, fetch: Fetcher | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "reparse":
        conn = duckdb.connect(str(args.db))
        create_schema(conn)
        report = reparse(FedAdapter(), conn)
        print(
            f"documents={report.documents} reclassified={report.reclassified} "
            f"reidentified={report.reidentified}"
        )
        return 0
    if args.command == "eval-dev":
        conn = duckdb.connect(str(args.db))
        create_schema(conn)
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        llm_scorer, llm_config = _build_llm(conn, args.llm, args.prompt)
        try:
            metrics, run = eval_dev(
                conn,
                Path.cwd(),
                args.raw,
                real_predictions(
                    args.raw, args.cache, include_encoder=not args.no_encoder, llm=llm_scorer
                ),
                dev_config(include_encoder=not args.no_encoder, llm=llm_config),
                record=not args.no_record,
            )
        except DirtyTreeError as error:
            print(f"refused: {error}")
            return 2
        except ExcludedSentencesError as error:
            print(f"not recorded: {error}")
            return 3
        print(format_table(metrics, split="dev"))
        print(f"recorded as {run.run_id}" if run else "NOT RECORDED: not usable for any figure")
        return 0
    if args.command == "eval-test":
        conn = duckdb.connect(str(args.db))
        create_schema(conn)
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        llm_scorer, llm_config = _build_llm(conn, args.llm, args.prompt)
        try:
            metrics, run = eval_test(
                conn,
                Path.cwd(),
                args.raw,
                args.frozen_run,
                real_test_predictions(
                    args.raw, args.cache, include_encoder=not args.no_encoder, llm=llm_scorer
                ),
                eval_test_config(
                    args.frozen_run, include_encoder=not args.no_encoder, llm=llm_config
                ),
            )
        except (DirtyTreeError, FrozenRunError) as error:
            print(f"refused: {error}")
            return 2
        except ExcludedSentencesError as error:
            print(f"not recorded: {error}")
            return 3
        print(format_table(metrics, split="test"))
        print(f"recorded as {run.run_id} (frozen from {args.frozen_run})")
        return 0
    if args.command == "score":
        conn = duckdb.connect(str(args.db))
        create_schema(conn)
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        bank, doc_type = Bank(args.bank), DocType(args.doc_type)
        llm_scorer, llm_config = _build_llm(conn, args.llm, args.prompt)
        scorers = build_real_scorers(
            args.raw,
            args.cache,
            include_baselines=not args.no_baselines,
            include_encoder=not args.no_encoder,
            llm=llm_scorer,
        )
        config = score_run_config(
            bank,
            doc_type,
            include_baselines=not args.no_baselines,
            include_encoder=not args.no_encoder,
            llm=llm_config,
            frozen_run_id=args.frozen_run,
        )
        try:
            summary, run = score_corpus(
                conn,
                Path.cwd(),
                bank,
                doc_type,
                scorers,
                config,
                frozen_run_id=args.frozen_run,
                record=not args.no_record,
            )
        except (DirtyTreeError, FrozenRunError, ValueError) as error:
            print(f"refused: {error}")
            return 2
        print(
            f"documents={summary.documents} sentences={summary.sentences} "
            f"scorers={','.join(summary.scorers)} stance_rows={summary.stance_rows} "
            f"doc_rows={summary.doc_rows}"
        )
        if summary.excluded:
            for name, ids in summary.excluded.items():
                print(f"  excluded ({name}): {len(ids)}")
        print(f"recorded as {run.run_id}" if run else "NOT RECORDED: nothing written to tables")
        return 0
    if args.command == "fetch-yields":
        fetcher = fetch or rate_limited(http_fetch, args.interval)
        args.db.parent.mkdir(parents=True, exist_ok=True)
        conn = duckdb.connect(str(args.db))
        create_schema(conn)
        report = ingest_fred_yields(conn, args.raw, fetcher)
        events = build_events(conn, bank=Bank(args.bank), doc_type=DocType(args.doc_type))
        counts = " ".join(f"{k}={v}" for k, v in sorted(report.series_counts.items()))
        print(f"{counts} events={len(events)}")
        return 0
    if args.command == "eval-events":
        conn = duckdb.connect(str(args.db))
        create_schema(conn)
        try:
            metrics, run = run_event_study(
                conn,
                Path.cwd(),
                args.score_runs,
                bank=Bank(args.bank),
                doc_type=DocType(args.doc_type),
                record=not args.no_record,
            )
        except (DirtyTreeError, ValueError) as error:
            print(f"refused: {error}")
            return 2
        print(format_event_study_table(metrics))
        print(f"recorded as {run.run_id}" if run else "NOT RECORDED: not usable for any figure")
        return 0
    if args.command == "eval-leakage":
        from datetime import date

        conn = duckdb.connect(str(args.db))
        create_schema(conn)
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        client = OllamaClient.connect(args.llm)
        stance_prompt = Prompt.load(args.prompt)
        probe_prompt = Prompt.load(args.probe_prompt)
        enc_control = None
        if not args.no_encoder_control:
            dev = load_labelled(args.raw, "dev")
            enc_control = encoder.fit([s.text for s in dev], [s.stance for s in dev])
        try:
            metrics, run = run_leakage_suite(
                conn,
                Path.cwd(),
                args.raw,
                client,
                stance_prompt,
                probe_prompt,
                frozen_run_id=args.frozen_run,
                llm_score_run_id=args.llm_score_run,
                baseline_score_run_id=args.baseline_score_run,
                encoder_scorer=enc_control,
                cutoff=date.fromisoformat(args.cutoff),
                n_mask_samples=args.mask_samples,
                n_probe_per_group=args.probe_per_group,
                record=not args.no_record,
            )
        except (DirtyTreeError, FrozenRunError, ValueError) as error:
            print(f"refused: {error}")
            return 2
        print(format_leakage_report(metrics))
        print(f"recorded as {run.run_id}" if run else "NOT RECORDED: not usable for any figure")
        return 0
    if args.command == "site":
        conn = duckdb.connect(str(args.db), read_only=True)
        try:
            report = export_site_data(conn, args.out)
        except ValueError as error:
            print(f"refused: {error}")
            return 2
        print(
            f"exported {len(report.files)} files to {report.output_dir} "
            f"(statements={report.statements}, event_study={report.runs.event_study_run_id})"
        )
        return 0
    fetcher = fetch or rate_limited(http_fetch, args.interval)
    args.db.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(args.db))
    create_schema(conn)
    adapter = FedAdapter(first_year=args.first_year, last_year=args.last_year)
    report = ingest(adapter, fetcher, conn, args.raw, refetch=args.refetch, limit=args.limit)
    print(
        f"new={report.new} unchanged={report.unchanged} changed={report.changed} "
        f"skipped={report.skipped} failed={len(report.failures)}"
    )
    for url, error in report.failures:
        print(f"  FAILED {url}: {error}")
    if report.aborted:
        print("ABORTED: too many consecutive failures; check for blocking before retrying")
    return 1 if report.aborted else 0


if __name__ == "__main__":
    raise SystemExit(main())
