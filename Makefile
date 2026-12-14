.PHONY: setup test lint ingest reparse eval-dev eval-test score fetch-yields eval-events eval-leakage site

setup:
	uv sync

test:
	uv run pytest

lint:
	uv run ruff check . && uv run ruff format --check .

# Needs CBCE_CONTACT set. Example: make ingest ARGS="--first-year 2021 --limit 10"
ingest:
	uv run python -m cbce.cli ingest $(ARGS)

# Re-derive documents and sentences from data/raw. No network.
reparse:
	uv run python -m cbce.cli reparse

# Dev-split table for every baseline, recorded as a run. Refuses on a dirty git tree.
# Examples: make eval-dev    make eval-dev ARGS="--no-record --no-encoder"
eval-dev:
	uv run python -m cbce.cli eval-dev $(ARGS)

# One-shot held-out test-split table against a recorded frozen dev run. Refuses on a dirty tree.
# Example: make eval-test ARGS="--frozen-run run-... --llm qwen3:4b --prompt prompts/stance_v2.md"
eval-test:
	uv run python -m cbce.cli eval-test $(ARGS)

# Score ingested documents into stance_scores and doc_scores. Refuses on a dirty tree.
# Examples: make score    make score ARGS="--no-baselines --no-encoder --llm qwen3:4b --frozen-run run-..."
score:
	uv run python -m cbce.cli score $(ARGS)

# Fetch FRED DGS2/DGS10 daily yields and build FOMC event windows. Needs CBCE_CONTACT set.
fetch-yields:
	uv run python -m cbce.cli fetch-yields $(ARGS)

# FOMC yield event study (HC3 SE, permutation & placebo tests). Refuses on a dirty tree.
# Example: make eval-events ARGS="--score-run run-..."
eval-events:
	uv run python -m cbce.cli eval-events $(ARGS)

# Leakage diagnostics: pre/post cutoff split, masking ablation, memorisation probe.
eval-leakage:
	uv run python -m cbce.cli eval-leakage $(ARGS)

# Export run-traceable JSON data for the static site in site/data/.
site:
	uv run python -m cbce.cli site $(ARGS)
