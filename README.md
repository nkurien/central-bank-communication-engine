# cbce: Central Bank Communication Engine

Turns Federal Reserve text into hawkish / neutral / dovish stance scores, release-to-release
redlines, and an honest event study asking whether statement wording explains same-day moves in
US Treasury yields.

The project is judged on method, not on a trading edge. A well-evidenced null result is a
valid outcome, and nothing here is investment advice.

**Status:** v1 (Federal Reserve statements, 1999–2026) is complete end-to-end: archive ingest,
five baselines plus a cached local LLM extractor (`qwen3:4b`, `stance_v2`), held-out test-split
evaluation, 228 scored FOMC statements with sentence/word redlines, a FRED daily yield event
study, three leakage diagnostics, and a static research site in [`site/`](site/index.html).

## Key findings

### 1. Held-out sentence classification (`run-20261213T223115Z-dba4eb0`)

Frozen whole-year test split (`1998, 2002, 2006, 2010, 2014, 2018, 2022`; `n = 563`, 7
year-clusters), macro-F1 with 95% year-clustered bootstrap intervals. Prompt `stance_v2` was
tuned on DEV only (`run-20261102T193544Z-3d84393`) and read once on test.

| Scorer | DEV Macro-F1 (n=1,917) | TEST Macro-F1 (n=563) | TEST 95% CI |
| --- | ---: | ---: | --- |
| Fine-tuned DistilRoBERTa (`encoder`) | 0.592 *(5-fold CV)* | **0.620** | 0.582 to 0.660 |
| Local LLM (`qwen3:4b`, `stance_v2`) | 0.621 *(tuned on DEV)* | **0.588** | 0.548 to 0.615 |
| Hand-written word list (`hand_list_v1`) | 0.475 | **0.510** | 0.478 to 0.540 |
| FinBERT (`ProsusAI/finbert`, inference only) | 0.486 | **0.483** | 0.413 to 0.530 |
| Loughran–McDonald tone (`lm_tone`) | 0.407 | **0.412** | 0.376 to 0.436 |
| Majority class | 0.219 | **0.225** | 0.215 to 0.234 |

On held-out years, `encoder` and `llm` are statistically tied (`encoder - llm = +0.032 [-0.010, +0.087]`),
and both decisively beat FinBERT and both dictionaries (`llm - hand_list_v1 = +0.078 [+0.023, +0.123]`).
Prompt `stance_v2`’s small edge on DEV did not carry over to test — showing why whole-year holdouts matter.

### 2. Yield event study (`run-20261214T005455Z-41d9679`)

OLS regression of same-day Treasury yield changes (bps, FRED `DGS2` and `DGS10`) on
meeting-to-meeting unweighted net stance diffs across 227 FOMC statements (1999–2026), with
HC3 robust standard errors, 5,000-draw permutation tests, and pre-release / non-FOMC placebos:

- **Primary full-sample result (1999–2026): clean null on 2-year yields (`DGS2`).** All five
  scorers have positive point estimates, but every 95% HC3 interval includes zero (`llm`:
  `+2.45 bps [-3.17, +8.08]`, `p(perm) = 0.221`, `R² = 0.007`; `encoder`: `+1.91 bps [-1.95, +5.77]`,
  `p(perm) = 0.336`). All pre-release placebos are null (`p > 0.07`).
- **Exploratory 2016–2026 sub-period (`n = 89`):** `llm` shows `+15.03 bps [+3.64, +26.42]`
  (`p(perm) = 0.011`) on `DGS2` and `+9.29 bps` (`p = 0.043`) on `DGS10` (vs. pre-2016 `+0.79 bps`,
  `p = 0.700`). `encoder` and `hand_list_v1` also rise post-2016 (`+9.08` / `+9.56 bps`, both null).
  We report this strictly as an exploratory subgroup observation, not a primary finding.

### 3. Leakage diagnostics (`run-20261214T010851Z-eaba933`)

Testing whether `qwen3:4b` (released April 2025) relied on historical memorisation:

- **Pre vs. post cutoff (`2025-05-01`):** Agreement between `llm` and the 2019-pretrained
  `encoder` holds steady post-cutoff (`59.6%`, `κ = 0.402` on `n = 2,736` pre-cutoff vs.
  `61.2%`, `κ = 0.416` on `n = 152` strictly post-cutoff sentences).
- **Date/entity/rate masking ablation (`n = 100`):** Stripping dates, years, named shocks, and
  numeric rate ranges leaves `93.0%` of `llm` labels unchanged (`κ = 0.868`, flip `7.0%`), more
  stable than the 2019-pretrained `encoder` control (`81.0%`, `κ = 0.699`).
- **Next-8-word memorisation probe (`n = 25` per group):** `0%` verbatim first-4-word matches
  across all groups; pre-cutoff statements and Trillion Dollar Words show no excess token overlap
  above genuinely novel post-cutoff statements.

## Pipeline

```
discover -> fetch -> parse -> segment -> register -> score -> diff -> evaluate -> site
```

| Stage | Where | Notes |
| --- | --- | --- |
| Sources | `src/cbce/sources/` | Bank adapter interface (`FedAdapter`, 1999–2026 statements). |
| Parse | `src/cbce/parse/` | Rule-based sentence splitter with versioned IDs. |
| Store | `src/cbce/store/` | Immutable content-addressed raw files, DuckDB tables, `runs` ledger. |
| Score | `src/cbce/scoring/` | Shared scorer interface: dictionaries, FinBERT, DistilRoBERTa, cached `LLMClient`. |
| Diff | `src/cbce/diff/` | Deterministic document stance aggregation and sentence/word-level redlines. |
| Market | `src/cbce/market/` | Public FRED `DGS2`/`DGS10` ingest, point-in-time event windows, HC3 OLS & placebos. |
| Evaluate | `src/cbce/eval/` | Whole-year splits, year-clustered bootstrap, held-out test runner, leakage suite. |
| Site | `src/cbce/site/` & `site/` | Run-traceable JSON export and static editorial site (zero tracking). |

## Getting started

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```sh
make setup      # create the environment
make test       # offline test suite (408+ tests)
make lint       # ruff check & format
make site       # export site/data/*.json from DuckDB
python3 -m http.server -d site 8000   # preview the static site locally
```

Fetching live pages from `federalreserve.gov` or FRED identifies the caller in the User-Agent:

```sh
export CBCE_CONTACT="you@example.com"
make ingest ARGS="--first-year 2021 --limit 10"
make fetch-yields
make score
make eval-events ARGS="--score-run <run_id>"
```

## Known limits

- Daily yields only: statement, press conference, and morning macro releases blur together.
- No fed funds futures (paid), so β partly absorbs what the market had already priced.
- Labelled sentences come from minutes, press conferences, and speeches (zero post-meeting
  statements) and were sampled after a keyword filter.
- About eight meetings a year means a small sample and wide confidence intervals.
- `qwen3:4b` (`stance_v2`) over-calls hawkish on isolated sentences (test precision 0.49, recall 0.61).

## Data and licences

- **Trillion Dollar Words** (Shah, Paturi & Chava, ACL 2023): CC BY-NC 4.0. Used for non-commercial
  evaluation only, with attribution; never redistributed in the repo or static site.
- **Loughran–McDonald master dictionary:** free for academic research, not redistributed here.
- **FinBERT** (`ProsusAI/finbert`, CC BY-NC-SA 4.0): inference only, pinned revision.
- **DistilRoBERTa** (`distilbert/distilroberta-base`, Apache-2.0): pinned revision.
- **Qwen3-4B** (Apache-2.0): local Ollama weights, pinned by digest.
- **Federal Reserve statements** (`federalreserve.gov`) and **FRED H.15 Treasury yields** (`DGS2`, `DGS10`): public data.

Because of the non-commercial terms above, the published site must never be monetised.
