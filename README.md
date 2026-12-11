# Quantifying Political Polarization in the U.S. Congress Using LLMs

Master thesis project, Nova SBE — advisor: Yufei Shen. We measure how ideological
distance between Democrats and Republicans in U.S. congressional floor speeches
evolved from 2001 to 2025, using LLM-derived continuous scores validated against
DW-NOMINATE.

**Read [CLAUDE.md](CLAUDE.md) before writing code.** It holds the research
questions, the methodological decisions (and the ones still open), and the rules
this repo is organized around. This README only covers setup and layout.

## Setup

Needs **Python 3.11+**. Check with `python3 --version` before you start —
macOS ships 3.9, which is too old.

```bash
make setup                         # creates .venv, installs pinned versions
cp .env.example .env               # then fill in your API keys
```

Or by hand, if you'd rather not use make:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.lock.txt
```

**Always work inside the venv.** Installing into your base or conda
environment is how people end up with different versions of pandas and pyarrow
and results that don't reproduce. Every `make` target calls `.venv/bin/`
explicitly, so they work whether or not you activated first.

`.env` and `.venv/` are git-ignored. Never commit keys.

### Dependencies

Two files, on purpose:

- `requirements.txt` — the direct dependencies, with loose ranges. Says *what*
  the project needs. Edit this one.
- `requirements.lock.txt` — every package pinned to an exact version, generated
  from the above. Says what the team is actually *running*. Install from this.

Adding a dependency: add it to `requirements.txt`, run `make lock`, commit both.

### Everyday commands

```bash
make test        # pytest
make lint        # ruff + black --check
make format      # apply black, autofix ruff
make smoke       # Stanford build on the first 50k rows (needs raw data)
make stanford    # Stanford side           (needs raw data)
make govinfo-smoke  # govinfo build on the first 20k rows (needs raw data)
make govinfo     # govinfo side            (needs raw data)
make corpus      # merge both into data/processed/corpus.parquet
make crosswalk   # corpus members -> DW-NOMINATE ICPSR (after make corpus)
```

`make test` and `make lint` need no data and should pass on a fresh clone.

## Layout

```
code/
  src/          importable modules (production logic lives here)
    prompts/    prompt templates as files, so runs can log the exact text used
    config.py   all paths and shared constants — import, never hardcode
  scripts/      one-off pipeline / analysis scripts that call src/
  notebooks/    analysis notebooks 04 to 11 (see "Reproducing the results")
    data_collection/  Konsti's three dataset notebooks (Colab) that produce the
                      raw files: 01 Stanford, 02 govinfo, 03 checks
data/
  raw/          stanford/ govinfo/ dw_nominate/ — read-only, git-ignored
  processed/    merged corpus — git-ignored
results/
  plots/        figures (committed)
  metrics/      tables, evaluation summaries (committed)
  scores/       raw per-model LLM output (committed, decisions.md E8)
  labels/       raw per-call speech labels (committed, decisions.md E9)
docs/notes/     meeting notes, design decisions
```

Data stays out of git: share it via the team drive. The raw model output in
`results/scores/` and `results/labels/` is committed (docs/decisions.md E8, E9).

## Building the corpus

The corpus is built in three steps: each source separately, then the merge.
The raw files are not in the repo — download them from the team drive first:

- `congress_speeches_2001_2017.parquet` (~681 MB) into `data/raw/stanford/` —
  see [data/raw/stanford/README.md](data/raw/stanford/README.md)
- `congress_speeches_2016_present.jsonl` (~763 MB, the 2026-10-02 re-fetch)
  into `data/raw/govinfo/`, plus the congress-legislators JSON into
  `data/raw/congress_legislators/` — see
  [data/raw/govinfo/README.md](data/raw/govinfo/README.md). An older copy of
  the file has no `state` column and the build refuses it (it also lacks most
  Senate speeches — `docs/decisions.md` O8, D25)
- Voteview's `HSall_members.csv` (https://voteview.com/data, "Member
  Ideology") into `data/raw/dw_nominate/` — only for `make crosswalk`

```bash
make smoke       # Stanford, first 50k rows; seconds. Run this first.
make stanford    # -> data/processed/corpus_stanford.parquet (2001-01-03 .. 2016-09-09)
make govinfo     # -> data/processed/corpus_govinfo.parquet  (2016-09-12 .. 2025-12-19)
make corpus      # -> data/processed/corpus.parquet, both merged (580,007 rows)
make crosswalk   # -> data/processed/member_crosswalk.parquet (re-run after make corpus)
```

`make crosswalk` links every corpus member to their Voteview ICPSR for the
DW-NOMINATE validation, and lists who could not be matched in
`results/metrics/crosswalk_unmatched.csv`. How to join it onto the speeches:
the "Member crosswalk" section of `CLAUDE.md`.

Each step writes its stats to `results/metrics/` (`stanford_build_stats.json`,
`govinfo_build_stats.json`, `merged_build_stats.json`) — quote those files for
any row count that ends up in the thesis. The builds refuse to guess: a
`party == "I"` speech by a member outside `CAUCUS_PARTY` in
`code/src/config.py` stops the Stanford build with a message naming who to add,
and the merge stops on any seam overlap, repeated `speech_id` or stale input.

The data switches source on 2016-09-10, inside the 114th Congress. Every row
carries a `source` column. The figures do not draw the break
(docs/decisions.md A10); the text that goes with a time-series figure names it.

## Reproducing the results

Everything the thesis cites traces back to a committed file. The raw scoring and
labelling output is in git, so the analysis can be re-run without calling any
API. Scoring and labelling cost money and need a go-ahead each time
(docs/decisions.md E7), so re-run them only on purpose.

1. **Environment and corpus.** `make setup`, download the raw data (see
   "Building the corpus"), then `make stanford govinfo corpus crosswalk`.
2. **Scoring and labelling (done, outputs committed).** The runs on disk, by
   timestamp:

   | Run | What |
   |---|---|
   | `20260923T103556Z` | first pilot, 200 speeches, three models (S1) |
   | `20261003T100851Z` | S8 stage 1, 208 speeches, three models (P6) |
   | `20261003T110419Z` | S8 stage 2, 5,200 speeches, DeepSeek and GPT-4o (S15, S16) |
   | `20261017T182223Z` | speech-type and topic labels for the S8 and `d100k` speeches (L5 to L8) |
   | `20261018T122536Z` | `d100k`, 99,996 speeches, DeepSeek alone (S19) |

   The commands for each stage are in the docstrings of
   `code/scripts/pilot_run.py` and `code/scripts/label_run.py`, and in decisions
   S13, S19 and L5.
3. **Validation against DW-NOMINATE** (no API calls):
   `python code/scripts/validation_grid.py --run 20261018T122536Z --label-run 20261017T182223Z --compare-run 20261003T110419Z`
   gives the headline (A5; about ten minutes). `validate_scores.py` is the
   speech-level view. The label hand check is `make_label_check_sheet.py` and
   `evaluate_labels.py` (L4); the coded sheet stays in
   `data/processed/label_check/` because it holds speech text.
4. **Notebooks.** Run top to bottom, in this order. They read the committed
   scores and labels plus the processed corpus and the crosswalk:

   | Notebook | What it does |
   |---|---|
   | `04_score_analysis` | the S8 run (5,200 speeches): first results and the model comparison |
   | `05_d100k_analysis` | the `d100k` run: build comparison, speech types, first pass on the research questions |
   | `06_overview` | substantive speech, members over time, polarizing topics, age and tenure |
   | `07_team_findings` | the findings per research question on substantive speech |
   | `08_deep_dive` | chamber control, opposition within members, topics, turnover |
   | `09_deep_dive_extensions` | events, cohorts, dissent, keyword lists, topics, tone, laws |
   | `10_deep_dive_designs_and_votes` | designs, topics over time, roll-call votes |
   | `11_deep_dive_checks` | the extra checks and figures for the six main findings (A12) |

   Notebook 10 compares what it re-computes with the committed tables and
   figures and stops where they differ (decisions A9, "Reruns").
5. **Pilot and validation figures.** `plot_pilot_costs.py`,
   `plot_pilot_agreement.py`, `plot_pilot_agreement_table.py` and
   `plot_validation_threshold.py` redraw those figures from committed results.

**Extra inputs for notebooks 09 to 11.** These are git-ignored and not part of
`make corpus`. `deep_dive.py` points to a `data/raw/external/README.md` that
does not exist, so this list is the record:

- `data/raw/dw_nominate/HSall_rollcalls.csv` and `HSall_votes.csv`: Voteview,
  voteview.com/data, next to `HSall_members.csv` (downloaded 2026-11-03).
- `data/raw/external/countypres_2000-2024.csv`: MIT Election Lab county
  presidential returns 2000 to 2024 (Harvard Dataverse, doi:10.7910/DVN/VOQCHQ,
  V20).
- `data/raw/external/public_laws_by_congress.csv`: public laws per Congress from
  congress.gov (retrieved 2026-11-02), with the columns `congress_number`,
  `public_laws` and `complete`.

## Naming

- Files and folders: lowercase with underscores
- Notes and dated artifacts: `YYYY-MM-DD_short_topic.md`
- Plots: descriptive names (`party_position_by_year.png`)
- Run outputs: include model and date so runs stay distinguishable

## Working rules (short version)

- `data/raw/` is read-only. Scripts never write there.
- Pilot on 100–500 speeches before any full API run; log tokens and cost.
- Save raw per-model scores to `results/scores/` *before* aggregating.
- Name the 2016-09-10 source break (Stanford → govinfo) alongside every time-series
  figure; the figures do not draw it (docs/decisions.md A10).
- Format with `black`, lint with `ruff`.
