# Quantifying Political Polarization in the U.S. Congress with Large Language Models

Code and results for the Nova SBE master's work project **"Quantifying Political
Polarization in the U.S. Congress with Large Language Models: Positions and Tone
in Floor Speeches under Changing Party Control, 2001 to 2025"**.

Authors: Inês Tavares de Azeredo, Karl Harfouche, Justus Jonas Nau, Nicolas
Oteri and Konstantin Titze (Master in Business Analytics, Nova School of
Business and Economics). Advisor: Yufei Shen.

A large language model scores every sampled floor speech for its political
position (-1 liberal to +1 conservative) and its tone (0 neutral to 1 hostile).
After procedural and ceremonial speeches are set aside, 71,121 substantive
speeches from 2001 to 2025 remain. The scores are checked against roll-call
based DW-NOMINATE positions and then used to follow the distance between the
parties, the policy areas behind it and what happens to members when their party
loses power. The thesis text is not part of this repository. This repository
holds everything needed to rebuild the corpus, re-run the analysis and trace
every number in the thesis to a file.

## Contents

- [Method at a glance](#method-at-a-glance)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Data](#data)
- [Building the corpus](#building-the-corpus)
- [Scoring and labelling runs](#scoring-and-labelling-runs)
- [Validation against DW-NOMINATE](#validation-against-dw-nominate)
- [Notebooks and figures](#notebooks-and-figures)
- [Key numbers](#key-numbers)
- [Limitations of the data and the code](#limitations-of-the-data-and-the-code)
- [Working rules and provenance](#working-rules-and-provenance)
- [Use of AI tools](#use-of-ai-tools)
- [License](#license)

## Method at a glance

```
Stanford speeches (2001-01-03 to 2016-09-09)  ─┐
                                               ├─> merged corpus ─> stratified sample ─> LLM scoring ─> analysis
govinfo speeches  (2016-09-10 to 2025-12-31)  ─┘   580,007 rows     99,996 speeches    ideology + tone
                                                        │                                    │
                                          member crosswalk to Voteview ICPSR     speech-type and topic labels
                                                        │                                    │
                                                        └──> validation against DW-NOMINATE <┘
```

1. **Corpus.** Two sources are cleaned separately and merged: the Gentzkow,
   Shapiro and Taddy Congressional Record dataset from Stanford (107th Congress
   to 2016-09-09) and speeches extracted from the Congressional Record through
   the govinfo.gov API (2016-09-10 to 2025). Delegates are dropped, independents
   are assigned to the party they caucus with and speeches under 50 words are
   removed. govinfo speeches are also cut to the member's own words. The result
   is one corpus of 580,007 speeches from the 107th to the 119th Congress with a
   `source` column.
2. **Sample.** A stratified sample with the same number of speeches in every
   cell of party, Congress and chamber (13 Congresses x 2 parties x 2 chambers =
   52 cells, 1,923 speeches each, 99,996 in total), drawn with seed 42. Only the
   sample is scored.
3. **Scoring.** One zero-shot call per speech returns an ideology score and a
   tone score, using the prompt in `code/src/prompts/score_speech.txt`. The main
   run uses DeepSeek-V4.1-Flash in thinking mode alone. GPT-4o and Claude
   Sonnet 4.6 were used in the pilots and in the 5,200-speech model comparison.
   A score outside its allowed range counts as a failed call and is never
   clipped. The raw output of every call is saved before anything is aggregated.
4. **Labels.** A second, separate call with a closed codebook assigns each
   speech a type (procedural, ceremonial, bill introduction, constituent or
   local, policy debate, other) and, for policy debates, one of 11 topics. The
   labels only filter and describe speeches. They never change a score.
5. **Validation.** Member-level mean scores per Congress are compared with the
   Nokken-Poole DW-NOMINATE scores from Voteview.
6. **Analysis.** Notebooks 04 to 11 produce the figures and tables behind the
   results chapter.

## Repository layout

```
code/
  src/            importable modules (production logic)
    prompts/      scoring and labelling prompt templates, logged verbatim with every run
    config.py     all paths and shared constants (import, never hardcode)
    corpus.py     Stanford build          govinfo.py    govinfo build
    merge.py      merge of both sources   crosswalk.py  corpus members -> Voteview ICPSR
    scoring.py    model calls, sampling, cost       runs.py      run manifests and resume
    labeling.py   speech-type and topic labels      label_eval.py  hand-check evaluation
    validation.py, validation_design.py   DW-NOMINATE validation
    analysis.py, deep_dive.py, deep_dive_plots.py, plots.py   analysis helpers
  scripts/        command-line entry points that call src/
  tests/          pytest suite (550 tests, no data and no API calls needed)
  notebooks/      analysis notebooks 04 to 11
    data_collection/   Colab notebooks that produce the raw files:
                       01 Stanford, 02 govinfo, 03 validation of the raw data
data/             git-ignored (about 3 GB when fully built)
  raw/            stanford/  govinfo/  congress_legislators/  dw_nominate/  external/
  processed/      corpus.parquet and the other build outputs
results/          committed
  scores/         raw per-call LLM scores, one file per model and run
  labels/         raw per-call speech labels
  metrics/        tables, summaries and build statistics (CSV and JSON)
  plots/          figures (PNG)
Makefile          setup, test, lint, build and clean targets
requirements.txt  direct dependencies        requirements.lock.txt  exact pinned versions
.env.example      template for the API keys
```

The raw model output in `results/scores/` and `results/labels/` is committed on
purpose. It lets the analysis be re-run without paying for a single API call.

## Setup

Needs **Python 3.11 or newer**. Check with `python3 --version` first, because
macOS ships an older version.

```bash
make setup                         # creates .venv, installs the pinned versions
cp .env.example .env               # then add your API keys (only needed for new LLM calls)
```

Without make:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.lock.txt
```

Work inside the virtual environment. A different pandas or pyarrow version is
the usual reason results stop reproducing. The `make` targets call `.venv/bin/`
directly, so they work with or without activating it. `.env` and `.venv/` are
git-ignored and keys must never be committed.

`requirements.txt` lists the direct dependencies with loose ranges.
`requirements.lock.txt` pins every package to the exact version the results were
produced with. Install from the lock file. To add a dependency, put it in
`requirements.txt`, run `make lock` and commit both files.

```bash
make test           # pytest, needs no data
make lint           # ruff and black --check
make format         # apply black, autofix ruff
make smoke          # Stanford build on the first 50,000 rows (needs raw data)
make stanford       # Stanford corpus
make govinfo-smoke  # govinfo build on the first 20,000 rows
make govinfo        # govinfo corpus
make corpus         # merge into data/processed/corpus.parquet
make crosswalk      # corpus members -> Voteview ICPSR (run after make corpus)
make clean          # remove .venv and caches (data and results stay)
```

`make test` and `make lint` pass on a fresh clone without any data.

## Data

The raw data is not in the repository. Create the folders below and put the
files in them. The two Colab notebooks in `code/notebooks/data_collection/`
(`01_stanford_dataset`, `02_govinfo_dataset`) produce the Stanford and govinfo
files from the public sources, and `03_validation` checks them.

### Stanford speeches (2001 to 2016-09-09)

File: `data/raw/stanford/congress_speeches_2001_2017.parquet` (about 681 MB).
It comes from the Gentzkow, Shapiro and Taddy Congressional Record dataset
(`hein-daily`, sessions 107 to 114), read as latin-1 and saved as parquet.

- The data ends on **2016-09-09**, earlier than the end date in Stanford's own
  documentation. The build treats 2016-09-09 as the last Stanford day.
- 823,341 rows with 20 columns and no duplicate `speech_id`. ICPSR identifiers
  are present for 97.7 percent of rows.
- The build uses the clean column variants (`last_name`, `state_map`,
  `chamber_map`, `speakerid`) and not the raw `speaker`, `state` and
  `first_name`. Members are identified by `speakerid`.
- Party codes are D, R and I. Two extra codes (A and P) belong to the same
  non-voting delegate and are dropped with the other delegates. The only
  Stanford party label corrected by hand is Rep. Crenshaw (coded I upstream,
  R in the corpus).
- Speeches under 50 words are dropped (390,952 of 823,341 rows, 47.5 percent).
  Text cleaning is whitespace normalization only.
- Speeches whose speaker could not be matched were dropped by the upstream
  build. How many is not recorded.

### govinfo speeches (2016-09-10 to 2025)

File: `data/raw/govinfo/congress_speeches_2016_present.jsonl` (about 763 MB,
the 2026-10-02 re-fetch), produced by `02_govinfo_dataset.ipynb` through the
official govinfo.gov API (API key in `GOVINFO_API_KEY`). Plus the
`congress-legislators` data (github.com/unitedstates/congress-legislators) in
`data/raw/congress_legislators/`.

| Column | Meaning |
|---|---|
| `date` | YYYY-MM-DD |
| `speaker` | last name, or full name where needed to tell members apart |
| `state` | state named next to the speaker in the Record ("Mr. SMITH of Texas"), or null |
| `chamber` | HOUSE or SENATE |
| `speech` | speech text |

- Speakers are found with the Record's "Mr./Ms./Mrs. NAME." pattern and then
  re-resolved against `congress-legislators` by date, name and state. The
  Record's state must agree with the resolved member, and the written `chamber`
  is the member's chamber and not the Record section's.
- Text is cut at the first presiding-officer turn, at fixed narration phrases
  and at long separator rules, so each speech holds the member's own words.
  Page markers, HTML residue and time stamps are removed before the 50-word
  filter.
- "Extensions of Remarks" are excluded, as in the Stanford data.
- The fetch follows the API's pagination to the end. An earlier fetch that read
  only the first page of each day lost most Senate speeches. The build refuses
  files without the `state` column because they come from that earlier fetch.

### Voteview and the other inputs

- `data/raw/dw_nominate/HSall_members.csv`: Voteview member ideology
  (voteview.com/data), needed for the crosswalk and the validation.
- Notebooks 09 to 11 need more files. These are not part of `make corpus`:
  - `data/raw/dw_nominate/HSall_rollcalls.csv` and `HSall_votes.csv`: Voteview
    (downloaded 2026-11-03).
  - `data/raw/external/countypres_2000-2024.csv`: MIT Election Lab, county
    presidential returns 2000 to 2024 (Harvard Dataverse,
    doi:10.7910/DVN/VOQCHQ, V20).
  - `data/raw/external/public_laws_by_congress.csv`: public laws per Congress
    from congress.gov (retrieved 2026-11-02), with the columns
    `congress_number`, `public_laws` and `complete`.

`data/raw/` is read-only by convention: no script writes there.

### Merged corpus schema

`data/processed/corpus.parquet` has these columns: `speech_id`, `date`,
`member_id`, `party` (D or R after independents are assigned to the party they
caucus with), `party_original`, `chamber` (H or S), `congress_number`, `text`,
`source` (`stanford` or `govinfo`), `last_name`, `state`, `word_count` and
`icpsr` (filled for most govinfo rows, null for all Stanford rows). The DW-NOMINATE
scores are not in the corpus. They live in the separate crosswalk table.

## Building the corpus

```bash
make smoke       # Stanford on the first 50,000 rows, takes seconds. Run this first.
make stanford    # -> data/processed/corpus_stanford.parquet  (2001-01-03 to 2016-09-09)
make govinfo     # -> data/processed/corpus_govinfo.parquet   (2016-09-12 to 2025-12-19)
make corpus      # -> data/processed/corpus.parquet, both merged (580,007 rows)
make crosswalk   # -> data/processed/member_crosswalk.parquet (re-run after make corpus)
```

Each step writes its statistics to `results/metrics/` (`stanford_build_stats.json`,
`govinfo_build_stats.json`, `merged_build_stats.json`, including the SHA-256 of
the raw input). Quote those files for any row count. The builds refuse to guess:
a `party == "I"` speech by a member outside `CAUCUS_PARTY` in `code/src/config.py`
stops the Stanford build with a message naming who to add, and the merge stops
on a seam overlap, a repeated `speech_id` or a stale input. A `--limit` run never
writes to the corpus path.

`make crosswalk` links every corpus member to a Voteview ICPSR number and lists
members it could not match in `results/metrics/crosswalk_unmatched.csv`. The
crosswalk has one row per `source`, `member_id`, `congress_number`, `chamber` and
`party_original`, and carries the Voteview ICPSR with the `nominate_dim1` and
`nokken_poole_dim1` scores. Join it to the speeches on those five columns.

The data switches source on **2016-09-10**, inside the 114th Congress. The
first govinfo day in the corpus is 2016-09-12. The figures do not draw the
break, so the text next to every time-series figure names it.

## Scoring and labelling runs

Re-running the analysis needs no API calls. New scoring or labelling runs cost
money and need a human decision each time. The runs on disk, by timestamp:

| Run | What |
|---|---|
| `20260923T103556Z` | first pilot, 200 speeches, DeepSeek, GPT-4o and Claude Sonnet 4.6 |
| `20261003T100851Z` | model comparison stage 1, 208 speeches, three models |
| `20261003T110419Z` | model comparison stage 2, 5,200 speeches, DeepSeek and GPT-4o |
| `20261017T182223Z` | speech-type and topic labels for the compared and `d100k` speeches |
| `20261018T122536Z` | **main run** `d100k`, 99,996 speeches, DeepSeek-V4.1-Flash alone |

Every run has a manifest (`results/scores/*_manifest_*.json`) that stores the corpus hash, the prompt text, the model settings, the seed and the
strata. `deepseek-flash` is not a dated model snapshot, so every call also logs
the model that answered and the run stops if another build answers under the
same name.

The commands for each stage are in the docstrings of `code/scripts/pilot_run.py`
(scoring) and `code/scripts/label_run.py` (labels). Both scripts print a cost
estimate first and need the API keys from `.env`.

## Validation against DW-NOMINATE

```bash
python code/scripts/validation_grid.py --run 20261018T122536Z \
    --label-run 20261017T182223Z --compare-run 20261003T110419Z
```

The headline compares a member's mean ideology score in a Congress (at least 10
substantive speeches) with the Nokken-Poole first-dimension score for the same
member and Congress, **within** each party, chamber and Congress. It takes about
ten minutes and needs no API calls. `validate_scores.py` gives the speech-level
view. The hand check of the speech labels is `make_label_check_sheet.py` and
`evaluate_labels.py`. The coded check sheet stays in
`data/processed/label_check/` because it contains speech text.

## Notebooks and figures

Run the notebooks top to bottom and in this order. They read the committed
scores and labels, the processed corpus and the crosswalk.

| Notebook | What it does |
|---|---|
| `04_score_analysis` | the 5,200-speech comparison run: first results and the model comparison |
| `05_d100k_analysis` | the main run: build comparison, speech types, first pass on the research questions |
| `06_overview` | substantive speech, members over time, polarizing topics, age and tenure |
| `07_team_findings` | the findings for each research question on substantive speech |
| `08_deep_dive` | chamber control, opposition within members, topics, turnover |
| `09_deep_dive_extensions` | events, cohorts, dissent, word lists, topics, tone, laws |
| `10_deep_dive_designs_and_votes` | designs, topics over time, roll-call votes |
| `11_deep_dive_checks` | extra checks and figures for the six main findings |

Notebooks 09 to 11 need the extra inputs listed under "Voteview and the other
inputs". Notebook 10 compares what it recomputes with the committed tables and
figures and stops where they differ. Do not re-run notebooks on a whim: they
overwrite the committed outputs in `results/`. Notebooks 04 to 08 make no API
calls and reproduce the committed tables up to floating-point noise (differences
below 1e-9) and the committed figures up to font rendering.

`plot_pilot_costs.py`, `plot_pilot_agreement.py`, `plot_pilot_agreement_table.py`
and `plot_validation_threshold.py` redraw the pilot and validation figures from
committed results.

## Key numbers

All of these can be read from committed files.

| Quantity | Value | File |
|---|---|---|
| Merged corpus | 580,007 speeches (426,718 Stanford, 153,289 govinfo), 2001-01-03 to 2025-12-19 | `results/metrics/merged_build_stats.json` |
| Main run sample | 99,996 speeches (52 cells x 1,923), 99,993 scored, 3 failed | `results/metrics/d100k_summary_20261018T122536Z.json` |
| Scoring cost of the main run | $72.94 | same file |
| Substantive speeches | 71,121 of the 99,993 scored (procedural, ceremonial and 29 unlabelled speeches removed) | notebooks 05 and 06, `results/metrics/overview_*.csv` |
| Validation headline | Pearson r = 0.54 (95% CI 0.48 to 0.59) within party, chamber and Congress, 52,458 speeches | `results/metrics/validation_design_20261018T122536Z.json` |

In the speech-type labels (`results/labels/`) policy debates make up 67.2 percent
of the main sample, procedural speeches 14.8 percent, ceremonial speeches 14.1
percent and bill introductions 3.7 percent.

## Limitations of the data and the code

- **One model for the main run.** The 99,996 speeches were scored by DeepSeek
  alone. The cross-provider check (DeepSeek against GPT-4o) was done on 5,200
  speeches and is not carried to the full run.
- **Position and tone come from one call** and move together. The thesis
  discusses what this does to the findings.
- **Sources differ at the break.** The govinfo extraction loses some late-day
  Senate statements compared with the Stanford data, which is one reason the
  speech-type labels are used as filters.
- **Party and ICPSR gaps.** A speaker whose surname is shared by several
  members serving at the same time gets no party and no ICPSR unless the text or
  the state settles it. Non-voting delegates never have an ICPSR. Rare mid-term
  party switches are only partly captured, because `congress-legislators`
  records party per term.
- **Trailing markup.** A small number of govinfo speeches end in leftover HTML
  tags from a document boundary.
- **The last year is partial.** The 119th Congress covers 2025 only.
- **Upstream drops.** The Stanford build dropped speeches without a matched
  speaker before this project received the data, and the number is not recorded.

## Working rules and provenance

- `data/raw/` is read-only. Scripts never write there.
- Raw per-call scores go to `results/scores/` before any aggregation.
- No external API call is made without a human go-ahead.
- Files and folders use lowercase with underscores. Run outputs carry model and
  date so runs stay distinguishable.
- Format with `black`, lint with `ruff`. `make lint` must pass.

During the project the authors kept a decision log (`docs/decisions.md`), project
notes (`docs/notes/`) and a working guide (`CLAUDE.md`). They are not part of this
final tree, and the code comments describe what the code does without citing
them. A few output strings and notebook labels still use the log's entry codes;
"S8" is the 5,200-speech comparison run of notebook 04. The log is still in the
git history, for example:

```bash
git show d6aecaa:docs/decisions.md
git show d6aecaa:CLAUDE.md
git ls-tree -r --name-only d6aecaa docs/notes
```

## Use of AI tools

The language models that score and label the speeches are part of the method.
Beyond that, the authors used Claude (including Claude Code) and ChatGPT as
programming and writing assistants between September and December 2026. Most of
the code in this repository was written by these tools following the authors'
instructions and reviewed by the authors for what each step does and whether its
output makes sense. Appendix E of the thesis describes this in full.

## License

MIT, see `LICENSE`.
