# CLAUDE.md — Master Thesis: Quantifying Political Polarization Using LLMs

This file is the primary reference for any coding agent working in this repository.
Read it fully before writing any code, making decisions, or suggesting architecture changes.

---

## Project Overview

**Thesis title:** Quantifying Political Polarization in the U.S. Congress Using LLMs
**Institution:** Nova School of Business and Economics (Nova SBE), Lisbon
**Advisor:** Yufei Shen (Assistant Professor, OTI Management)
**Timeline:** September 8 – December 8, 2026
**GitHub:** https://github.com/nason31/work_thesis_2026
**Team:** 4–5 students; same grade for all; each person covers a specific analytical component

**Core goal:** Use LLMs to quantitatively measure how political polarization among U.S. Congress members has evolved from 2001 to 2025, based on floor speeches.

---

## Research Questions

Focus tightly. Yufei's explicit instruction: include findings only if they **add to or complement the main story**. No kitchen-sink approach.

### Primary (must answer)
1. How has ideological distance between Democrats and Republicans changed from 2001 to 2025?
2. **Which party actually moved?** Plot each party's position over time separately — this was Yufei's strongest emphasis in Meeting 1.

### Secondary (include only if they fit the narrative)
3. Does the trend differ across presidential terms?
4. Are there noticeable changes around election periods?
5. Has emotional tone become more hostile over time — and does it track ideology or move independently?
6. *(Stretch/RQ5)* Does the pattern in floor speeches also appear in official public communications (press releases, statements)?

---

## Data Sources

> Status marks: **[verified]** = confirmed against the actual dataset and
> documented in `docs/notes/`. **[assumed]** = planning estimate, not yet
> checked against data. Do not treat an [assumed] value as a fact in code or
> in the thesis — verify it first, then update this file and drop the mark.

### Jan 2001 – Sep 2016: Stanford Dataset (Gentzkow, Shapiro & Taddy)

Built by Konsti ([`data/raw/stanford/README.md`](data/raw/stanford/README.md)).
Its coverage dates are correct, but **its column table documents the
OCR-damaged `speaker`/`state`/`first_name` fields** — use the clean ones listed
below, from
[`docs/notes/2026-09-21_stanford_data_reality.md`](docs/notes/2026-09-21_stanford_data_reality.md),
which was measured against the file rather than the build recipe.

- **PROVISIONAL DATASET.** This parquet is a starting point for building the
  code, not the final corpus — it may be rebuilt or replaced. Every measured
  figure below is tied to the specific file recorded as `source_sha256` in
  `results/metrics/stanford_build_stats.json`. **When the dataset is replaced,
  re-run `make smoke`, then `make stanford`, then `make corpus` (the merge), and
  re-check this section against the new stats file.** The build is designed to fail loudly rather than drift: an
  unrecognized independent, an unexpected party code or a missing column all
  stop it with a message naming the problem.
- **Coverage:** 107th–114th Congress, **January 3, 2001 – September 9, 2016**.
  **[verified 2026-09-21]** against all 823,341 raw rows — see
  [`docs/notes/2026-09-21_stanford_data_reality.md`](docs/notes/2026-09-21_stanford_data_reality.md).
  This corrects an earlier claim that coverage ran to January 3, 2017: it does
  not. The 114th Congress ran to January 3, 2017, but the data stops nearly
  four months early, so the 114th is **incomplete** in this corpus.
- **The break is NOT a clean Congress boundary.** Settled (D15): govinfo starts
  2016-09-10, so the 114th Congress is built from both sources and the seam has
  no gap and no overlap.
- **Source:** `hein-daily.zip` from data.stanford.edu/congress_text, sessions
  107–114, speech text + metadata + speaker map merged per session on `speech_id`
- **Form:** one parquet file, ~650 MB, one row per speech. Not in the repo —
  stored on the team drive (link in the note above). `data/raw/stanford/` is
  where it goes locally.

**Actual columns:** the file has **20**, not the 12 once listed here. Critically,
it carries both a dirty and a clean version of the speaker fields, and the
previously documented ones were the dirty version. **Use the clean ones.**

| Need | Do NOT use | Use | Why |
|---|---|---|---|
| member name | `speaker` | `last_name` | `speaker` has an honorific + OCR damage on **99.7%** of rows (`Mr. JEFFORDS`, `LR. JEFFORDS`, `Mr.. JEFFORDS`) |
| state | `state` | `state_map` | `state` is the literal string `"Unknown"` on many rows |
| chamber | `chamber` | `chamber_map` | `chamber` has 97 nulls |
| first name | `first_name` | — | `"Unknown"` on **97.2%** of rows; carries no information, not retained |

**Identify members by `speakerid`, not by name.** Even `last_name` has spelling
variants on **30.6%** of speakerids (`JEFFORD`/`JEFFORDS`,
`LIEBERMAN`/`LIEDERMAN`/`LISBERMAN`). `speakerid` is exact and `state_map` is
consistent within every speakerid (0 exceptions). Note `speakerid` encodes the
congress in its first three digits, so it is unique per member **per congress**,
not per member.

Other dtype and value facts, all **[verified 2026-09-21]**:

- `word_count` and `date` are **strings**, not integers
- `party` has **five** values — `D`, `R`, `I`, plus `A` (17 rows) and `P` (37
  rows), both belonging solely to Acevedo-Vilá, Resident Commissioner of PR
- `speech_id` is genuinely unique — 0 duplicates across 823,341 rows
- the source `word_count` matches a recomputed token count on 100% of retained
  rows, so it can be trusted for filtering

**Other facts:**

- **Known filter:** speeches with no matched speaker were dropped during the
  build (mostly procedural entries, e.g. the Clerk reading a bill title).
  **[assumed]** how many — the drop count is not yet recorded. Quantify it
  ("X of Y rows, Z%") before the methodology chapter is written.
- **Build recipe:** Konsti's
  [`code/notebooks/data_collection/01_stanford_dataset.ipynb`](code/notebooks/data_collection/01_stanford_dataset.ipynb)
  (Colab, committed 2026-10-02) downloads `hein-daily.zip`, merges each
  session and keeps rows with a `speakerid`. It prints counts only *after* that
  drop, and its CSV reads use `on_bad_lines="skip"`, which discards malformed
  lines uncounted — so the drop count above is still unrecorded (O4).
- Note: Yufei said we **can drop this** if our govinfo pipeline produces sufficient coverage

### Sep 2016 – 2025: govinfo.gov (Konsti's pipeline)

**[verified 2026-09-27; re-fetched file verified 2026-10-03]** — see
[`docs/notes/2026-09-27_govinfo_data_reality.md`](docs/notes/2026-09-27_govinfo_data_reality.md)
and D25 / O8 in `docs/decisions.md`.

- **Raw file:** `data/raw/govinfo/congress_speeches_2016_present.jsonl` (team
  drive), built by Konsti's
  [`code/notebooks/data_collection/02_govinfo_dataset.ipynb`](code/notebooks/data_collection/02_govinfo_dataset.ipynb)
  (Colab; needs an api.govinfo.gov key, so it is not run here). The current
  file is the **2026-10-02 re-fetch**: 276,513 rows, 2016-09-12 → 2026-09-30,
  7 columns: `date`, `speaker` (surname), `party`, `icpsr`, **`state`** (full
  name as the Record writes it beside the speaker, null on ~85% of rows),
  `chamber`, `speech`. The build refuses a file without `state` — the older
  file had the Senate fetch cap (O8).
- **Seam settled (D15):** the file starts 2016-09-12, Stanford ends 2016-09-09 —
  no gap, no overlap. The build keeps 2016-09-10 → 2025-12-31 and drops 2026.
- **Do not trust the file's `party`/`icpsr`, and do not use its text raw.** The
  upstream parser ignored chamber in its party lookup, used end-of-term party
  labels, and glued presiding-officer turns, narration, bill texts and HTML onto
  speeches. `code/src/govinfo.py` repairs all of that (D16, D17): speakers are
  re-resolved against `data/raw/congress_legislators/` (unitedstates/
  congress-legislators JSON) by chamber and date, and text is cut to the
  member's own words. Build with `make govinfo` →
  `data/processed/corpus_govinfo.parquet`, stats in
  `results/metrics/govinfo_build_stats.json`.
- **`member_id` is the bioguide id** on this side (Stanford uses `speakerid`),
  plus an extra `icpsr` column from congress-legislators, missing for many
  members first elected 2021+. **It is not the DW-NOMINATE join key:** it holds
  a party switcher's original number, while Voteview gives them a new one
  (D21). Join through the member crosswalk — see External Validation.
- **`chamber` is the member's chamber**, not the Record section the speech
  appears in: House impeachment managers at the 2020/2021 Senate trials are `H`
  (478 speeches, D20).
- **The state settles namesakes (D25, closes O7):** when the Record names a
  recognized state, the member must be from it. 23,606 speeches that surname,
  chamber and date left ambiguous are resolved this way; 47 stay ambiguous, and
  5 are dropped because no name match is from the named state (4 of them Record
  items naming a House member, which surname and chamber alone gave to a
  senator). The old House Republican under-representation is gone (R share
  48.8% → 50.9%).
- **Discontinuity, measured (O8, still open):** the re-fetch removed the
  100-granule fetch cap that cut the Senate. Against Stanford 2011–15, govinfo
  2017–25 now has **−20% House and −38% Senate** speeches per year (was −32% /
  −71%); the Senate share is 25–37% a year against Stanford's 34–38%. Address
  it in the methodology; it is not a political trend. Part of the remaining
  Senate gap comes from our own text cut (D17) leaving short exchanges under 50
  words, and that is not yet compared with how Stanford splits speakers. Until
  it is, **do not pool chambers in a trend**: plot or stratify them separately.
- **Merged (D19)** with the Stanford side into `data/processed/corpus.parquet`
  by `make corpus` — see Processed / Combined below.

### Processed / Combined

- Path: `data/processed/`
- Final merged corpus: one row per speech, with columns: `speech_id`, `date`,
  `member_id`, `party`, `chamber`, `congress_number`, `text`, `source`
- **Plus four retained columns** — `last_name`, `state`, `word_count`,
  `party_original`. Not decoration: the `speakerid` → ICPSR crosswalk needed for
  DW-NOMINATE validation is built from name + state + congress + chamber, and
  `party_original` preserves the pre-reassignment party so the party rules stay
  auditable. Without these, either job means re-streaming the 681 MB raw file.
  `first_name` is deliberately NOT retained — `"Unknown"` on 97.2% of rows.
- **Merged corpus:** `data/processed/corpus.parquet`, 580,007 rows,
  2001-01-03 → 2025-12-19, built by `make corpus`
  (`code/scripts/build_merged_corpus.py`, logic in `code/src/merge.py`) from
  the two processed sides:
  - `corpus_stanford.parquet` — `make stanford` (`build_corpus.py`, `corpus.py`)
  - `corpus_govinfo.parquet` — `make govinfo` (`build_govinfo_corpus.py`,
    `govinfo.py`); adds an `icpsr` column, which the merge carries (null on
    Stanford rows). Do not join DW-NOMINATE on it — use the member crosswalk
    (External Validation below)

  The merge drops nothing and fails on any seam overlap, repeated `speech_id`,
  unexpected code or stale input. `member_id` is source-native: Stanford
  `speakerid`, govinfo bioguide id. Row counts, drop counts and distributions
  land in `results/metrics/` as `stanford_build_stats.json`,
  `govinfo_build_stats.json` and `merged_build_stats.json` — quote those files,
  not a guess.

**This is a target schema, not what either source delivers.** The Stanford
side needs an explicit mapping step:

| Corpus column | Stanford source | Note |
|---|---|---|
| `text` | `speech` | whitespace-normalized only |
| `member_id` | `speakerid` | see the ICPSR problem below |
| `congress_number` | `congress` | |
| `date` | `date` | string YYYYMMDD → `date32` |
| `chamber` | `chamber_map` | **not** `chamber`, which has nulls |
| `state` | `state_map` | **not** `state`, which is `"Unknown"` |
| `last_name` | `last_name` | **not** `speaker`, which is OCR-damaged |
| `word_count` | `word_count` | string → `int32` |
| `source` | **does not exist in either source — added at build time** | |

`source` is what keeps the 2016-09-10 break visible in the data itself. Every row
must carry `stanford` or `govinfo`. Do not merge without it.

### External Validation

- **DW-NOMINATE scores** — voting-based ideological measure from VoteView.com
- Used to validate LLM-derived ideological scores against a non-ML, voting-based benchmark
- Path: `data/raw/dw_nominate/HSall_members.csv` (Voteview member file, all
  Congresses; read-only). `data/processed/dw_nominate_107_119.csv` is the same
  table filtered to the 107th–119th, House and Senate — made by hand, and
  identical to what `load_voteview()` in `code/src/crosswalk.py` produces from
  the raw file, so prefer the function.

#### Member crosswalk — how to join speeches to DW-NOMINATE [verified 2026-09-29]

VoteView keys members on **ICPSR**; our speeches carry Gentzkow's `speakerid`
(Stanford) or the bioguide id (govinfo). The crosswalk links them. **This was
the blocker on the validation; it is resolved** (M5, D21–D24).

- **Build:** `make crosswalk` (3 s) → `data/processed/member_crosswalk.parquet`.
  Logic in `code/src/crosswalk.py`, runner `code/scripts/build_crosswalk.py`,
  tests `code/tests/test_crosswalk.py`. **Re-run it after every `make corpus`** —
  it is keyed on the corpus as built, and its stats record the corpus SHA-256.
- **Outputs** (committed): `results/metrics/crosswalk_build_stats.json` (match
  rates per source, per Congress × chamber, per method; party switchers;
  unscored members; ICPSR disagreements) and
  `results/metrics/crosswalk_unmatched.csv` (every unmatched member, with speech
  count, reason and the Voteview candidates).
- **One row per** `source` × `member_id` × `congress_number` × `chamber` ×
  `party_original` — the **join key**. `party_original` is in it because
  govinfo records party by day (Van Drew has a D and an R row in the 116th).
- **Coverage:** 99.82% of Stanford and 100% of govinfo speeches matched;
  579,242 of 580,007 speeches (99.87%) usable for validation. Not usable: Tom
  and Jo Ann Davis (VA, 742 speeches — nothing separates them), 5 OCR-garbage
  speeches, and Kwanza Hall (18 speeches, no score).

**Use it like this** — always `validate="many_to_one"`, always filter on
`in_validation`, and **only for the validation**:

```python
import pandas as pd
from src.config import CORPUS_PATH, CROSSWALK_PATH

KEY = ["source", "member_id", "congress_number", "chamber", "party_original"]
crosswalk = pd.read_parquet(CROSSWALK_PATH)
speeches = pd.read_parquet(CORPUS_PATH, columns=["speech_id", "party", *KEY])
speeches = speeches.merge(crosswalk, on=KEY, how="left", validate="many_to_one")
validation = speeches[speeches["in_validation"]]  # scored speeches: join on speech_id
```

Columns worth knowing:

| Column | Meaning |
|---|---|
| `icpsr`, `bioguide_id`, `bioname` | the matched Voteview member; null when unmatched |
| `nominate_dim1` | DW-NOMINATE 1st dim. **Constant over a member's career** (checked: all 1,248 multi-Congress members) — cannot show a member moving |
| `nokken_poole_dim1` | per-Congress score; varies over time |
| `in_validation` | matched **and** scored — the only rows the validation may use |
| `party_switch` | Voteview has two ICPSRs for this member in that Congress. On Stanford rows (Jeffords, Goode, Hall, Specter, Griffith) every speech got the record of the party Stanford lists — drop these in a robustness check (D23) |
| `candidate_key`, `resolved_by`, `unmatched_reason`, `n_candidates` | how the match was made (D21, D22) — for auditing |

Rules:

- **Never drop an unmatched speech from the trend analysis.** `in_validation`
  is a filter for the DW-NOMINATE check only.
- **Do not join on the corpus `icpsr` column** (see the govinfo section above).
- **How the validation is done is decided** (`docs/decisions.md` A5,
  2026-10-22, settles O9): **member × Congress** means over the speeches the
  trend analysis keeps (A3's label rule), at least **10** of them, against
  **`nokken_poole_dim1`**, headline = Pearson r **within party × chamber ×
  Congress cells**, with a bootstrap over members. Report it per party and
  per chamber too: the threshold keeps senators first (45% of units against
  19% in Congress). On d100k: r = 0.54 [0.48, 0.59]. It validates how members
  are ordered within a Congress, **not movement over time** (change between
  Congresses r = 0.14). The design lives in `VALIDATION_HEADLINE`
  (`config.py`); change it there only with a new decision.
- **Validating a scoring run** needs no code of your own (no API calls):
  - the headline and the full design grid:
    `python code/scripts/validation_grid.py --run <timestamp> --label-run <label run>`
    (~6 min) → `results/metrics/validation_grid_<run>.csv`,
    `validation_selection[_by_congress]_<run>.csv`,
    `validation_design_<run>.json`. Logic in `code/src/validation_design.py`.
  - the speech-level view: `python code/scripts/validate_scores.py --run
    <timestamp>` → `results/metrics/validation_<timestamp>.json`. Its
    intervals treat speeches as independent — do not quote them. Logic in
    `code/src/validation.py`.
- **If the build fails**, it names the problem — two members on one ICPSR, a
  `speakerid` that no longer encodes its Congress, an unknown `source`. Each
  means an assumption broke (usually a replaced dataset); fix the cause, do not
  loosen the check.

### RQ5 Data (not yet committed to)
- Check govinfo.gov for press releases / official statements pre-2010 before starting
- Also check if Gentzkow-Shapiro-Taddy have a press release corpus
- Do NOT build RQ5 pipeline until coverage is confirmed

---

## Methodology

### Core design principles

**1. Continuous scoring, not binary classification**
The output must be a continuous ideological position score per speech, not a binary polarizing/non-polarizing label. Binary throws away too much information — a speech can be mildly or strongly partisan, and collapsing that to 0/1 loses the degree. Our entire analytical value comes from tracking position over time, which requires a scale.

**2. Two-dimensional scoring**
Each speech gets scored on two independent dimensions:
- **Ideological position** — continuous left-right score (this is the primary measure)
- **Tone / hostility** — emotional charge of the language, independent of ideological content

**3. Ensemble across multiple models — composition decided**
Run several LLMs and combine their outputs (average for continuous scores). This reduces single-model bias on a subjective task like ideological scoring, where no single model's internal calibration should be treated as ground truth. Log all individual model scores before aggregation — never discard the raw outputs.

**The S8 run uses two models: DeepSeek and GPT-4o** (`docs/decisions.md` S15,
2026-10-03, superseding S12). Claude Sonnet 4.6 was dropped: it agreed with
GPT-4o at r ≈ 0.97 and was the most expensive member. The three-model evidence
for that is the 408 speeches of the two pilots (P2, P6). The three models
chosen originally, from distinct providers and training paradigms:
- **DeepSeek-V4.1-Flash, thinking mode** (`deepseek-flash`) — reasoning model;
  selected for explicit chain-of-thought reasoning prior to scoring, well-suited
  to the multi-step ideological inference required. **Replaced the
  `deepseek-reasoner` alias on 2026-10-03** (`docs/decisions.md` M3b): that
  alias — once "DeepSeek R1" — was being served by `deepseek-flash` and is past
  its announced retirement. Thinking mode and `reasoning_effort="high"` are
  pinned in `MODEL_SPECS`. Open weights (MIT, Hugging Face) are reported by
  secondary sources only — **[assumed]**, verify before the methodology claims it
- **GPT-4o** (`gpt-4o-2024-11-20`) — industry-standard baseline (OpenAI); widely cited in NLP research, enables direct comparison with prior work
- **Claude Sonnet 4.6** (`claude-sonnet-4-6`) — Constitutional AI paradigm (Anthropic);
  provides architectural and training diversity. **Pilots only since S15.** **Replaced Claude 3.5 Sonnet on
  2026-09-23**, which was retired by Anthropic and returns 404. Same tier and
  same price ($3/$15 per 1M), so the budget and the diversity rationale are
  unchanged — see `docs/decisions.md` M3a.

The S8 pair covers one reasoning model + one instruction-following model, from two providers.
**The ~100,000-speech run `d100k` scores with DeepSeek alone** (S19, 2026-10-18:
cost, and r = 0.94 with GPT-4o on S8); it selects the model with
`pilot_run.py --models deepseek-flash`, while `ENSEMBLE_MODELS` still names the
S8 pair. Model constants live in `code/src/config.py` as `ENSEMBLE_MODELS` — change them there, nowhere else. `validate_scores.py` reads each run's models from its manifest, so older three-model runs stay readable.

**No temperature is set on any model, and this is not a choice we made.** The
providers removed the control: DeepSeek ignores it, and the anthropic
SDK dropped the parameter outright (current models answer "`temperature` is
deprecated for this model"). Every model runs at its provider default, every run
manifest records that per model, and the methodology chapter must say so rather
than claim a uniformly tuned ensemble. See `docs/decisions.md` S2a.

**Models get retired mid-project.** Claude 3.5 Sonnet was fixed as the Anthropic
member in September 2026 and was already a 404 by the time the first call was
made; DeepSeek's `deepseek-reasoner` was past its announced retirement when the
first S8 stage called it (M3b). Verify every pinned model still answers before a
run that costs money, and check the run summary's `served_models`. **Models
also get repointed in place:** `deepseek-flash` became DeepSeek-V4.1-Flash-1017
on 2026-10-17 under the same name, visible only in `system_fingerprint`. Runs now
stop when a model in `FINGERPRINT_PINNED_MODELS` answers from another build
(S18) — which is why S8 cannot be extended with DeepSeek.
No tool in the repo does this: `make smoke` is the Stanford corpus build and
never contacts a model. The practical check is `pilot_run.py --sample-size 6`,
which is a real (cheap) API call, so it needs a human's go-ahead like any other
(see DO NOT).

**4. Feed full speeches, not fragments**
Do not split speeches into short chunks unless a model's context window absolutely requires it. Chunking breaks cross-sentence rhetorical context, which matters for detecting ideological framing. Current frontier models (GPT-4o, Llama 4, Gemini 2.5, DeepSeek R1) all handle full congressional speeches comfortably. Verify context length per model before deciding.

**5. Prefer reasoning models for ideological scoring**
Scoring ideological position requires chaining inferences: "what policy positions does this language imply, and where do those sit on the political spectrum?" Reasoning models (o3, DeepSeek R1) are specifically better at this kind of multi-step judgment than standard instruction-following models. Prioritize them for the scoring step; cheaper models are fine for preprocessing and filtering.

**6. Structural validation via DW-NOMINATE**
LLM-derived scores must be cross-checked against DW-NOMINATE (voting-based ideological scores from VoteView.com). This is not optional — it is the primary methodological defense of our approach. Expect the correlation to be imperfect (floor speech rhetoric vs. actual votes are different signals), but it should be positive and meaningful. A weak or inverse correlation would be a red flag requiring investigation, not suppression. How it is done is decided in `docs/decisions.md` A5 (see External Validation).

### Decided — data decisions

- **Independents:** assign to the party they caucus with — Sanders → D, King → D,
  Jeffords → D. Applied once at corpus build time (`code/scripts/build_corpus.py`),
  never handled differently in any other script. Stated in the methodology.
- **Aggregation granularity:** by **Congress** (107th through 114th for the Stanford
  data). Clean 2-year periods aligned with the data structure. Calendar year is
  not used for primary aggregation.
- **Unlisted independents:** if a `party == "I"` speech belongs to a member not in
  `CAUCUS_PARTY` (e.g. Lieberman, who sat as an Independent Democrat 2007–2013),
  the build **fails** and names them. It does not guess and does not silently
  drop them. Extend the roster in `config.py` and record the addition here — that
  keeps the rule visible in one place instead of buried in a log.
- **Minimum speech length:** **50 words**, inclusive (`MIN_WORD_COUNT`). Strips
  procedural filler ("I yield back the balance of my time") without biasing the
  corpus toward members who give long set-piece speeches. Stricter thresholds
  belong at the LLM-sampling step, where they are cheap to change; filtering
  harder at build time would need a full rebuild to undo.
- **Text cleaning:** whitespace normalization only — collapse runs, trim ends.
  Boilerplate stripping ("Mr. Speaker,", procedural preambles) is **still open**:
  it changes what the model sees, so it is a methodological choice, not cleaning.
- **Duplicate `speech_id`:** first occurrence kept, count recorded in the build
  stats. `speech_id` is documented as unique, so a non-zero count is a signal
  worth investigating rather than a routine drop.

### What is NOT yet decided — do not hardcode

- **Prompting vs. fine-tuning:** Still open. Continuous scoring strongly favors prompting (zero-shot or few-shot); fine-tuning would lock us into a binary setup and requires labeled data. Do not build infrastructure that assumes one approach without flagging the trade-off in a comment.
- **Reinforcement fine-tuning:** Now more mature than a year ago and requires less labeled data than traditional fine-tuning. Worth evaluating if a supervised component turns out to be needed, but not the default path.

### If manual labeling is done
- Define a clear annotation rubric before labeling anything
- Use at least two independent annotators
- Report inter-annotator agreement using Cohen's kappa — this makes the annotation academically defensible
- Do not rely solely on "own judgment with peer review"

### Key boundaries
- The source discontinuity sits at **2016-09-10**, inside the 114th Congress
  (Stanford stops 2016-09-09, govinfo takes over — D15). govinfo yields about
  20% fewer House and 38% fewer Senate speeches per year (O8). It must be
  addressed in the methodology
  section and flagged in code comments. **It is not drawn in the figures**
  (`docs/decisions.md` A10, 2026-11-12: Justus); the text accompanying a
  time-series figure names it instead. `SOURCE_BREAK_DATE` and
  `SOURCE_BREAK_CONGRESS` (114, the mixed-source point on a per-Congress axis)
  live in `code/src/config.py`.
- Every row in the merged corpus carries a `source` column, so the break is
  recoverable from the data and not just from a note
- Do not fabricate or impute data to paper over coverage gaps

---

## Repository Structure

```
work_thesis_2026/
├── CLAUDE.md               ← this file
├── README.md               ← setup instructions for the team
├── Makefile                ← make setup / test / lint / stanford / govinfo / corpus / crosswalk / lock
├── requirements.txt        ← direct dependencies (edit this)
├── requirements.lock.txt   ← pinned versions (generated by `make lock`)
├── pytest.ini              ← pythonpath = code
├── ruff.toml               ← src = ["code"], so src.* is first-party
├── .env.example            ← template for API keys (.env is git-ignored)
├── code/
│   ├── src/                ← production modules (importable, tested)
│   │   ├── config.py       ← ALL paths + shared constants; import, never hardcode
│   │   ├── corpus.py       ← Stanford side: load, map, clean, write
│   │   ├── govinfo.py      ← govinfo side: re-resolve speakers, cut text, write
│   │   ├── merge.py        ← both sides → corpus.parquet, with checks
│   │   ├── crosswalk.py    ← corpus members → Voteview ICPSR (DW-NOMINATE join)
│   │   ├── scoring.py      ← provider calls, parsing, retries, deadlines, cost
│   │   ├── runs.py         ← a scoring run on disk: resume, carry-over, which rows count
│   │   ├── validation.py   ← a run's scores vs DW-NOMINATE, speech level
│   │   ├── validation_design.py ← the validation the thesis reports (A5): units, within-cell r, member bootstrap
│   │   ├── analysis.py     ← a run → one row per speech; clustered means, gaps, trends
│   │   ├── plots.py        ← analysis figures (chambers apart; no source-break line, A10)
│   │   ├── deep_dive.py    ← deep-dive analysis: control, turnover, events, designs, votes (A7 to A9)
│   │   ├── deep_dive_plots.py ← figures of the deep dive
│   │   ├── labeling.py     ← speech type + topic labels: calls, codebook checks, runs (L1–L5)
│   │   ├── label_eval.py   ← label hand check: sheet, kappa/F1, checks against S8
│   │   └── prompts/        ← prompt templates as files, logged with every run
│   │                          (score_speech.txt; label_speech.txt = codebook v1)
│   ├── scripts/            ← one-off analysis and pipeline scripts; labels:
│   │                          label_run.py, make_label_check_sheet.py, evaluate_labels.py;
│   │                          validation: validate_scores.py, validation_grid.py (A5)
│   ├── tests/              ← pytest; run with `pytest` from the repo root
│   └── notebooks/          ← data_collection/ holds Konsti's 01–03 dataset notebooks
│                              (Colab), which produce the raw files; then
│                              04_score_analysis (the S8 run, A1)
│                              and 05_d100k_analysis (the 100k DeepSeek run, P8)
│                              and 06_overview (substantive speech, members, topics, age; A3, A4)
│                              and 07_team_findings (findings: gap, movers, validation, terms, newcomers, topics, tone; A6)
│                              and 08_deep_dive, 09_deep_dive_extensions, 10_deep_dive_designs_and_votes (A7 to A9)
│                              and 11_deep_dive_checks (checks for the main findings; A12)
├── data/                   ← git-ignored (shared via team drive)
│   ├── raw/                ← original, never modified
│   │   ├── stanford/
│   │   ├── govinfo/
│   │   └── dw_nominate/
│   └── processed/          ← cleaned, merged, ready for models
├── results/
│   ├── plots/              ← all figures (named descriptively) — committed
│   ├── metrics/            ← tables, evaluation summaries (CSV/JSON) — committed
│   ├── scores/             ← raw per-model LLM output — committed (E8; GitHub refuses files > 100 MB)
│   └── labels/             ← raw per-call speech labels — committed (E9)
└── docs/
    └── notes/              ← meeting notes, design decisions, ideas
```

**Rules:**
- `data/raw/` is read-only — never write to it from scripts
- Processed outputs go to `data/processed/` or `results/`
- Figures used in the thesis stay in `results/plots/`; the thesis text is not kept in this repo
- Notebooks are for exploration only — production logic belongs in `code/src/`
- Raw per-model LLM output goes to `results/scores/` before any aggregation
- Empty folders are held in git by `.gitkeep`; data is not committed, raw model
  output in `results/scores/` and `results/labels/` is (E8, E9)

---

## Code Conventions

### Language and environment
- Python 3.11+
- **Always work in the repo's `.venv`.** `make setup` creates it and installs
  the pinned versions. Never install into a base or conda environment — mixed
  pandas/pyarrow versions across the team mean results that do not reproduce.
- Two dependency files, do not conflate them:
  - `requirements.txt` — direct dependencies, loose ranges. Edit this.
  - `requirements.lock.txt` — every version pinned, generated by `make lock`.
    Install from this. Commit both whenever either changes.
- `make test` / `make lint` / `make corpus` call `.venv/bin/` explicitly, so
  they behave the same whether or not the venv is activated. Prefer them over
  bare `pytest` / `python`, which may resolve to the wrong interpreter.
- Lint config lives in `ruff.toml` (`src = ["code"]` so `src.*` resolves as
  first-party) and test config in `pytest.ini` (`pythonpath = code`). Both
  encode the same import root as the `sys.path` insert in `code/scripts/`.

### Style
- PEP 8 — use `black` for formatting, `ruff` for linting
- Type hints on all function signatures in `src/`
- Docstrings on every public function and class
- No hardcoded file paths — use `pathlib.Path` and a central config or env variable

### API keys and secrets
- Never commit API keys, credentials, or `.env` files
- `.gitignore` already covers `.env`; use `python-dotenv` to load at runtime
- LLM API keys: set via environment variable (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, etc.)

### Reproducibility
- Set and log random seeds where randomness is involved
- Log model name, version, temperature, output cap (`max_output_tokens`), and
  full prompt template with every run
- Save raw LLM outputs alongside derived scores — never only keep the aggregated result
- Store ensemble inputs and outputs separately so individual model behavior can be inspected

### Cost awareness
- **No external API call without a human's explicit go-ahead** — see the first
  rule under DO NOT below
- The merged corpus is **580,007 speeches** (Stanford 823,341 raw → 426,718;
  govinfo 276,513 raw → 153,289), not millions — and it is the sampling frame,
  not what gets scored. **There is no full-corpus run** (`docs/decisions.md`
  S11): the main results come from the S8 stratified sample, 5,200 speeches,
  ~$21 with two models (S15; `pilot_run.py --dry-run`). Budget from the
  sample. Corpus counts:
  `results/metrics/merged_build_stats.json`
- **S8 is one run in stages, never re-scored** (S13, S16): started with
  `pilot_run.py --label s8 --per-cell 100 --carry-over-from 20261003T100851Z`
  (stage 1 = the pilot's GPT-4o and DeepSeek answers to 208 speeches; stage 2
  scores the other 4,992); continued or retried with
  `pilot_run.py --resume <timestamp>`. A resume scores only what has no score
  yet and refuses if the corpus, prompt, models, caps or seed changed. Files: `results/scores/s8_*_<timestamp>.*`,
  `results/metrics/s8_summary_<timestamp>.json`
- **Parallel calls:** `--concurrency N` on `pilot_run.py` and `label_run.py`
  (S17; default 1). The `d100k` run (S19) uses 10: ~$89 at peak for 99,996
  speeches, ~10.5 h; stage 1 (`--per-cell 4`, $0.19) is its pilot gate
- Always run on a small sample (100–500 speeches) before any larger run
- Log token counts and estimated cost before and after large API calls
- Prefer batch APIs where available (OpenAI Batch API etc.) to reduce cost by ~50%
- Reasoning models cost more per call — use them only for the scoring step, not preprocessing
- **Speech labels** (L1–L5) are a separate pass with `deepseek-flash`, thinking
  off: `label_run.py --from-run <scoring run> [--limit 200] --dry-run` prices it
  (S8's 5,200: ~$2.24), `--resume <timestamp>` finishes or extends a run. No
  `--yes` flag exists: a run needs a typed "yes", and a human's go-ahead first.
  Files: `results/labels/label_*`, `results/metrics/label_summary_*`

---

## What the Agent Should and Should Not Do

### DO
- **Record every data/model/methodology decision in
  [`docs/decisions.md`](docs/decisions.md)** — what was chosen, what was
  rejected, and why. Add the entry in the same session the decision is made.
  The methodology chapter is written from that file; anything not in it will be
  forgotten by December.
- Work within the existing folder structure
- Flag in a comment when a methodological decision is still open
- Log all key parameters and results to `results/metrics/`
- Write modular, reusable code in `src/` that scripts in `scripts/` call
- Name the 2016-09-10 source break in the text that accompanies a time-series
  figure (the figures themselves no longer draw it — A10)
- Always save raw per-model scores before aggregating into an ensemble score
- Validate LLM scores against DW-NOMINATE as part of every scoring experiment
- Prefer clarity over cleverness — this is academic code, not production software

### DO NOT
- **Make any external API call without first asking a human and getting an
  explicit yes in the current session.** This covers every LLM provider
  (OpenAI, DeepSeek, Anthropic) and every data API (govinfo / api.data.gov,
  congress.gov, …), including cheap test calls, `pilot_run.py --sample-size 6`
  and checks that a model still answers. Before asking, say what will be
  called, how many requests, and the estimated cost — `pilot_run.py --dry-run`
  prints it without calling anything. An approval covers the run it was given
  for, not later ones. Never pass `--yes` to skip `pilot_run.py`'s
  confirmation prompt. No approval is needed for code that makes no calls:
  the corpus builds, `make crosswalk`, `validate_scores.py`,
  `pilot_run.py --dry-run`. (docs/decisions.md E7)
- Make irreversible changes to `data/raw/`
- Hardcode model names, prompt text, or thresholds in multiple places — centralize in config
- Build RQ5 pipeline without confirming govinfo coverage first
- Output binary classifications as the final scoring result — the goal is continuous scores
- Fragment speeches into short chunks unless a model's context window genuinely requires it
- Generate thesis text — students write first; AI polishes at the end only
- Ignore the 2016-09-10 source break — flag it explicitly in outputs and in the
  methodology
- Score the full corpus through an LLM API — ruled out (S11); and never run a
  sample larger than the decided one without a pilot first and a new decision
- Commit API keys or large raw data files to git

---

## Priorities Until Meeting 2 (Oct 1–15, 2026)

1. **Literature Review** — concise, justifies novelty; Yufei will scrutinize this
2. **Finish Dataset** — merge Stanford + govinfo, document the 2016-09-10 break
   (merged 2026-09-29, D19; re-fetched govinfo merged 2026-10-03, D25 — the
   fetch cap is fixed, a smaller Senate drop remains, O8)
3. **Run models and summarize findings** — at least pilot results; per-party position plots
4. **Start written document** — chapter structure, table of contents, introduction draft
5. **Check formal requirements** — ~20 pages per person; Yufei says hitting the page limit is the actual risk, so be concise

---

## Key Contacts

| Person | Role |
|--------|------|
| Yufei Shen | Thesis advisor |
| Justus | Team member, technical lead on pipeline and LLM scoring |

---

*Last updated: October 22, 2026 — the DW-NOMINATE validation design is
decided (A5, settles O9; `validation_grid.py`, see External Validation).
Previously, October 3, 2026 — Konsti's re-fetched govinfo file (pagination
fixed, `state` added) built and merged; the state now resolves same-surname
speakers (D25). Corpus 580,007 rows. Previously, September 29, 2026 — member
crosswalk to DW-NOMINATE built (`make crosswalk`, see External Validation); the
validation is unblocked. Before that, September 20, 2026 — corpus build
implemented (`code/scripts/build_corpus.py`, logic in `code/src/corpus.py`, tests in
`code/tests/`); the data decisions it settles are recorded above. Everything
still marked **[assumed]** is a planning estimate awaiting verification —
including the Stanford speaker-match drop count, which this build cannot
recover because those rows were removed upstream. Update this file when major
decisions are made, and drop an [assumed] mark only once the value has been
checked against data.*
