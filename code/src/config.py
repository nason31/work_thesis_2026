"""Central configuration: paths and shared constants.

No file paths are hardcoded anywhere else in the project.
Import them from here instead:

    from src.config import RAW_GOVINFO, PROCESSED_DIR
"""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --- roots -------------------------------------------------------------
# config.py lives in code/src/, so the repo root is two levels up.
REPO_ROOT: Path = Path(__file__).resolve().parents[2]

# Data may live outside the repo (shared drive) via THESIS_DATA_DIR.
DATA_DIR: Path = Path(os.getenv("THESIS_DATA_DIR", REPO_ROOT / "data"))

# --- data --------------------------------------------------------------
RAW_DIR: Path = DATA_DIR / "raw"  # read-only, never written to
RAW_STANFORD: Path = RAW_DIR / "stanford"  # 2001-2016, Gentzkow/Shapiro/Taddy
RAW_GOVINFO: Path = RAW_DIR / "govinfo"  # 2016-09-10 onward, from the govinfo notebook
RAW_DW_NOMINATE: Path = RAW_DIR / "dw_nominate"  # VoteView validation scores
PROCESSED_DIR: Path = DATA_DIR / "processed"

# Merged corpus, both sources: one row per speech with the columns speech_id, date,
# member_id, party, chamber, congress_number, text, source, last_name, state,
# word_count, party_original and icpsr. Built by `make corpus` from the two processed
# sides below.
CORPUS_PATH: Path = PROCESSED_DIR / "corpus.parquet"

# Processed Stanford side, 2001-01-03 .. 2016-09-09. Built by `make stanford`.
STANFORD_CORPUS_PATH: Path = PROCESSED_DIR / "corpus_stanford.parquet"

# The raw Stanford parquet (see the README, section Data). Not in the repo.
STANFORD_PARQUET: Path = RAW_STANFORD / "congress_speeches_2001_2017.parquet"

# The govinfo speeches, built by code/notebooks/data_collection/02_govinfo_dataset.ipynb
# (Colab). Every record needs a `state` key.
GOVINFO_JSONL: Path = RAW_GOVINFO / "congress_speeches_2016_present.jsonl"

# unitedstates/congress-legislators, JSON build (CC0). The build resolves every speaker
# against these. Download from https://unitedstates.github.io/congress-legislators/
RAW_LEGISLATORS: Path = RAW_DIR / "congress_legislators"
LEGISLATORS_FILES: tuple[Path, ...] = (
    RAW_LEGISLATORS / "legislators-current.json",
    RAW_LEGISLATORS / "legislators-historical.json",
)

# Processed govinfo side, 2016-09-10 onward. Same columns as the Stanford side
# plus `icpsr`. Built by `make govinfo`; merged into CORPUS_PATH by `make corpus`.
GOVINFO_CORPUS_PATH: Path = PROCESSED_DIR / "corpus_govinfo.parquet"

# Voteview member file, every Congress (https://voteview.com/data, "Member Ideology",
# HSall_members.csv). Read-only; the crosswalk filters it in code.
DW_NOMINATE_MEMBERS: Path = RAW_DW_NOMINATE / "HSall_members.csv"

# Speech corpus member -> Voteview ICPSR, one row per source x member_id x congress x
# chamber x party_original. Built by `make crosswalk` from CORPUS_PATH; joins back onto
# the corpus on those five columns. Only rows with in_validation=True enter the
# DW-NOMINATE validation; the trend analysis uses every speech.
CROSSWALK_PATH: Path = PROCESSED_DIR / "member_crosswalk.parquet"

# --- results -----------------------------------------------------------
RESULTS_DIR: Path = REPO_ROOT / "results"
PLOTS_DIR: Path = RESULTS_DIR / "plots"  # committed
METRICS_DIR: Path = RESULTS_DIR / "metrics"  # committed
SCORES_DIR: Path = RESULTS_DIR / "scores"  # raw per-model LLM output, committed

# Corpus build statistics (row counts, drop counts, distributions).
STANFORD_BUILD_STATS_PATH: Path = METRICS_DIR / "stanford_build_stats.json"
GOVINFO_BUILD_STATS_PATH: Path = METRICS_DIR / "govinfo_build_stats.json"
MERGED_BUILD_STATS_PATH: Path = METRICS_DIR / "merged_build_stats.json"

# Crosswalk match rates (per source, Congress and chamber) and the members left
# unmatched, with speech counts.
CROSSWALK_STATS_PATH: Path = METRICS_DIR / "crosswalk_build_stats.json"
CROSSWALK_UNMATCHED_PATH: Path = METRICS_DIR / "crosswalk_unmatched.csv"

# --- analysis constants ------------------------------------------------
# Where Stanford hands over to govinfo. The break falls inside the 114th Congress, not
# on a Congress boundary. The figures do not draw it; the text next to a time-series
# figure names it.
SOURCE_BREAK_DATE: dt.date = dt.date(2016, 9, 10)
SOURCE_BREAK_CONGRESS: int = 114
YEAR_RANGE: tuple[int, int] = (2001, 2025)

# Who held the presidency during each Congress, and their party: used to shade
# presidential terms in plots and to mark the party in opposition. Each Congress is
# assigned the president who held office for nearly all of it.
PRESIDENTS_BY_CONGRESS: dict[int, tuple[str, str]] = {
    107: ("Bush", "R"), 108: ("Bush", "R"), 109: ("Bush", "R"), 110: ("Bush", "R"),
    111: ("Obama", "D"), 112: ("Obama", "D"), 113: ("Obama", "D"), 114: ("Obama", "D"),
    115: ("Trump", "R"), 116: ("Trump", "R"),
    117: ("Biden", "D"), 118: ("Biden", "D"),
    119: ("Trump", "R"),
}  # fmt: skip

# Corpus build: drop speeches shorter than this many words. Inclusive, so a 50-word
# speech is kept.
MIN_WORD_COUNT: int = 50

# --- corpus membership rules -------------------------------------------
# Keyed on `speakerid`, not on any name column. speakerid encodes the congress in its
# first three digits, so a member serving several congresses needs one entry per
# congress.

# Independents -> the party they caucus with. Applied only to party == "I" rows. A party
# == "I" row matching no rule here makes the build raise.
CAUCUS_PARTY: dict[str, str] = {
    # Jim Jeffords (VT, Senate) — left the GOP in May 2001, caucused with D
    "107113101": "D",
    "108113101": "D",
    "109113101": "D",
    # Bernie Sanders (VT) — House 107-109, Senate 110-114; caucuses with D
    "107118220": "D",
    "108118220": "D",
    "109118220": "D",
    "110118221": "D",
    "111118221": "D",
    "112118221": "D",
    "113118221": "D",
    "114118221": "D",
    # Joe Lieberman (CT, Senate) — Independent Democrat, caucused with Senate D
    "110116471": "D",
    "111116471": "D",
    "112116471": "D",
    # Angus King (ME, Senate) — caucuses with D
    "113122291": "D",
    "114122291": "D",
}

# Party labels in the raw file that are wrong, corrected here. Applied only to party ==
# "I" rows.
PARTY_CORRECTIONS: dict[str, str] = {
    # Ander Crenshaw (FL-4, House, 107th): Republican throughout; the "I" coding is a
    # source error.
    "107119090": "R",
}

# Members excluded entirely, because the caucus rule has no answer for them.
EXCLUDED_MEMBERS: frozenset[str] = frozenset(
    {
        # Dean Barkley (MN, Senate, 107th): appointed Nov 2002, caucused with neither
        # party.
        "107113431",
    }
)

# Non-voting delegates and resident commissioners, dropped corpus-wide. Keyed on
# state_map.
DELEGATE_STATES: frozenset[str] = frozenset({"DC", "PR", "VI", "GU", "AS", "MP"})

# After the rules above, party must be exactly this set, or the build raises.
EXPECTED_PARTIES: frozenset[str] = frozenset({"D", "R"})

# --- govinfo side --------------------------------------------------------
# The seam: Stanford's last speech is 2016-09-09, so govinfo starts the next day. Rows
# outside the window are dropped and counted; the end is YEAR_RANGE's last day.
GOVINFO_START_DATE: dt.date = SOURCE_BREAK_DATE
GOVINFO_END_DATE: dt.date = dt.date(YEAR_RANGE[1], 12, 31)

# The state as the Record writes it beside a speaker ("Mr. SMITH of Texas.") -> the
# congress-legislators code. Keys are upper-case; lookup folds case. A string not listed
# here counts as no state, never as a guess. Territories are listed so their delegates
# resolve and are then dropped as delegates.
STATE_CODES: dict[str, str] = {
    "ALABAMA": "AL", "ALASKA": "AK", "ARIZONA": "AZ", "ARKANSAS": "AR",
    "CALIFORNIA": "CA", "COLORADO": "CO", "CONNECTICUT": "CT", "DELAWARE": "DE",
    "FLORIDA": "FL", "GEORGIA": "GA", "HAWAII": "HI", "IDAHO": "ID",
    "ILLINOIS": "IL", "INDIANA": "IN", "IOWA": "IA", "KANSAS": "KS",
    "KENTUCKY": "KY", "LOUISIANA": "LA", "MAINE": "ME", "MARYLAND": "MD",
    "MASSACHUSETTS": "MA", "MICHIGAN": "MI", "MINNESOTA": "MN",
    "MISSISSIPPI": "MS", "MISSOURI": "MO", "MONTANA": "MT", "NEBRASKA": "NE",
    "NEVADA": "NV", "NEW HAMPSHIRE": "NH", "NEW JERSEY": "NJ", "NEW MEXICO": "NM",
    "NEW YORK": "NY", "NORTH CAROLINA": "NC", "NORTH DAKOTA": "ND", "OHIO": "OH",
    "OKLAHOMA": "OK", "OREGON": "OR", "PENNSYLVANIA": "PA", "RHODE ISLAND": "RI",
    "SOUTH CAROLINA": "SC", "SOUTH DAKOTA": "SD", "TENNESSEE": "TN",
    "TEXAS": "TX", "UTAH": "UT", "VERMONT": "VT", "VIRGINIA": "VA",
    "WASHINGTON": "WA", "WEST VIRGINIA": "WV", "WISCONSIN": "WI", "WYOMING": "WY",
    "AMERICAN SAMOA": "AS", "DISTRICT OF COLUMBIA": "DC", "GUAM": "GU",
    "NORTHERN MARIANA ISLANDS": "MP", "PUERTO RICO": "PR", "VIRGIN ISLANDS": "VI",
}  # fmt: skip

# Keyed on bioguide id. Applied only while the member's party on that date is not
# Democrat/Republican. The build checks each entry against the source's own `caucus`
# field and raises on a disagreement or an unlisted independent.
GOVINFO_CAUCUS_PARTY: dict[str, str] = {
    "S000033": "D",  # Bernie Sanders (VT, Senate)
    "K000383": "D",  # Angus King (ME, Senate)
    "M001183": "D",  # Joe Manchin (WV) — Independent from 2024-05-31, caucused D
    "S001191": "D",  # Kyrsten Sinema (AZ) — Independent from 2022-12-09, caucused D
}

# Excluded only for the dates their party is neither D nor R; their earlier Republican
# speeches stay in.
GOVINFO_EXCLUDED_MEMBERS: frozenset[str] = frozenset(
    {
        "M001201",  # Paul Mitchell (MI-10) — left the GOP 2020-12-14, no caucus
        "A000367",  # Justin Amash (MI-3) — Independent 2019-07-04, then Libertarian
    }
)

# --- DW-NOMINATE crosswalk ---------------------------------------------
# Congresses the corpus spans: 107th (Stanford, from 2001) to 119th (govinfo, to 2025).
# Voteview rows outside are ignored.
VOTEVIEW_CONGRESS_RANGE: tuple[int, int] = (107, 119)

# Corpus party code -> Voteview party_code, used only to break a tie between
# same-surname candidates, and only on `party_original`. A member who switches party
# gets a new ICPSR, so a switcher has two rows in that Congress; this picks the one
# matching the corpus's party label.
VOTEVIEW_PARTY_CODES: dict[str, int] = {"D": 100, "R": 200, "I": 328}

# Voteview scores the LLM ideology scores are validated against. Both are reported;
# nokken_poole_dim1 is the headline. nominate_dim1 is constant over a member's career,
# nokken_poole_dim1 is estimated per Congress.
VALIDATION_BENCHMARKS: tuple[str, ...] = ("nominate_dim1", "nokken_poole_dim1")

# The validation design comparison. Member units need at least this many speeches; the
# grid reports each.
VALIDATION_MIN_SPEECHES: tuple[int, ...] = (3, 5, 10, 20)
# Bootstrap draws (over members, stratified by party) behind every interval,
# and random half-splits behind every split-half reliability.
VALIDATION_BOOTSTRAP: int = 1000
VALIDATION_SPLITS: int = 50
# Below this many units in a party, a design reports n and no r.
VALIDATION_MIN_UNITS_PER_PARTY: int = 30
# The headline validation: member x Congress means over the speeches the trend analysis
# keeps, against Nokken-Poole, read within party x chamber x Congress cells.
# validation_grid.py reports it.
VALIDATION_HEADLINE: dict[str, object] = {
    "unit": "member_congress",
    "min_speeches": 10,
    "procedural": "labels",
    "benchmark": "nokken_poole_dim1",
    "statistic": "within_cell_pearson",
}

# Ensemble composition: models from distinct providers.
#   deepseek-flash: DeepSeek-V4.1-Flash, thinking mode (DeepSeek)
#   gpt-4o-2024-11-20: GPT-4o snapshot (OpenAI)
#   claude-sonnet-4-6: Claude Sonnet 4.6 (Anthropic), pilots only
# The main run uses deepseek-flash alone. `deepseek-flash` is not a dated snapshot:
# every row records the model the provider says answered.
ENSEMBLE_MODELS: tuple[str, ...] = (
    "deepseek-flash",  # DeepSeek-V4.1-Flash — reasoning (thinking) mode
    "gpt-4o-2024-11-20",  # GPT-4o — industry-standard baseline
)

# Prompt templates live as files next to this module.
PROMPTS_DIR: Path = Path(__file__).resolve().parent / "prompts"

# Prompt template for the two-dimensional scoring call. Loaded at runtime and logged
# verbatim with every run.
SCORE_PROMPT_PATH: Path = PROMPTS_DIR / "score_speech.txt"

# --- scoring run constants ---------------------------------------------
# Seed for every sampling step, logged with each run.
RANDOM_SEED: int = 42

# Stratification keys for the sample, and how many speeches per cell. party x congress x
# chamber = 2 x 13 x 2 = 52 cells over the merged corpus (107th to 119th); at 100 each
# that is 5,200 speeches.
STRATIFY_BY: tuple[str, ...] = ("congress_number", "party", "chamber")
PILOT_PER_CELL: int = 100

# Measured per-speech token usage, used to estimate cost. Measured on the 208-speech
# first stage of the model comparison; the deepseek-flash figures were re-measured on
# the same speeches after DeepSeek changed its model build.
PILOT_TIKTOKEN_INPUT_PER_SPEECH: float = 967.7
PILOT_MEASURED_TOKENS: dict[str, dict[str, float]] = {
    "deepseek-flash": {"input": 997.3, "output": 358.7},
    "gpt-4o-2024-11-20": {"input": 972.8, "output": 69.3},
    "claude-sonnet-4-6": {"input": 1241.9, "output": 95.6},
}

# Earlier model names whose answers may be carried into a new run as this model's. Only
# `deepseek-reasoner` -> `deepseek-flash`. The carry-over still checks each row's served
# model before importing it.
CARRY_OVER_EQUIVALENTS: dict[str, str] = {"deepseek-flash": "deepseek-reasoner"}

# Hard deadline for one provider call, in seconds; a call past it is abandoned and
# retried. Not score-defining: it decides whether an answer arrives, not what it says.
CALL_TIMEOUT_SECONDS: float = 300.0

# Models whose `system_fingerprint` identifies the model build behind the API name. A
# run stops when one answers from a build other than the run's earlier answers. GPT-4o
# is not listed.
FINGERPRINT_PINNED_MODELS: tuple[str, ...] = ("deepseek-flash",)

# Speeches scored or labelled at the same time (`--concurrency`). 1 is the sequential
# behaviour. Not score-defining: it decides when an answer arrives, not what it says.
DEFAULT_CONCURRENCY: int = 1

# No temperature is set: every model runs at its provider default, and every run
# manifest records that.

# Score bounds the prompt promises. Responses outside these are recorded as failures
# rather than clipped.
IDEOLOGY_SCORE_RANGE: tuple[float, float] = (-1.0, 1.0)
TONE_SCORE_RANGE: tuple[float, float] = (0.0, 1.0)

# Cross-model standard deviation above which a speech is flagged as one the ensemble
# disagrees on.
ENSEMBLE_DISAGREEMENT_THRESHOLD: float = 0.3

# USD per 1M tokens, list prices as of September 2026 (DeepSeek: October 2026).
# Approximate: treat every cost figure as an estimate. DeepSeek is priced at its
# peak-hour, cache-miss rate, so its figure is an upper bound.
MODEL_PRICING: dict[str, dict[str, float]] = {
    "deepseek-flash": {"input": 0.30, "output": 1.20},
    "gpt-4o-2024-11-20": {"input": 2.50, "output": 10.00},
    "claude-sonnet-4-6": {"input": 3.00, "output": 15.00},
}

# --- speech labels: type and policy topic --------------------------------
# A second pass, separate from scoring, that gives each speech a speech type and, for
# policy debate, a topic. Labels are covariates, strata and exclusion filters for the
# analysis, never a scoring result.

# Codebook prompt, loaded and logged verbatim with every label run.
LABEL_PROMPT_PATH: Path = PROMPTS_DIR / "label_speech.txt"

# Raw per-call labels, one file per run and model, committed like SCORES_DIR.
LABELS_DIR: Path = RESULTS_DIR / "labels"

# Hand-coding sheets for the label check. Git-ignored (under data/processed/) because
# they carry full speech text.
LABEL_CHECK_DIR: Path = PROCESSED_DIR / "label_check"

# Bump this whenever the codebook changes. A label run never resumes across versions.
CODEBOOK_VERSION: str = "v1"

# The label strings exactly as label_speech.txt lists them, in its order. A test reads
# them back out of the prompt.
SPEECH_TYPES: tuple[str, ...] = (
    "procedural",
    "ceremonial",
    "bill_introduction",
    "constituent_local",
    "policy_debate",
    "other",
)

# The one speech type that carries a topic; every other type has topic null.
POLICY_SPEECH_TYPE: str = "policy_debate"

TOPICS: tuple[str, ...] = (
    "economy_tax_budget",
    "health",
    "welfare_labor",
    "immigration",
    "social_cultural",
    "education",
    "environment_energy",
    "law_crime",
    "defense_foreign",
    "government_process",
    "other_policy",
)

# Topics rolled up into coarser blocks for the analysis. Applied after the fact, so
# changing it never requires relabelling. Immigration sits under social_cultural, health
# under economic, law_crime under security_foreign and guns under social_cultural.
TOPIC_BLOCKS: dict[str, tuple[str, ...]] = {
    "economic": ("economy_tax_budget", "welfare_labor", "health", "environment_energy"),
    "social_cultural": ("social_cultural", "immigration", "education"),
    "security_foreign": ("defense_foreign", "law_crime"),
    "governance": ("government_process",),
    "other": ("other_policy",),
}

# Labelling model: DeepSeek-V4.1-Flash with thinking disabled. Same API name as the
# scoring member, different request options; the spec is LABEL_MODEL_SPECS in
# labeling.py.
LABEL_MODEL: str = "deepseek-flash"

# Second model for the agreement check, run on the hand-check subsample only.
LABEL_CHECK_MODEL: str = "gpt-4o-2024-11-20"

# Output cap for a label answer: two label strings and a short reason.
LABEL_MAX_OUTPUT_TOKENS: int = 256

# Assumed output tokens per speech, for the cost estimate only. Billed usage is in each
# run's summary.
LABEL_EXPECTED_OUTPUT_TOKENS: int = 45

# `label_run.py --limit N` draws N speeches evenly over these strata.
LABEL_LIMIT_STRATA: tuple[str, ...] = ("chamber", "source")

# Speech types left out of the substantive analysis: procedural business and ceremonial
# speech. Bill introductions, constituent items and "other" stay in.
EXCLUDED_SPEECH_TYPES: tuple[str, ...] = ("procedural", "ceremonial")

# Member background for the age analysis. Age is the speech's year minus Voteview's
# birth year (`born`, a year only, so +-1). Bins are left-closed: 45 starts "45-54".
# Generations by birth year, as Pew defines them; tenure counts the Congresses a member
# has served, this one included, back to 1789.
AGE_BINS: tuple[int, ...] = (45, 55, 65, 75)
GENERATIONS: dict[str, tuple[int | None, int | None]] = {
    "Silent and older": (None, 1945),
    "Boomers": (1946, 1964),
    "Gen X": (1965, 1980),
    "Millennials": (1981, None),
}
TENURE_BINS: tuple[int, ...] = (2, 4, 7, 11)

# The hand check: 200 speeches, stratified by chamber, source and presidential term (the
# "era"; `term` from analysis.add_presidency). The first 50 rows are coded by both
# coders.
LABEL_CHECK_SAMPLE_SIZE: int = 200
LABEL_CHECK_OVERLAP: int = 50
LABEL_CHECK_STRATA: tuple[str, ...] = ("chamber", "source", "term")
