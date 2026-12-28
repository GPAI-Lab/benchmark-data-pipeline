"""Paths, source order and output table columns."""

from pathlib import Path

# Repository layout, numbered in processing order: 0_input -> 1_pipeline -> 2_database -> 3_views.
# 2_database/ and 3_views/ hold one subfolder per build, named by the date it ran (runs.py).
ROOT = Path(__file__).resolve().parent.parent.parent
FEED_DIR = ROOT / "0_input" / "feed"
METADATA_DIR = ROOT / "0_input" / "metadata"
DATABASE_DIR = ROOT / "2_database"
EXPECTED_DIR = ROOT / "tests" / "expected_database"

# Ingestion order of the feeds. It matters: exact duplicates keep the first occurrence, so
# the first feed seen supplies the kept row.
SOURCE_ORDER = ("epoch", "epoch_live", "epoch_cyber", "cybench_site", "kaggle", "rand", "seal",
                "board_rows", "gpai_runs")

# feed -> do its model names follow the machine-name grammar (identity.split_name)? Otherwise
# only aliases.csv is trusted ("enumeration").
SPLITTABLE = {"epoch": True, "epoch_live": True, "epoch_cyber": False, "cybench_site": False,
              "kaggle": True, "rand": False, "seal": False, "board_rows": True,
              "gpai_runs": True}

MODEL_COLS = [
    "model_id", "base_model", "reasoning_level", "reasoning_tokens", "snapshot", "variant",
    "model_version", "organization", "country", "publication_date", "training_flop",
    "view_exclusion",
]
BENCH_COLS = ["benchmark_id", "name", "category", "floor", "ceiling", "access", "release_date"]
# `benchmark_version`: the version a score was measured on, filled for the benchmarks whose series
# mixes several (sources/epoch_zip.py, FILE_ROW_VERSION) and empty for every other. A consumer reads
# the series as one benchmark, or splits it on this column.
MMLU_FULL = "full"  # version of an MMLU score over the 57 subjects, beside `HELM Lite` over 5
SCORE_COLS = ["model_id", "benchmark_id", "score", "stderr", "harness", "feed", "source_label",
              "source_url", "benchmark_version"]
HUMAN_COLS = ["benchmark_id", "name", "group", "score", "note", "source"]

MODEL_NAMES_COLS = ["model_id", "feed", "raw_name", "n_records"]
EXCLUDED_COLS = ["name", "status", "exclusion_criterion", "records_dropped", "note"]
TABLE_FILES = ("models.csv", "benchmarks.csv", "scores.csv", "human_baselines.csv",
               "model_names.csv", "excluded_benchmarks.csv")
MANIFEST_FILE = "build_manifest.json"  # written next to the tables, not part of the golden

# Consumer views (3_views/<YYYYMMDD>/): flat files in the schemas Multiaxis_ECI and
# benchmark-forecasting read.
VIEWS_DIR = ROOT / "3_views"
EXPECTED_VIEWS_DIR = ROOT / "tests" / "expected_views"
VIEW_FILES = ("all_scores_flat.csv", "dated_scores_flat.csv", "human_baselines.csv")
# Both score views carry the benchmark's floor (`lower_bound`) and known ceiling (`ceiling`), and
# the model's `reasoning_level` (the effort of the run, empty when the name gives none), so that a
# consumer can set aside the runs at effort `none` or `low` without parsing model names. The last
# column is the version of the benchmark, as in SCORE_COLS.
# A run with a thinking budget instead of an effort (`_16K`, kept apart in the model's identity as
# `reasoning_tokens`) shows in the views at the level of the largest threshold its budget reaches
# (user, 2026-11-24): cuts between the budgets of the Gemini API's OpenAI compatibility table (low
# and minimal 1,024, medium 8,192, high 24,576), extended to xhigh. No provider publishes such a
# table for Claude; a budget under 1,000 tokens keeps an empty level.
BUDGET_LEVELS = ((32000, "xhigh"), (16000, "high"), (4000, "medium"), (1000, "low"))
# Models that take an effort parameter beside a thinking budget: a budget run of these ran at an
# effort, the API's default (high) when the source states none, and shows at that effort, not at
# its budget's threshold (user, 2026-11-24; Anthropic's Opus 4.5 announcement: "64K thinking
# budget [...] default effort (high)"). A run at another stated effort is filed under that effort
# (score_variant_fixes.csv, as ARC Prize's Opus 4.6 runs at four efforts under a 120K budget).
BUDGET_EFFORT_DEFAULT = {"claude-opus-4-5": "high", "claude-opus-4-6": "high",
                         "claude-sonnet-4-6": "high"}
ALL_SCORES_COLS = ["model_version", "score", "release_date", "organization", "benchmark", "stderr",
                   "source", "source_url", "feed", "category", "lower_bound", "ceiling",
                   "reasoning_level", "benchmark_version"]
# benchmark-forecasting centres its prior on the inflection dates on the benchmarks' release dates.
DATED_SCORES_COLS = [*ALL_SCORES_COLS, "benchmark_release_date"]
VIEW_HUMAN_COLS = ["benchmark", "group", "score", "note", "source"]
# feed -> coarse label, used when a row has no `source_label` of its own (a defensive fallback:
# every translator labels its rows today, so the views never show these).
FEED_LABEL = {
    "epoch": "EpochAI", "epoch_live": "EpochAI (live feed)", "epoch_cyber": "EpochAI (cyber ECI)",
    "cybench_site": "Cybench leaderboard", "kaggle": "Kaggle Open Benchmarks",
    "rand": "RAND (Dev et al. 2025) — RR-A3797-1", "seal": "Scale SEAL",
    "board_rows": "Public boards (rows transcribed by hand)", "gpai_runs": "GPAI Policy Lab runs",
}
PARITY_GOLDEN_DIR = ROOT / "tests" / "parity" / "golden"
REPORTS_DIR = ROOT / "reports"

# Metadata files (0_input/metadata/).
BENCHMARKS_FILE = "benchmarks.csv"          # one row per benchmark: status, category, floor, access
ORGANIZATIONS_FILE = "organizations.csv"    # base_model -> organization, country (ISO alpha-2)
SIBLING_MERGES_FILE = "sibling_merges.csv"  # merged_name, part: boards averaged into one series
RELEASE_DATES_FILE = "release_dates.csv"    # (base_model, snapshot) -> researched publication_date
BENCHMARK_RELEASE_DATES_FILE = "benchmark_release_dates.csv"  # benchmark -> researched release_date
HUMAN_BASELINES_FILE = "human_baselines.csv"  # benchmark, group, score, note, source
SCORE_CORRECTIONS_FILE = "score_corrections.csv"  # a feed value replaced by the published one
SCORE_DROP_RULES_FILE = "score_drop_rules.csv"  # run types whose scores are dropped wholesale
SCORE_DROP_KEPT_FILE = "score_drop_kept.csv"  # runs a rule covers, read and found complete: kept
SCORE_VARIANT_FIXES_FILE = "score_variant_fixes.csv"  # a score moved to its effort, or dropped
MODEL_EXCLUSIONS_FILE = "model_exclusions.csv"  # (base_model, variant) kept out of the views

# Names that look like a parallel-compute setting of a model (OpenAI's Pro line, Gemini Deep
# Think, xAI's Heavy): an identity matching this with no row in model_exclusions.csv is reported
# by the build, so that a new one is classed by hand, never by this pattern.
PARALLEL_COMPUTE_SUSPECT = r"(?i)^(?:o\d+-pro|gpt-[\d.]+-pro)(?:-|$)|deep-?think|-heavy(?:-|$)"

# Human reference groups, from the least to the most demanding along each branch (Multiaxis_ECI's
# HUMAN_ORDER): value = the group it dominates, None = a root.
HUMAN_GROUPS = {
    "Average Human": None,
    "Skilled Generalist": "Average Human",
    "Domain Expert": "Skilled Generalist",
    "Committee of Domain Experts": "Domain Expert",
    "Top Performer": "Domain Expert",
    "Committee of Average Humans": "Average Human",
    "Committee of Skilled Generalists": "Skilled Generalist",
    "High School Qualifier": None,
    "High School Top Performer": "High School Qualifier",
}

# Epoch's model table, shipped in the ZIP: fallback source of publication_date, organization and
# country for models the score files and organizations.csv leave blank (see enrich).
EPOCH_MODEL_METADATA = FEED_DIR / "epoch" / "model_metadata.csv"
# Epoch's benchmark table, shipped in the ZIP: first source of a benchmark's release_date.
EPOCH_BENCHMARK_METADATA = FEED_DIR / "epoch" / "benchmark_metadata.csv"
# Country names Epoch uses -> ISO 3166-1 alpha-2. An unknown name stops the build (add it here).
EPOCH_COUNTRY_ISO = {
    "United States of America": "US", "China": "CN", "France": "FR", "United Arab Emirates": "AE",
    "Canada": "CA", "United Kingdom": "GB", "Korea (Republic of)": "KR", "South Korea": "KR",
    "Germany": "DE",
    "Hong Kong": "HK", "Israel": "IL", "Japan": "JP", "Singapore": "SG", "India": "IN",
    "Switzerland": "CH", "Netherlands": "NL", "Taiwan": "TW", "Russia": "RU", "Australia": "AU",
}
# Epoch's spellings of one organization -> the project's canonical name.
EPOCH_ORGANIZATION_CANON = {
    "Google": "Google DeepMind", "DeepMind": "Google DeepMind",
    "Google DeepMind,Google": "Google DeepMind", "Google,Google DeepMind": "Google DeepMind",
}

# Variants that only describe how a model was run; a date found on one sibling applies to all.
RUN_VARIANTS = frozenset({"", "thinking"})

# Claude families that run with or without extended thinking (user decision 2026-10-01). Epoch,
# its live feed and Kaggle write a thinking run with a budget, an effort or `_unknown` ("unknown
# thinking": thinking on, budget not recorded) and a run without thinking with the bare name
# ("Claude Opus 4.6 (no thinking)"), so for these bases `_unknown` is variant `thinking` and the
# bare name effort `none` (`identity.hybrid_mode`). Third-party rows of unknown mode (system cards,
# agent harnesses) keep the bare name.
# Claude Fable 5 and 5.1 and Claude Opus 5.5 are not in the list (user, 2026-11-17): their thinking
# cannot be turned off, so a bare name is a run of unknown effort like `_unknown`, never a run
# without thinking (their `_none` and `_thinking` identities were artefacts of this convention).
# Claude Sonnet 5 and Claude Opus 5 are not in it either (2026-11-17): they think when a request
# carries no `thinking` field (Anthropic's thinking documentation), and an Epoch log of its bare
# `claude-opus-5` run shows Inspect's `reasoning_effort: "none"` sent as exactly that, with a
# thinking block in the answer. A bare name is no evidence of a run without thinking from Claude 5
# on; the runs that are (the lab's own, WeirdML's "no thinking" row) say so and are labelled.
CLAUDE_HYBRID_BASES = frozenset({
    "claude-3-7-sonnet", "claude-sonnet-4", "claude-opus-4", "claude-opus-4-1", "claude-sonnet-4-5",
    "claude-haiku-4-5", "claude-opus-4-5", "claude-opus-4-6", "claude-opus-4-7", "claude-opus-4-8",
    "claude-sonnet-4-6",
})

# `status` values in benchmarks.csv. Only `included` rows reach the database.
STATUS_INCLUDED = "included"

# `access` classes in benchmarks.csv: how exposed the scored items are to training data.
ACCESS_CLASSES = frozenset({
    "public",         # the scored set downloads without human review (automatic gate included)
    "semi_private",   # a public sample or training split; the scored set is held out
    "private",        # never released (results only, or on request, reviewed by a human)
    "dynamic",        # items regenerated or refreshed over time
    "open_problems",  # statements public but unsolved: nothing to memorise (Erdos, OEIS)
})
