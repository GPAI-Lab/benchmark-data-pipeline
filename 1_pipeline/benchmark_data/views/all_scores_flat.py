"""`3_views/all_scores_flat.csv`: one row per (model_version, benchmark), every score of the
models the views carry (those with an empty `view_exclusion`).

Multiaxis_ECI's `benchmarks_merged.csv` schema, plus `source_url`, the feed, and the benchmark's
floor (`lower_bound`) and known ceiling (`ceiling`, empty when none is established), and the
model's `reasoning_level` (the run's effort; for a thinking budget, the default effort of a model
that takes one beside its budget, `config.BUDGET_EFFORT_DEFAULT`, else the level the budget stands
for, `config.BUDGET_LEVELS`; empty when its name gives neither), and the `benchmark_version` the
score was measured on (empty for a benchmark whose series has one). `source` is the fine label the
feed publishes for the row (a leaderboard, a technical report), the feed's name when it publishes
none.
"""

import pandas

from benchmark_data import config


def budget_level(tokens) -> str:
    """The effort level a thinking budget stands for in the views (`config.BUDGET_LEVELS`)."""
    if tokens in ("", None) or pandas.isna(tokens):
        return ""
    return next((level for floor, level in config.BUDGET_LEVELS if int(tokens) >= floor), "")


def join_scores(models: pandas.DataFrame, benchmarks: pandas.DataFrame,
                scores: pandas.DataFrame) -> pandas.DataFrame:
    """Scores with their model and benchmark columns; consumer names for the shared columns.
    The scores of models with a `view_exclusion` are left out of every view."""
    bench = benchmarks.rename(columns={"name": "benchmark", "floor": "lower_bound",
                                       "release_date": "benchmark_release_date"})
    out = (scores.merge(models, on="model_id", how="left")
                 .merge(bench, on="benchmark_id", how="left"))
    if "view_exclusion" in out:  # models that stay in the database only (model_exclusions.csv)
        out = out[out["view_exclusion"].fillna("") == ""]
    if "reasoning_tokens" in out:  # a budget run: its model's default effort, else its budget's
        level = out["reasoning_level"].fillna("")
        from_budget = out["reasoning_tokens"].map(budget_level)
        if "base_model" in out:
            default = out["base_model"].map(config.BUDGET_EFFORT_DEFAULT).fillna("")
            from_budget = default.where((default != "") & (from_budget != ""), from_budget)
        out["reasoning_level"] = level.where(level != "", from_budget)
    return out.rename(columns={"publication_date": "release_date"})


def build_all_scores_flat(models: pandas.DataFrame, benchmarks: pandas.DataFrame,
                          scores: pandas.DataFrame) -> pandas.DataFrame:
    """Every score, dated or not; `source` is the feed's own label for the row (`source_label`)."""
    out = join_scores(models, benchmarks, scores)
    coarse = out["feed"].map(config.FEED_LABEL)
    out["source"] = out["source_label"].where(out["source_label"] != "", coarse)
    return (out[config.ALL_SCORES_COLS].sort_values(["benchmark", "model_version"])
               .reset_index(drop=True))
