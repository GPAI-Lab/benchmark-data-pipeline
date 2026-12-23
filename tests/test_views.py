"""Consumer views are derived from the tables: same scores, consumer column names, dated rows."""

import pandas
import pytest

from benchmark_data import config, runs
from benchmark_data.identity import IDENT_COLS, machine_name, split_name
from benchmark_data.views import build_views

MODELS = pandas.DataFrame({
    "model_id": ["m1", "m2"],
    "model_version": ["gpt-x_high", "ghost-1"],
    "reasoning_level": ["high", ""],
    "organization": ["OpenAI", ""],
    "publication_date": ["2025-01-01", ""],
})
BENCHMARKS = pandas.DataFrame({
    "benchmark_id": ["b1"], "name": ["Bench"], "category": ["Mathematics"], "floor": [0.25],
    "ceiling": [0.85], "access": ["public"], "release_date": ["2024-06-01"],
})
SCORES = pandas.DataFrame({
    "model_id": ["m1", "m2"], "benchmark_id": ["b1", "b1"], "score": [0.5, 0.4],
    "stderr": ["", 0.01], "harness": ["", ""], "feed": ["epoch", "seal"],
    "source_label": ["Paper", ""], "source_url": ["https://p", ""],
    "benchmark_version": ["1.1", "1.0"],
})
HUMAN = pandas.DataFrame({
    "benchmark_id": ["b1"], "name": ["Bench"], "group": ["Average Human"], "score": [0.9],
    "note": [""], "source": ["src"],
})


def test_all_scores_keeps_every_score_and_dated_scores_only_dated_ones():
    views = build_views(MODELS, BENCHMARKS, SCORES, HUMAN)
    flat, dated, human = (views["all_scores_flat.csv"], views["dated_scores_flat.csv"],
                          views["human_baselines.csv"])
    assert list(flat.columns) == config.ALL_SCORES_COLS
    assert list(dated.columns) == config.DATED_SCORES_COLS
    assert list(human.columns) == config.VIEW_HUMAN_COLS
    assert sorted(flat["source"]) == ["Paper", "Scale SEAL"], "fine label, else the feed's"
    assert flat["lower_bound"].tolist() == [0.25, 0.25] and flat["ceiling"].tolist() == [0.85, 0.85]
    assert dated["model_version"].tolist() == ["gpt-x_high"], "undated model left out"
    assert dated["lower_bound"].tolist() == [0.25] and dated["source"].tolist() == ["Paper"]
    assert human["benchmark"].tolist() == ["Bench"]


def test_views_carry_the_effort_of_the_run():
    """`reasoning_level` comes from the model's identity; a bare name has none."""
    views = build_views(MODELS, BENCHMARKS, SCORES, HUMAN)
    flat = views["all_scores_flat.csv"].set_index("model_version")
    assert flat["reasoning_level"].to_dict() == {"ghost-1": "", "gpt-x_high": "high"}
    assert views["dated_scores_flat.csv"]["reasoning_level"].tolist() == ["high"]


def test_views_carry_the_version_of_the_benchmark():
    views = build_views(MODELS, BENCHMARKS, SCORES, HUMAN)
    flat = views["all_scores_flat.csv"].set_index("model_version")
    assert flat["benchmark_version"].to_dict() == {"ghost-1": "1.0", "gpt-x_high": "1.1"}
    assert set(flat["benchmark"]) == {"Bench"}, "one benchmark, split by whoever wants it split"
    assert views["dated_scores_flat.csv"]["benchmark_version"].tolist() == ["1.1"]


def test_the_forecasting_view_carries_the_release_date_of_the_benchmark():
    """Beside the model's own `release_date`; `all_scores_flat.csv` goes without it."""
    views = build_views(MODELS, BENCHMARKS, SCORES, HUMAN)
    dated = views["dated_scores_flat.csv"]
    assert dated["benchmark_release_date"].tolist() == ["2024-06-01"]
    assert dated["release_date"].tolist() == ["2025-01-01"]
    assert "benchmark_release_date" not in views["all_scores_flat.csv"]


def test_a_thinking_budget_shows_as_the_level_it_stands_for():
    """`_16K` and the like: thresholds at 1, 4, 16 and 32 thousand tokens; an effort level wins."""
    budgets = ["", "500", "1000", "8000", "15000", "16000", "32000", "128000", "16000"]
    levels = ["", "", "", "", "", "", "", "", "max"]
    n = len(budgets)
    models = pandas.DataFrame({
        "model_id": [f"m{i}" for i in range(n)], "model_version": [f"m{i}" for i in range(n)],
        "reasoning_level": levels, "reasoning_tokens": budgets, "organization": [""] * n,
        "publication_date": ["2025-01-01"] * n,
    })
    scores = pandas.DataFrame({
        "model_id": list(models["model_id"]), "benchmark_id": ["b1"] * n, "score": [0.5] * n,
        "stderr": [""] * n, "harness": [""] * n, "feed": ["epoch"] * n, "source_label": ["P"] * n,
        "source_url": [""] * n, "benchmark_version": [""] * n,
    })
    flat = build_views(models, BENCHMARKS, scores, HUMAN)["all_scores_flat.csv"]
    assert flat.set_index("model_version")["reasoning_level"].to_dict() == {
        "m0": "", "m1": "", "m2": "low", "m3": "medium", "m4": "medium", "m5": "high",
        "m6": "xhigh", "m7": "xhigh", "m8": "max"}


def test_a_budget_run_of_a_model_with_an_effort_parameter_shows_its_default_effort():
    """Opus 4.5 at 64K ran at the API's default effort (high), not at the 64K threshold (xhigh)."""
    models = pandas.DataFrame({
        "model_id": ["a", "b", "c"], "model_version": ["opus45_64K", "opus45_8K", "sonnet4_64K"],
        "base_model": ["claude-opus-4-5", "claude-opus-4-5", "claude-sonnet-4"],
        "reasoning_level": ["", "", ""], "reasoning_tokens": ["64000", "8000", "64000"],
        "organization": [""] * 3, "publication_date": ["2025-01-01"] * 3,
    })
    scores = pandas.DataFrame({
        "model_id": ["a", "b", "c"], "benchmark_id": ["b1"] * 3, "score": [0.5] * 3,
        "stderr": [""] * 3, "harness": [""] * 3, "feed": ["epoch"] * 3, "source_label": ["P"] * 3,
        "source_url": [""] * 3, "benchmark_version": [""] * 3,
    })
    flat = build_views(models, BENCHMARKS, scores, HUMAN)["all_scores_flat.csv"]
    assert flat.set_index("model_version")["reasoning_level"].to_dict() == {
        "opus45_64K": "high", "opus45_8K": "high", "sonnet4_64K": "xhigh"}


def test_models_with_a_view_exclusion_stay_out_of_every_view():
    models = MODELS.assign(view_exclusion=["parallel_compute", ""])
    views = build_views(models, BENCHMARKS, SCORES, HUMAN)
    assert views["all_scores_flat.csv"]["model_version"].tolist() == ["ghost-1"]
    assert views["dated_scores_flat.csv"].empty, "the excluded model was the only dated one"


@pytest.mark.parametrize("name", [
    "gpt-4o-2024-08-06", "claude-opus-4-20250514", "claude-3-7-sonnet-20250219_16K",
    "o1-2024-12-17_medium", "kimi-k2-thinking", "gemini-2.5-flash_thinking", "grok-2",
])
def test_machine_name_inverts_split_name(name):
    # `_unknown` is not in the list on purpose: it parses to the bare identity (2026-09-09).
    assert machine_name(split_name(name)) == name


def test_reconstructed_names_split_back_to_their_identity():
    """For run variants with a full-date snapshot, machine_name is an exact inverse of split_name.

    Named fine-tunes (`Bio Llama`) and month-only snapshots (`2025-04`) are out of the grammar
    on purpose: their reconstructed name only has to be stable, not parseable.
    """
    models = pandas.read_csv(runs.latest(config.DATABASE_DIR) / "models.csv", dtype=str).fillna("")
    in_grammar = (models["variant"].isin(config.RUN_VARIANTS)
                  & models["snapshot"].str.fullmatch(r"|\d{4}-\d{2}-\d{2}"))
    bad = [(r["model_version"], dict(r[IDENT_COLS])) for _, r in models[in_grammar].iterrows()
           if r["model_version"] == machine_name(dict(r[IDENT_COLS]))
           and split_name(r["model_version"]) != dict(r[IDENT_COLS])]
    assert not bad, bad[:5]
