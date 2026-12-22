"""Database invariants, checked before writing."""

import pandas

from benchmark_data.identity import IDENT_COLS


class ValidationError(Exception):
    """A database invariant is violated."""


def validate(models: pandas.DataFrame, benchmarks: pandas.DataFrame,
             scores: pandas.DataFrame, human: pandas.DataFrame | None = None) -> None:
    """Unique keys, no orphan, scores in [0, 1], a `benchmark_version` on all the scores of a
    benchmark or on none (a consumer that splits the series on it could not place the others).

    Raises:
        ValidationError: the first violated invariant.
    """
    versioned = scores["benchmark_version"].fillna("") != ""
    per_benchmark = versioned.groupby(scores["benchmark_id"]).mean()
    partly = per_benchmark.index[per_benchmark.between(0, 1, inclusive="neither")]
    names = sorted(benchmarks.loc[benchmarks["benchmark_id"].isin(partly), "name"])
    checks = [
        (not models.duplicated(IDENT_COLS).any(), "duplicated identity tuple"),
        (not models.duplicated("model_version").any(), "duplicated model_version"),
        (not benchmarks.duplicated("name").any(), "duplicated benchmark name"),
        (not scores.duplicated(["model_id", "benchmark_id"]).any(), "duplicated score"),
        (set(scores["model_id"]) <= set(models["model_id"]), "orphan model_id"),
        (set(scores["benchmark_id"]) <= set(benchmarks["benchmark_id"]), "orphan benchmark_id"),
        (bool(scores["score"].between(0, 1).all()), "score outside [0, 1]"),
        (not names, f"benchmark_version on some of the scores only: {names}"),
    ]
    if human is not None:
        checks += [
            (set(human["benchmark_id"]) <= set(benchmarks["benchmark_id"]),
             "orphan benchmark_id in human baselines"),
            (bool(human["score"].between(0, 1).all()), "human baseline outside [0, 1]"),
        ]
    for ok, message in checks:
        if not ok:
            raise ValidationError(message)
