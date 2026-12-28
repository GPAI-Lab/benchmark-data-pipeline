"""Feed `kaggle`: Kaggle Open Benchmarks boards, one leaderboard JSON per board."""

import json
import logging
import re
from collections.abc import Iterator
from pathlib import Path

from benchmark_data.config import CLAUDE_HYBRID_BASES, MMLU_FULL
from benchmark_data.identity import hybrid_mode
from benchmark_data.sources.record import Record

log = logging.getLogger(__name__)

# Dictionary: board -> benchmark.
KAGGLE_SPEC = {
    'open-benchmarks/mmlu':       'MMLU',
    'open-benchmarks/mmlu-pro':   'MMLU-Pro',
}

# Boards set aside, with the reason; `refresh` no longer fetches them.
KAGGLE_SKIP = {
    'deepmind/simpleqa-verified': "F1 of the accuracy over all questions and over the attempted ones, which favours a model that abstains; Epoch's runs of SimpleQA Verified (epoch_live) publish the plain accuracy under an instruction not to abstain. One metric per benchmark: Epoch's (user, 2026-12-22)",
}

# The version of a board's scores, for the benchmarks whose series mixes several.
KAGGLE_VERSION = {'open-benchmarks/mmlu': MMLU_FULL}

if set(KAGGLE_SPEC) & set(KAGGLE_SKIP):
    raise ValueError(f"in both KAGGLE_SPEC and KAGGLE_SKIP: {sorted(set(KAGGLE_SPEC) & set(KAGGLE_SKIP))}")

# Kaggle re-runs every model itself, in its own standardized setup: that setup is recorded as the
# harness, so a Kaggle score and an Epoch score of the same model are two harness runs and the
# deduplication keeps the best one (decision of 2026-09-04).
HARNESS = "Kaggle Open Benchmarks"
BOARD_URL = "https://www.kaggle.com/benchmarks/{}"

# 95% confidence-interval half-width -> standard deviation.
_CI_TO_SD = 1.96


def board_filename(board: str) -> str:
    return board.replace("/", "_") + ".json"


def translate(feed_dir: Path) -> Iterator[Record]:
    """One board = one benchmark; the only name cleanup is the "-default" harness tag."""
    for path in sorted((feed_dir / "kaggle").glob("*.json")):
        if path.stem.replace("_", "/", 1) not in {**KAGGLE_SPEC, **KAGGLE_SKIP}:
            log.warning("kaggle: ? %s: in neither KAGGLE_SPEC nor KAGGLE_SKIP", path.name)
    for board, bench in KAGGLE_SPEC.items():
        payload = json.loads((feed_dir / "kaggle" / board_filename(board)).read_text())
        for row in payload.get("rows", []):
            raw = re.sub(r"-default$", "", row.get("modelVersionSlug", ""))
            for tr in row.get("taskResults", []):
                num = (tr.get("result") or {}).get("numericResult") or {}
                if "value" not in num:
                    continue
                ci = num["confidenceInterval"] if num.get("hasConfidenceInterval") else ""
                yield Record(raw, bench, num["value"], ci / _CI_TO_SD if ci != "" else "", "", HARNESS,
                             {}, f"Kaggle Open Benchmarks ({board})", BOARD_URL.format(board),
                             hybrid_mode(raw, CLAUDE_HYBRID_BASES), KAGGLE_VERSION.get(board, ""))
