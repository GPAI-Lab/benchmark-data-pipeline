"""Feed `epoch`: the CSV files of `epoch.ai/data/benchmark_data.zip`, one file = one benchmark.

Benchmark names follow the `benchmark` column of Epoch's own `benchmark_metadata.csv` (decision
B1, 2026-09-04), with the version number appended where a benchmark has several.
"""

import logging
from collections.abc import Iterator
from pathlib import Path

import pandas

from benchmark_data.config import CLAUDE_HYBRID_BASES, MMLU_FULL
from benchmark_data.identity import hybrid_mode, split_name, strip_name
from benchmark_data.sources.record import Record

log = logging.getLogger(__name__)

# Dictionary: ZIP file -> (benchmark, score column, divisor).
FILE_SPEC = {
    'adversarial_nli_external.csv':       ('ANLI', 'Score', 1.0),
    'aider_polyglot_external.csv':        ('Aider Polyglot', 'Percent correct', 100.0),
    'apex_agents_external.csv':           ('APEX-Agents', 'Pass@1 score', 1.0),
    'arc_agi_2_external.csv':             ('ARC-AGI-2', 'Score', 1.0),
    'arc_agi_external.csv':               ('ARC-AGI', 'Score', 1.0),
    'arc_ai2_external.csv':               ('ARC AI2', 'Challenge score', 1.0),
    'balrog_external.csv':                ('Balrog', 'Average progress', 1.0),
    'bbh_external.csv':                   ('BBH', 'Average', 1.0),
    'blueprint_bench_2_external.csv':     ('BlueprintBench 2', 'Score', 1.0),
    'bool_q_external.csv':                ('BoolQ', 'Score', 1.0),
    'cad_eval_external.csv':              ('CadEval', 'Overall pass (%)', 1.0),
    'cl_bench_external.csv':              ('CL-bench', 'Overall', 1.0),
    'cl_bench_life_external.csv':         ('CL-bench Life', 'Overall', 1.0),
    'common_sense_qa_2_external.csv':     ('CSQA2', 'Score', 1.0),
    'critpt_external.csv':                ('CritPt', 'Accuracy', 1.0),
    'critpt_v2_external.csv':             ('CritPt v2', 'Accuracy', 1.0),
    'cursorbench_external.csv':           ('CursorBench', 'Score', 1.0),
    'cybench_external.csv':               ('Cybench', 'Unguided % Solved', 1.0),
    'deepresearchbench_external.csv':     ('DeepResearch Bench', 'Average score', 1.0),
    'deepswe_external.csv':               ('DeepSWE', 'Pass@1', 1.0),
    'dtbench_external.csv':               ('DTBench', 'Accuracy', 1.0),
    'enigma_eval_external.csv':           ('EnigmaEval', 'Accuracy', 1.0),
    'exploitbench_external.csv':          ('ExploitBench', 'Mean capability', 1.0),
    'fictionlivebench_external.csv':      ('Fiction.LiveBench', '120k token score', 1.0),
    'forecastbench_external.csv':         ('ForecastBench', 'Overall score', 100.0),
    'frontiercode_external.csv':          ('FrontierCode', 'Main score', 1.0),
    'frontierswe_external.csv':           ('FrontierSWE v2', 'Score', 1.0),
    'gbaeval_external.csv':               ('GBAEval', 'Overall score', 1.0),
    'gdp_pdf_external.csv':               ('GDP.pdf v1.1', 'GDP.pdf score', 1.0),
    'gdpval_external.csv':                ('GDPval', 'Win + tie rate (%)', 1.0),
    'geobench_external.csv':              ('GeoBench', 'ACW Country %', 1.0),
    'gsm8k_external.csv':                 ('GSM8K', 'EM', 1.0),
    'gso_external.csv':                   ('GSO-Bench', 'Score OPT@1', 1.0),
    'hella_swag_external.csv':            ('HellaSwag', 'Overall accuracy', 1.0),
    'hle_external.csv':                   ('HLE', 'Accuracy', 1.0),
    'lambada_external.csv':               ('LAMBADA', 'Score', 1.0),
    'lech_mazur_writing_external.csv':    ('Lech Mazur Writing', 'Mean score', 10.0),
    'live_bench_external.csv':            ('LiveBench', 'Global average', 100.0),
    'lmca_external.csv':                  ('LMCA', 'Score', 100.0),
    'metr_time_horizons_external.csv':    ('METR Time Horizons', 'average_score', 1.0),
    'mindcube_external.csv':              ('MindCube', 'Overall score', 1.0),
    'mmlu_external.csv':                  ('MMLU', 'EM', 1.0),
    'open_book_qa_external.csv':          ('OpenBookQA', 'Accuracy', 1.0),
    'os_world_external.csv':              ('OSWorld', 'Score', 100.0),
    'osworld_2_external.csv':             ('OSWorld 2.0', 'Binary accuracy', 1.0),
    'piqa_external.csv':                  ('PIQA', 'Score', 1.0),
    'posttrainbench_external.csv':        ('PostTrainBench v1.1', 'Average (%)', 1.0),
    'proofbench_external.csv':            ('ProofBench', 'Accuracy', 1.0),
    'rli_external.csv':                   ('Remote Labor Index', 'Score', 1.0),
    'scicode_external.csv':               ('SciCode', 'Score', 1.0),
    'science_qa_external.csv':            ('ScienceQA', 'Score', 1.0),
    'simplebench_external.csv':           ('SimpleBench', 'Score (AVG@5)', 1.0),
    'spatialviz_bench_external.csv':      ('SpatialViz-Bench', 'Overall score', 1.0),
    'superglue_external.csv':             ('SuperGLUE', 'Score', 1.0),
    'surface_evolver_bench_external.csv': ('Surface Evolver Bench', 'Mean score', 1.0),
    'terminalbench_external.csv':         ('Terminal Bench 2.0', 'Accuracy mean', 1.0),
    'the_agent_company_external.csv':     ('The Agent Company', '% Score', 1.0),
    'trivia_qa_external.csv':             ('TriviaQA', 'EM', 1.0),
    'video_mme_external.csv':             ('VideoMME', 'Overall (no subtitles)', 1.0),
    'vpct_external.csv':                  ('VPCT', 'Correct', 1.0),
    'weirdml_external.csv':               ('WeirdML v2', 'Accuracy', 1.0),
    'weirdml_v3_external.csv':            ('WeirdML v3', 'Score', 1.0),
    'wino_grande_external.csv':           ('WinoGrande', 'Accuracy', 1.0),
}

# Files set aside, with the reason. Files that are not scores, or whose score is not a
# proportion in [0, 1] (criterion 1), never get a score; the benchmarks among them also carry an
# `excluded` row in 0_input/metadata/benchmarks.csv, where the judgement-based exclusions
# (criteria 2-4) live, so excluded_benchmarks.csv is complete. Files listed here that the current
# ZIP no longer ships would be reported again if they came back.
FILE_SKIP = {
    'ale_bench_external.csv':                    'competition points (~138-2041), not a proportion in [0, 1]',
    'algotune_external.csv':                     'harmonic-mean speedup >= 1x against a reference implementation; a 1 - 1/speedup rescaling puts it on a scale no other benchmark shares (criterion 1)',
    'benchmark_metadata.csv':                    "Epoch's benchmark metadata table (random_baseline, score_ceiling, superseded_by), not scores; read by the metadata pass",
    'eci_scores.csv':                            "Epoch Capabilities Index per model (eci, confidence interval), an aggregate over benchmarks, not a benchmark score",
    'edi_scores.csv':                            "Epoch Difficulty Index per benchmark, a derived quantity, not a score",
    'processed_data_for_eci.csv':                "Epoch's own long table of the scores feeding the ECI: the same numbers as the per-benchmark files, kept once",
    'btf3_external.csv':                         'pooled Brier/RPS loss with no published chance baseline: the floor cannot be derived',
    'chess_puzzles.csv':                         'Epoch internal evaluation; ingested from the live feed (epoch_live)',
    'ebr_bench.csv':                             'Epoch internal evaluation; ingested from the live feed (epoch_live)',
    'spireclimb.csv':                            'Epoch internal evaluation; ingested from the live feed (epoch_live)',
    'spireclimb_sts1_a20_heart.csv':             'Epoch internal evaluation; a setting of SpireClimb, whose main score the live feed carries',
    'spireclimb_sts2_a10.csv':                   'Epoch internal evaluation; a setting of SpireClimb, whose main score the live feed carries',
    'eci_benchmark_difficulties_and_slopes.csv': 'IRT parameters fitted by Epoch, downstream of this pipeline',
    'epoch_capabilities_index.csv':              "Epoch's ECI: an output downstream of this pipeline, not a benchmark",
    'furniture_assembly.csv':                    'Epoch internal evaluation; ingested from the live feed (epoch_live)',
    'frontiermath.csv':                          'FrontierMath Tiers 1-3 v1; ingested from the live feed (epoch_live), which pins the problem-set version',
    'frontiermath_erdos.csv':                    'Epoch internal evaluation; ingested from the live feed (epoch_live)',
    'frontiermath_tier_4.csv':                   'FrontierMath Tier 4 v1; ingested from the live feed (epoch_live)',
    'frontiermath_tier_4_v2.csv':                'FrontierMath Tier 4 v2; ingested from the live feed (epoch_live)',
    'frontiermath_tiers_1_3_v2.csv':             'FrontierMath Tiers 1-3 v2; ingested from the live feed (epoch_live)',
    'gpqa_diamond.csv':                          'Epoch internal evaluation; ingested from the live feed (epoch_live)',
    'math_level_5.csv':                          'Epoch internal evaluation; ingested from the live feed (epoch_live)',
    'mirrorcode.csv':                            'Epoch internal evaluation; ingested from the live feed (epoch_live)',
    'model_metadata.csv':                        "Epoch's model metadata table (date, organization, country, accessibility), not scores; read by the metadata pass",
    'mystery_game_puzzles.csv':                  'Epoch internal evaluation; ingested from the live feed (epoch_live)',
    'otis_mock_aime_2024_2025.csv':              'Epoch internal evaluation; ingested from the live feed (epoch_live)',
    'simpleqa_verified.csv':                     'Epoch internal evaluation; ingested from the live feed (epoch_live)',
    'swe_bench_verified.csv':                    'Epoch internal evaluation; ingested from the live feed (epoch_live)',
    'vending_bench_2_external.csv':              'end-of-year balance in dollars, not a proportion in [0, 1]',
    'webdev_arena_external.csv':                 'arena Elo score, not a proportion in [0, 1]',
}

# Column naming the harness / scaffold / agent framework, where Epoch publishes one. `Agent` is
# only taken where it names a framework; on OSWorld it labels the model run itself.
FILE_HARNESS_COLUMN = {
    'deepswe_external.csv':        'Harness',
    'exploitbench_external.csv':   'Harness',
    'frontiercode_external.csv':   'Harness',
    'frontierswe_external.csv':    'Harness',
    'gso_external.csv':            'Scaffold',
    'posttrainbench_external.csv': 'Scaffold',
    'terminalbench_external.csv':  'Agent',
}

# Column holding the published standard error, and its divisor, in the files that name it otherwise
# than "<score column> Standard Error" or "stderr". APEX-Agents publishes it in points on a score
# in [0, 1]; BlueprintBench 2's is that of the raw score, which the score read here rescales from the
# random baseline: (raw - 0.539) / 0.461. Not read: WeirdML v2's `Accuracy SE` (median 1.4e-4 on
# accuracies near 0.46, about a hundred times too small for a standard error of these runs; its unit
# is not documented).
FILE_STDERR_COLUMN = {
    'apex_agents_external.csv':       ('Pass@1 Standard Error', 100.0),
    'balrog_external.csv':            ('Average Standard error', 1.0),
    'blueprint_bench_2_external.csv': ('Raw score standard error', 0.461),
    'terminalbench_external.csv':     ('Accuracy SE', 1.0),
}
# Files whose score is clipped at 0 when the raw one falls below the baseline: such a row keeps no
# standard error, which would describe the raw score and not the 0 (user, 2026-12-22).
FILE_CLIPPED_AT_ZERO = frozenset({'blueprint_bench_2_external.csv'})

# Spellings of the column that links to the publication, in order of preference.
SOURCE_LINK_COLUMNS = ("Source link", "Source Link", "Source link (site from table)")

# Refusal-rate column of the files whose score counts a refused item as wrong, and the rate from
# which a run is left out (user, 2026-10-05): GeoBench's country accuracy treats a refused image as
# a miss, and its average score is taken over the answered images only, so neither measures the
# model on the full set. o3 at high effort refuses 18% of the images (country accuracy 0.60, against
# 0.74 at medium with no refusal), o4-mini 9-10%, Llama 3.2 90B Vision 7%; every other run 0%.
FILE_REFUSAL = {'geobench_external.csv': ('ACW Refusal', 0.05)}

# `METR version` of METR Time Horizons -> version. The rows with none are 1.0's: their values follow
# METR's benchmark_results_1_0.yaml.
METR_VERSIONS = {'METR-Horizon-v1.0': '1.0', 'METR-Horizon-v1.1': '1.1'}
# How the note of a ProofBench row starts when its score is of version 1.0.
PROOFBENCH_V1_0_NOTE = "ProofBench v1.0-era value; model absent from the v1.1 board"


def _metr_version(df: pandas.DataFrame) -> pandas.Series:
    """The version of each METR Time Horizons row.

    Raises:
        ValueError: a version METR_VERSIONS does not name.
    """
    column = df["METR version"]
    unknown = sorted(set(column.dropna()) - set(METR_VERSIONS))
    if unknown:
        raise ValueError(f"METR Time Horizons: unknown version(s) {unknown} (METR_VERSIONS)")
    return column.map(METR_VERSIONS).fillna("1.0")


def _proofbench_version(df: pandas.DataFrame) -> pandas.Series:
    """The version of each ProofBench row, read off its note: Epoch marks the scores of models
    absent from the 1.1 board, and every other row is on that board.

    Raises:
        ValueError: no row carries the mark. Reworded upstream, it would file every 1.0 score
            under 1.1 without a word.
    """
    earlier = df["Notes"].fillna("").str.startswith(PROOFBENCH_V1_0_NOTE)
    if not earlier.any():
        raise ValueError(f"ProofBench: no note starts with {PROOFBENCH_V1_0_NOTE!r}; read the notes "
                         "again, or retire the file from FILE_ROW_VERSION if 1.0 is gone")
    return earlier.map({True: "1.0", False: "1.1"})


# Where a row of MMLU comes from HELM Lite, whose "MMLU" is the mean of 5 of the 57 subjects.
HELM_LITE_URL = "crfm.stanford.edu/helm/lite"


def _mmlu_version(df: pandas.DataFrame) -> pandas.Series:
    """`HELM Lite` for the rows of Stanford's HELM Lite board, `full` for every other. HELM Lite
    averages 5 of the 57 subjects (abstract algebra, college chemistry, computer security,
    econometrics, US foreign policy: 514 questions out of 14,042; read on 2026-12-27 in the board's
    own data, crfm-helm-public/lite/benchmark_output/releases/v1.13.0/groups/mmlu.json).

    Raises:
        ValueError: no row links to HELM Lite: its scores would pass for full runs without a word.
    """
    lite = df["Source link"].fillna("").str.contains(HELM_LITE_URL, regex=False)
    if not lite.any():
        raise ValueError(f"MMLU: no row links to {HELM_LITE_URL}; read the links again, or retire "
                         "the file from FILE_ROW_VERSION if HELM Lite is gone")
    return lite.map({True: "HELM Lite", False: MMLU_FULL})


# Files that mix two versions of a benchmark, or a benchmark and a subset of it -> the version of
# each row, passed on with the score (`benchmark_version`): benchmark-forecasting reads the series
# as one, Multiaxis_ECI splits ProofBench (user, 2026-12-22) and MMLU (user, 2026-12-27).
FILE_ROW_VERSION = {'metr_time_horizons_external.csv': _metr_version,
                    'mmlu_external.csv': _mmlu_version,
                    'proofbench_external.csv': _proofbench_version}

# Those of them where a release may be scored on both, and the current version. A release scored on
# the current version keeps those rows only, whatever the effort of the others; a release scored on
# an earlier version only keeps them (user, 2026-12-22). METR Time Horizons: 1.1 grows the suite
# from 170 to 228 tasks and reads 0.04 lower on average on the nine releases scored on both, a gap
# accepted to keep the releases METR did not run again (most open-weights models).
FILE_VERSION = {'metr_time_horizons_external.csv': '1.1'}

# Effort sometimes hidden in the displayed `Name`: "Gemini 3 Flash Preview (High)".
EFFORT_RE = r"(?i)\((?:thinking,\s*)?(minimal|low|medium|high|x-high|xhigh|max|none)\)\s*$"

_both = sorted(set(FILE_SPEC) & set(FILE_SKIP))
if _both:
    raise ValueError(f"in both FILE_SPEC and FILE_SKIP: {_both}")


# Label when a file carries no `Source` column (Epoch's own aggregation).
SOURCE_LABEL = "EpochAI"


def _release(raw) -> tuple:
    """The release a machine name belongs to, whatever its effort: (base model, snapshot, pro)."""
    ident = split_name(strip_name(raw))
    return ident["base_model"], ident["snapshot"], ident["variant"] == "pro"


def translate(feed_dir: Path) -> Iterator[Record]:
    """One file = one benchmark; every row with a score and a `Model version` becomes a Record.

    Files in neither FILE_SPEC nor FILE_SKIP are reported and never ingested.
    """
    unrecognized, blank, skipped, refused, superseded = [], 0, 0, 0, 0
    for path in sorted((feed_dir / "epoch").glob("*.csv")):
        if path.name == "aliases.csv":  # the dictionary is not data
            continue
        if path.name in FILE_SKIP:
            skipped += 1
            continue
        if path.name not in FILE_SPEC:
            unrecognized.append(path.name)
            continue
        bench, score_col, divisor = FILE_SPEC[path.name]
        df = pandas.read_csv(path, low_memory=False)
        score = pandas.to_numeric(df[score_col], errors="coerce") / divisor
        if path.name in FILE_STDERR_COLUMN:
            col, se_divisor = FILE_STDERR_COLUMN[path.name]
            se = pandas.to_numeric(df[col], errors="coerce") / se_divisor
            if path.name in FILE_CLIPPED_AT_ZERO:
                se = se.where(score > 0)
        else:
            se = next((df[c] for c in (f"{score_col} Standard Error", "stderr") if c in df.columns),
                      None)
        if "Name" in df.columns:
            effort = (df["Name"].astype(str).str.extract(EFFORT_RE, expand=False).str.lower()
                      .str.replace("x-high", "xhigh", regex=False).fillna(""))
        else:
            effort = pandas.Series("", index=df.index)
        harness_col = FILE_HARNESS_COLUMN.get(path.name)
        harness = (df[harness_col].fillna("").astype(str).str.strip()
                   if harness_col and harness_col in df.columns else pandas.Series("", index=df.index))
        meta_cols = {k: df[c] for k, c in (("publication_date", "Release date"),
                                           ("training_flop", "Training compute (FLOP)"))
                     if c in df.columns}
        label = (df["Source"].fillna("").astype(str).str.strip() if "Source" in df.columns
                 else pandas.Series("", index=df.index))
        link_col = next((c for c in SOURCE_LINK_COLUMNS if c in df.columns), None)
        url = (df[link_col].fillna("").astype(str).str.strip() if link_col
               else pandas.Series("", index=df.index))
        notes = (df["Notes"].fillna("").astype(str) if "Notes" in df.columns
                 else pandas.Series("", index=df.index))
        if path.name in FILE_REFUSAL:
            col, cap = FILE_REFUSAL[path.name]
            out = pandas.to_numeric(df[col], errors="coerce").fillna(0.0) >= cap
            refused += int((out & score.notna()).sum())
            score = score.where(~out)
        version = (FILE_ROW_VERSION[path.name](df) if path.name in FILE_ROW_VERSION
                   else pandas.Series("", index=df.index))
        if path.name in FILE_VERSION:
            current = FILE_VERSION[path.name]
            if not (version == current).any():
                raise ValueError(f"{path.name}: no row at version {current!r}, the one kept")
            release = df["Model version"].map(_release)
            is_current = (version == current) & score.notna()
            out = release.isin(set(release[is_current])) & (version != current)
            superseded += int((out & score.notna()).sum())
            score = score.where(~out)
        for i, raw in df["Model version"].items():
            if pandas.isna(score[i]):
                continue
            if pandas.isna(raw):  # a score without a model name: set aside and counted
                blank += 1
                continue
            yield Record(raw, bench, score[i], se[i] if se is not None else "",
                         effort[i], harness[i], {k: v[i] for k, v in meta_cols.items()},
                         label[i] or SOURCE_LABEL, url[i],
                         hybrid_mode(raw, CLAUDE_HYBRID_BASES, notes[i]), version[i])
    log.info("epoch: %d row(s) dropped for a blank `Model version`, %d file(s) skipped, "
             "%d run(s) left out for refusing too many items (FILE_REFUSAL), %d for an earlier version "
             "of a benchmark whose current one scored the release (FILE_VERSION)", blank, skipped,
             refused, superseded)
    for name in unrecognized:
        log.warning("epoch: ? %s: in neither FILE_SPEC nor FILE_SKIP", name)
