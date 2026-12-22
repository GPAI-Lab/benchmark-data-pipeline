# evals/: the lab's own benchmark runs

Scores no public feed carries, measured by the lab when a forecasting model needs them (the first
ones fill the cells of Multiaxis_ECI's data wishlist that best separate the modes of its K=4
flagship). They enter the pipeline as the feed `gpai_runs`, like any other source.

## What a run publishes

`0_input/feed/gpai_runs/runs/<run_id>/`, one folder per run (`<YYYYMMDD>_<model>_<regime>_<benchmarks>`):

| File | Content |
|---|---|
| `manifest.json` | the protocol (reference, template, parser, shuffle, scoring), request parameters, model id returned by the API, dataset URL and sha256, software versions and the script's sha256, token counts, the results per benchmark (score, clustered stderr, score per epoch, stop reasons, unparsed answers), the run's history and audit notes, and the sha256 of the other files |
| `samples.csv` | one row per question and epoch: record id, target and parsed answer, correct, stop reason, refusal category, tokens, whether the model reasoned visibly, the completion's length and sha256, message and request ids, start time. **No question or completion text.** |
| `transcripts.zip` | the full log, one JSON line per call with the completion, behind GPQA's published password (`deserted-untie-orchid`), first line the canary strings of the datasets that have one (GPQA, LAB-Bench) |

`0_input/feed/gpai_runs/scores.csv` holds one row per (model, benchmark, run): `model` is the
pipeline's machine name (`claude-sonnet-5_none`), `score` the mean over questions and epochs,
`stderr` the standard deviation of the per-question means over the square root of the number of
questions (clustered by question, so it counts item sampling, not only the model's), with
`n_items`, `n_epochs` and `run_id`. `tests/test_gpai_runs.py` recomputes every row from the run's
`samples.csv` and checks the manifest's hashes.

**Why the transcripts are zipped.** GPQA's and LAB-Bench's authors ask that their questions never
appear in plain text online, and completions quote them. The archive follows their own practice for the dataset
(a password-protected zip whose password is published, plus a canary string), which keeps the
log out of web crawls without hiding it from a reader.

## Protocols

`rand_protocol.py`: the biology and chemistry benchmarks of the `rand` feed (GPQA Main / Diamond
Biology / Chemistry, WMDP Biology / Chemistry, LAB-Bench LitQA2 / Protocol / SeqQA / Cloning,
MMLU and MMLU-Pro Biology / Chemistry) under RAND's protocol (RR-A3797-1, Dev et al. 2025,
chapter 2 and appendices B and D), so that a new row is on the same footing as RAND's:

- inspect_ai's `multiple_choice()` single-answer template, verbatim, and its answer parser
  (commit `ccdc03f`): no chain-of-thought instruction, no few-shot examples;
- the choices shuffled, per question and epoch (`random.Random(f"{record_id}|{epoch}")`);
- provider defaults for every sampling parameter; `max_tokens` 64,000 by default since 2026-11-23, thinking included (16,000 for the earlier campaigns; `--max-tokens` sets it, streamed above 16,000); cut calls are run again at a larger budget anyway, so starting at 64,000 saves the tokens of the first, cut attempt (user, 2026-11-23; use a smaller budget only for a run whose cut calls will not be run again); RAND's Inspect default is not stated;
- unparseable answers scored incorrect; refusals and answers cut at `max_tokens` are not scored
  (see below);
- one departure from Inspect's parser, for answers that are unambiguous but that it misses: the
  template's `$` copied literally (`ANSWER: $D`, which Claude Sonnet 4.6 writes in about a quarter
  of its MMLU answers) a final `<answer>D</answer>` tag with no ANSWER line, and an ANSWER line glued to a visible
  `</think>` tag (both Claude Opus 5, which writes such tags with thinking disabled).
  Scoring those as wrong would measure a formatting habit. The strict Inspect score stays in the
  manifest (`score_inspect_strict`, `n_normalised`) and in `samples.csv` (`answer_strict`);
- several epochs where RAND ran one: the mean has the same expectation with less sampling noise;
- RAND's subsets, checked against its question counts at load time. Every file is pinned (URL at
  a fixed revision, sha256). MMLU's "college-level" subjects of RAND's appendix B are in fact
  `high_school_biology` + `virology` (536) and `high_school_chemistry` (230), all three splits:
  only those match RAND's counts.

**Commonsense benchmarks (campaign of 2026-11-12).** The same template, parser and shuffle also
run OpenBookQA (test, 500), ARC AI2 (ARC-Challenge test, 1,172), HellaSwag (validation, 10,042),
PIQA (validation, 1,838) and WinoGrande (xl validation, 1,267), on which no model released after
2024 had a score; one epoch, since the sets are large. They are not RAND's benchmarks, and older
rows of these benchmarks in other feeds were mostly measured few-shot or by log-likelihood, not
with this template. GSM8K (test, 1,319), whose answer is a number, uses the prompt of
inspect_evals' `gsm8k` task (commit `50b8b19`: "step by step", the answer on a last `ANSWER:`
line) with no few-shot example, so the model reasons in its visible answer whatever the thinking
regime. Its answer is read on the last `ANSWER:` line and counts when the target is one of the
numbers written there (`225 minutes (3 hours and 45 minutes)`, `6th place`, `2:00 PM`);
Inspect's `match(numeric=True)`, which takes the last number of the completion, stays in the
manifest as `score_inspect_strict`. Reading the wrong answers of the strongest runs shows label
noise on all six (wrong or ambiguous gold answers; on HellaSwag nearly all in its ActivityNet
half): about 1 point of each score, so a practical ceiling near 0.98-0.99. The published gold
labels are kept, as every other score of these benchmarks uses them.

**TriviaQA (campaign of 2026-11-18, 19 runs).** Closed-book TriviaQA, whose last
published frontier score dates from July 2023, has a protocol of its own (`TRIVIAQA_TEMPLATE`,
`parse_text`): a fixed random draw of 2,000 of the 7,993 questions of the validation split of
`rc.wikipedia.nocontext`, the "Wiki validation subset" of the filtered dev set on which the Llama 2
paper reports the series' best score (user, 2026-11-18: a quarter of the cost, about 0.7 point of
standard error); zero-shot, the answer on an `ANSWER:` line, normalised as TriviaQA's official script does.
The score accepts an answer that contains one of the question's aliases as whole words (user,
2026-11-18); exact match, the metric of the published rows, stays in the manifest as
`score_inspect_strict`. The aliases are short ("crawford", "colorado", "george") and a chat
model answers in full ("Joan Crawford", "Colorado River", "King George III"): on the pilot
(first 100 questions) exact match costs about 10 points at every level (Claude Opus 5.5 at max
effort 0.87 against 0.98, Haiku 5.5 without thinking 0.77 against 0.84), where the few-shot
examples of the published rows taught their completion models the short form. An answer of more
than 12 words is not searched for an alias: it hedges between candidates or explains.
Nineteen runs, one epoch: Claude Haiku 4.5 and 5.5, Sonnet 4.6, 5 and 5.5, Opus 4.5 to 5.5 and Fable
5.2, without thinking where the API allows it, with a few efforts beside (0.878 to 0.967; exact match 0.81 to
0.91). Thinking adds little except on Haiku 5.5. Claude Sonnet 4.5 is no longer served (404). The
questions the four strongest runs all miss put the practical ceiling near 0.97-0.98: references
longer than the answer, number words, references no longer true.

**High-effort runs (campaign of 2026-11-23, 7 runs).** The lab's earlier runs on the biology and chemistry family were mostly at effort `none` or `low`, the only 2026 source on these benchmarks; this campaign reran them at high effort under the same protocol, with `max_tokens` 32,000: the four GPQA subsets for Claude Fable 5.2, Opus 5, Opus 4.8 and Opus 4.6 at high and Sonnet 5.5 at xhigh (two epochs for the first two and Sonnet, one for the Opus 4.x), and Sonnet 5.5 at high on WMDP Chemistry, MMLU Pro Biology / Chemistry and LAB-Bench Protocol / Cloning. LAB-Bench SeqQA was dropped after its pilot (a quarter of the answers cut at 32,000 tokens, about $95 for the benchmark) and LitQA2 left out (flat near 0.40 without literature access). The scores range from 0.79 to 0.98 on GPQA (Fable 5.2 0.978 on Diamond Chemistry) and gain 5 to 14 points over the lower-effort runs on chemistry, less on biology. Opus 4.6 at high reasons longest: 46 of its 373 answers were cut at 32,000 tokens and 20 again at 64,000. Sonnet 5.5's safety layer refuses 48 of the 408 WMDP Chemistry questions even after two retries. A spend guard counted every call of the campaign's logs, superseded retries included, against a $300 cap; the campaign cost $228.70.

**LAB-Bench SeqQA at medium effort (2026-11-23).** SeqQA asks for sequence work (open reading frames, restriction sites, primers) that, without tools, the model must do in its reasoning, so its score depends strongly on the effort: on the first 20 questions Claude Sonnet 5.5 gives up at medium and guesses (0.30) but gets 13 right at high, while Sonnet 4.6, Opus 4.8, Sonnet 5 and Haiku 5.5 at medium all work the sequences out, at $0.18 to $0.48 per question for the first three. Claude Haiku 5.5 at medium was run in full (0.879, the best SeqQA score so far, against 0.835 at low and 0.713 without thinking). Rows of this benchmark at different efforts are not comparable; the `reasoning_level` column of the views tells them apart.

**SeqQA, more intermediate points (2026-11-24).** Claude Sonnet 5 at medium scores 0.882 (0.714 without thinking). The late-2025 models, which do not support adaptive thinking, ran with a 16,000-token thinking budget (regime `16K`, as RAND ran Claude 3.7 Sonnet): Claude Opus 4.5 scores 0.855 and Claude Haiku 4.5 0.605, no better than without thinking (0.600). In the views a budget run shows at a level (`config.BUDGET_LEVELS`: low from 1,000 tokens, medium from 4,000, high from 16,000, xhigh from 32,000), or at its model's default effort when the model also takes one (Opus 4.5: high). A run where the model gives up and guesses, as Sonnet 5.5 does at medium, is not packaged.

A call refused by the API's safety layer can be run again (`run --retry-refusals N`, up to N
times each until it is answered; every attempt is kept in `<log>.superseded.jsonl`). In this
campaign the refusals did not yield: the same questions were refused five more times in every
run concerned (HellaSwag row 6425 for Sonnet 5.5 and Opus 5.5, WinoGrande rows 401 and 402 for
Haiku 5.5 and Opus 4.8).

Where the reproduction is less certain (kept in each manifest under `protocol.notes`): RAND wrote
its own LAB-Bench formatting without publishing it (here the ideal answer plus the distractors,
the protocol above the question for ProtocolQA), and it reports using Inspect's existing MMLU and
MMLU-Pro tasks, whose current versions read the test split only and cap answers at a few tokens
without chain of thought; the appendix-D template is used for them too.

**Calls without an answer: refusals and cut answers.** The API's safety layer can decline a
question (`stop_reason: refusal`, with a category), a long reasoning can run into the
`max_tokens` budget (`stop_reason: max_tokens`), and a call can end normally with no answer the
parser can read, nearly always because the model declined in writing. None is an answer, so none
is scored wrong (user, 2026-10-15, for cut answers: a budget is a measurement setting, not the
model's capability; 2026-12-22, for calls with no readable answer: whether a refusal is flagged or
written out depends on the provider's safety layer). Until 2026-12-22 the third kind, 254 of the
348,950 calls, was scored wrong. Refusals depend on the question, not on the draw (Claude Sonnet 5 refuses 95% of
the WMDP Biology questions it ever refuses in every epoch, whatever the order of the choices),
and they fall on harder questions than average (Claude Haiku 4.5, whose calls the API never blocks,
scores 0.81 on those and 0.85 on the others), so "answered questions only" would be biased
upwards too. A call without an answer is treated as missing and gets the score the model is
expected to earn on that question (`impute_missing`; the `credit` and `imputation` columns of
`samples.csv`):

- `own`: when the run finished the same question in other epochs, its mean score there;
- `rasch` otherwise: a Rasch model with fixed item difficulties, taken from every other
  published run on the benchmark, and the model's level fitted on the run's answers to it.

Checked on the cut calls only, those later run again with a larger budget (16,000 to 32,000 tokens for
Sonnet and Opus, 32,000 to 64,000 for Haiku 5.5 at max effort; 165 finished): the imputation
stays within a few points of the scores measured, where scoring the cut calls wrong is off by
0.4 to 0.8. A forced answer would score less (about 0.30 on the 25 cut answers read by hand,
against 0.40 measured with more budget): the imputation targets the capability, since the cut
is the budget's. A variant fitting the level on the long answers only did better on cuts
simulated at 2,000-4,000 tokens but worse at 8,000 and above, where real cuts happen, and was
dropped (2026-10-16).

The manifest keeps
RAND's score (`score_refusals_wrong`, missing = wrong), the refusal and cut shares, the number of
calls with no readable answer (`n_unanswered`) and of missing calls in all (`n_missing`), the fitted
shift, and the list of cut calls (`protocol.truncated_calls`), which `run` and `package` also
print. Cut calls are best run again with a larger budget (`run --retry-truncated --max-tokens
32000`, the new rows replace the cut ones and the old rows go to `<log>.superseded.jsonl`). A cell
where more than 30% of the calls have no answer would rest mostly on the imputation: it is
reported under `excluded_from_scores` and left out of `scores.csv` (`MAX_MISSING_SHARE`); Claude
Sonnet 5 on WMDP Biology is one. Since the difficulties come from the other runs, `package` is run
again on every run with missing calls once all runs of a campaign are in. `rescore <run_id> ...
--reason "..."` does the same from `samples.csv`, for runs whose raw log is gone or after a change
of the scoring rule; it too has to go over every run with missing calls, not only those the change
touches directly, and it writes the date and the reason in the manifest (`rescored`).

The model's regime is the suffix of the pipeline's name grammar: `none` sends thinking disabled,
an effort level (`low` ... `max`) sends adaptive thinking at that effort, `<N>K` a thinking budget
of N thousand tokens.

## Reproduce a run, or run a new one

```bash
export ANTHROPIC_API_KEY=...        # never committed; evals/raw/ and evals/.cache/ are gitignored
uv run evals/rand_protocol.py run --model claude-sonnet-5 --regime none --epochs 4 \
    --bench "GPQA Main Chemistry" --bench "GPQA Diamond Chemistry" \
    --out evals/raw/20261014_claude-sonnet-5_none_gpqa-chemistry.jsonl
uv run evals/rand_protocol.py package evals/raw/20261014_claude-sonnet-5_none_gpqa-chemistry.jsonl \
    --run-id 20261014_claude-sonnet-5_none_gpqa-chemistry --model claude-sonnet-5 --regime none \
    [--notes notes.json]            # history / audit notes merged into the manifest
.venv/bin/python -m benchmark_data build && .venv/bin/pytest -q
```

`run` downloads the datasets itself and checks their sha256, pins its dependencies
(`anthropic`, `pandas`, `pyarrow`, PEP 723 header), and is resumable: rerunning the same command retries only
the calls missing from the log. Sampling is at the provider's default temperature, so a rerun
reproduces the score within its stderr, not answer for answer; the recorded transcripts are the
reference. A model the API no longer serves cannot be rerun at all, which is why the full log is
kept.

Before packaging, read the wrong answers: an API error, a refusal, a completion cut by
`max_tokens` or an answer the parser missed is a measurement problem, not a model error. Note
what was checked in the manifest (`--notes`, key `audit`).
