"""Each feed's translate() on a minimal synthetic feed: the Records it yields, and what it skips."""

import json

import pandas
import pytest

from benchmark_data import config
from benchmark_data.sources import epoch_live, epoch_zip, gpai_runs, kaggle, rand, seal


def _epoch_file():
    """A FILE_SPEC entry with a unit divisor and no harness column, for a synthetic CSV."""
    for name, (bench, col, divisor) in epoch_zip.FILE_SPEC.items():
        if divisor == 1.0 and name not in epoch_zip.FILE_HARNESS_COLUMN:
            return name, bench, col
    raise AssertionError("no simple FILE_SPEC entry")


def test_epoch_zip_reads_score_effort_meta_and_source(tmp_path):
    name, bench, col = _epoch_file()
    d = tmp_path / "epoch"
    d.mkdir()
    pandas.DataFrame({
        "Model version": ["m-1_high", "m-2", None, "m-3"],
        col: [0.5, 0.25, 0.1, None],
        "Name": ["M 1 (high)", "M 2 (x-high)", "", "M 3"],
        "Release date": ["2025-01-01", "2025-02-02", "", ""],
        "Source": ["Paper A", "", "", ""],
        "Source link": ["https://a", "", "", ""],
    }).to_csv(d / name, index=False)
    (d / "aliases.csv").write_text("raw_name\n")
    recs = list(epoch_zip.translate(tmp_path))
    assert [r.raw_name for r in recs] == ["m-1_high", "m-2"], "blank name and blank score dropped"
    a, b = recs
    assert (a.benchmark, a.score, a.effort, a.source_label, a.source_url) == (
        bench, 0.5, "high", "Paper A", "https://a")
    assert a.meta["publication_date"] == "2025-01-01"
    assert b.effort == "xhigh" and b.source_label == epoch_zip.SOURCE_LABEL and b.source_url == ""


def test_epoch_zip_ignores_skipped_files_and_reports_unknown_ones(tmp_path, caplog):
    d = tmp_path / "epoch"
    d.mkdir()
    (d / next(iter(epoch_zip.FILE_SKIP))).write_text("a,b\n1,2\n")
    (d / "mystery_external.csv").write_text("a,b\n1,2\n")
    assert list(epoch_zip.translate(tmp_path)) == []
    assert "mystery_external.csv" in caplog.text


def test_epoch_zip_reads_the_named_stderr_and_link_columns(tmp_path):
    d = tmp_path / "epoch"
    d.mkdir()
    pandas.DataFrame({"Model version": ["m-1"], "Pass@1 score": [0.5],
                      "Pass@1 Standard Error": [5.0], "Source link": ["https://a"],
                      }).to_csv(d / "apex_agents_external.csv", index=False)
    pandas.DataFrame({"Model version": ["m-1"], "Accuracy mean": [0.4], "Accuracy SE": [0.03],
                      "Source Link": ["https://b"]}).to_csv(d / "terminalbench_external.csv",
                                                            index=False)
    # BlueprintBench 2's error is the raw score's; a row clipped at 0 keeps none.
    pandas.DataFrame({"Model version": ["m-1", "m-2"], "Score": [0.5, 0.0],
                      "Raw score": [0.77, 0.4], "Raw score standard error": [0.00922, 0.02],
                      }).to_csv(d / "blueprint_bench_2_external.csv", index=False)
    blueprint = {r.raw_name: r for r in epoch_zip.translate(tmp_path)
                 if r.benchmark == "BlueprintBench 2"}
    assert blueprint["m-1"].stderr == pytest.approx(0.02)
    assert pandas.isna(blueprint["m-2"].stderr)
    recs = {r.benchmark: r for r in epoch_zip.translate(tmp_path)}
    apex, terminal = recs["APEX-Agents"], recs["Terminal Bench 2.0"]
    assert (apex.score, apex.stderr, apex.source_url) == (0.5, pytest.approx(0.05), "https://a")
    assert (terminal.score, terminal.stderr, terminal.source_url) == (0.4, 0.03, "https://b")


def test_epoch_zip_keeps_an_earlier_version_only_where_the_current_one_is_missing(tmp_path):
    d = tmp_path / "epoch"
    d.mkdir()
    now, old = "METR-Horizon-v1.1", "METR-Horizon-v1.0"
    rows = [("m-2025-01-01", 0.30, now), ("m-2025-01-01_16K", 0.40, None),  # another effort
            ("m-2024-01-01", 0.20, None),                                  # another snapshot
            ("old", 0.10, old), ("both", None, now), ("both_high", 0.50, old)]
    frame = pandas.DataFrame(rows, columns=["Model version", "average_score", "METR version"])
    path = d / "metr_time_horizons_external.csv"
    frame.to_csv(path, index=False)
    assert [(r.raw_name, r.score, r.benchmark_version) for r in epoch_zip.translate(tmp_path)] == [
        ("m-2025-01-01", 0.3, "1.1"), ("m-2024-01-01", 0.2, "1.0"), ("old", 0.1, "1.0"),
        ("both_high", 0.5, "1.0")]
    # A new version upstream stops the build instead of being taken for an earlier one, on every
    # row or on one.
    for versions in ("METR-Horizon-v2.0", [now, None, None, old, now, "METR-Horizon-v2.0"]):
        frame.assign(**{"METR version": versions}).to_csv(path, index=False)
        with pytest.raises(ValueError, match="unknown version"):
            list(epoch_zip.translate(tmp_path))
    frame.assign(**{"METR version": old}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="no row at version '1.1'"):
        list(epoch_zip.translate(tmp_path))


def test_epoch_zip_marks_the_mmlu_scores_of_helm_lite(tmp_path):
    """HELM Lite's MMLU is 5 of the 57 subjects: its rows carry the version `HELM Lite`, every
    other `full`; a file where no row links to HELM Lite any more stops the build."""
    d = tmp_path / "epoch"
    d.mkdir()
    path = d / "mmlu_external.csv"
    head = "Model version,EM,Name,Source,Source link,Notes\n"
    lite = "a-1,0.7,A,Stanford CRFM Leaderboard,https://crfm.stanford.edu/helm/lite/latest/#/leaderboard/mmlu,\n"
    full = "b-1,0.8,B,B Technical Report,https://arxiv.org/abs/1,\nc-1,0.6,C,,,\n"
    path.write_text(head + lite + full)
    assert [(r.benchmark, r.benchmark_version) for r in epoch_zip.translate(tmp_path)] == [
        ("MMLU", "HELM Lite"), ("MMLU", "full"), ("MMLU", "full")]
    path.write_text(head + full)
    with pytest.raises(ValueError, match="MMLU"):
        list(epoch_zip.translate(tmp_path))


def test_epoch_zip_reads_the_proofbench_version_off_the_note(tmp_path):
    d = tmp_path / "epoch"
    d.mkdir()
    earlier = epoch_zip.PROOFBENCH_V1_0_NOTE + " (vals.ai re-grade 2026-08-14) and not re-run."
    regraded = "ProofBench v1.1 re-grade: [...] Not comparable to v1.0-era values."
    frame = pandas.DataFrame({"Model version": ["m-1", "m-2", "m-3"], "Accuracy": [0.5, 0.6, 0.7],
                              "Notes": [earlier, regraded, None]})
    path = d / "proofbench_external.csv"
    frame.to_csv(path, index=False)
    recs = list(epoch_zip.translate(tmp_path))
    assert {r.benchmark for r in recs} == {"ProofBench"}
    assert [r.benchmark_version for r in recs] == ["1.0", "1.1", "1.1"]
    # A reworded mark would file every 1.0 score under 1.1: the build stops instead.
    frame.assign(Notes="v1.0 value").to_csv(path, index=False)
    with pytest.raises(ValueError, match="ProofBench"):
        list(epoch_zip.translate(tmp_path))


def test_a_benchmark_of_one_version_names_none(tmp_path):
    d = tmp_path / "epoch"
    d.mkdir()
    pandas.DataFrame({"Model version": ["m-1"], "Score": [0.5]}).to_csv(
        d / "arc_agi_external.csv", index=False)
    assert [r.benchmark_version for r in epoch_zip.translate(tmp_path)] == [""]
    versioned = set(epoch_zip.FILE_ROW_VERSION)
    assert set(epoch_zip.FILE_VERSION) <= versioned <= set(epoch_zip.FILE_SPEC)


def test_the_committed_feed_states_the_version_of_every_mixed_file():
    """ProofBench: 35 scores of 1.0 and 50 of 1.1 in the feed of 2026-12-15; no release on both,
    which the one-row-per-model table and Multiaxis_ECI's split rest on."""
    recs = [r for r in epoch_zip.translate(config.FEED_DIR) if r.benchmark == "ProofBench"]
    releases = {v: {epoch_zip._release(r.raw_name) for r in recs if r.benchmark_version == v}
                for v in ("1.0", "1.1")}
    assert {r.benchmark_version for r in recs} == set(releases)
    assert not releases["1.0"] & releases["1.1"]


def test_epoch_live_guards_the_problem_set_version(tmp_path):
    task, (bench, prefix) = next((t, v) for t, v in epoch_live.LIVE_TASK_SPEC.items() if v[1])
    d = tmp_path / "epoch_live"
    d.mkdir()
    frame = pandas.DataFrame({
        "task": [task, task], "model": ["m-1", "m-2"], "mean_score": [0.2, 0.4],
        "Best score (across scorers)": [0.3, 0.4],
        "stderr": [0.01, 0.02], "task version": [prefix + "x", prefix + "x"],
        "Version release date": ["2025-01-01", "2025-01-02"], "log viewer": ["https://log/1", ""],
    })
    frame.to_csv(d / "epoch_live_benchmarks.csv", index=False)
    recs = list(epoch_live.translate(tmp_path))
    assert [(r.raw_name, r.benchmark, r.score, r.source_url) for r in recs] == [
        ("m-1", bench, 0.3, "https://log/1"), ("m-2", bench, 0.4, "")]
    # The published stderr goes with `mean_score`: m-1's scorers disagree, so it loses it.
    assert [r.stderr for r in recs][1] == 0.02
    assert pandas.isna(recs[0].stderr)
    frame.loc[0, "task version"] = "other-set"
    frame.to_csv(d / "epoch_live_benchmarks.csv", index=False)
    with pytest.raises(ValueError):
        list(epoch_live.translate(tmp_path))


def test_kaggle_strips_default_tag_and_converts_the_interval(tmp_path):
    d = tmp_path / "kaggle"
    d.mkdir()
    for board in kaggle.KAGGLE_SPEC:
        (d / kaggle.board_filename(board)).write_text(json.dumps({"rows": []}))
    board, bench = next(iter(kaggle.KAGGLE_SPEC.items()))
    (d / kaggle.board_filename(board)).write_text(json.dumps({"rows": [
        {"modelVersionSlug": "m-1-default", "taskResults": [
            {"result": {"numericResult": {"value": 0.6, "hasConfidenceInterval": True,
                                          "confidenceInterval": 0.196}}}]},
        {"modelVersionSlug": "m-2", "taskResults": [{"result": {"numericResult": {}}}]},
    ]}))
    recs = list(kaggle.translate(tmp_path))
    assert len(recs) == 1
    r = recs[0]
    assert (r.raw_name, r.benchmark, r.score, r.harness) == ("m-1", bench, 0.6, kaggle.HARNESS)
    assert r.stderr == pytest.approx(0.1)
    assert board in r.source_label and r.source_url == kaggle.BOARD_URL.format(board)


def test_kaggle_leaves_simpleqa_verified_to_epoch(tmp_path, caplog):
    d = tmp_path / "kaggle"
    d.mkdir()
    result = {"numericResult": {"value": 0.6}}
    row = {"modelVersionSlug": "m-1", "taskResults": [{"result": result}]}
    for board in [*kaggle.KAGGLE_SPEC, *kaggle.KAGGLE_SKIP]:
        (d / kaggle.board_filename(board)).write_text(json.dumps({"rows": [row]}))
    assert {r.benchmark for r in kaggle.translate(tmp_path)} == {"MMLU", "MMLU-Pro"}
    assert not caplog.records  # set aside with a reason, so not reported as unknown


def test_rand_melts_the_wide_table_and_skips_human_rows_and_na(tmp_path):
    d = tmp_path / "rand"
    d.mkdir()
    pandas.DataFrame({
        "Model": ["Human Baseline Description", "Human Baseline Score (%)", "GPT X", "Model Y"],
        "Bio: BenchA": ["experts", "80", "50", "N/A"],
        "Chem: BenchB": ["", "", "N/A", "12.5"],
    }).to_csv(d / "rand_benchmark_scores.csv", index=False)
    recs = list(rand.translate(tmp_path))
    assert sorted((r.raw_name, r.benchmark, r.score) for r in recs) == [
        ("GPT X", "BenchA", 0.5), ("Model Y", "BenchB", 0.125)]
    assert recs[0].source_url == rand.SOURCE_URL



def test_gpai_runs_yields_one_record_per_row_with_its_run(tmp_path):
    d = tmp_path / "gpai_runs"
    d.mkdir()
    pandas.DataFrame({
        "model": ["m_none"], "benchmark": ["BenchA"], "score": [0.67], "stderr": [0.03],
        "n_items": [183], "n_epochs": [4], "run_id": ["20261014_m_none_bencha"],
    }).to_csv(d / "scores.csv", index=False)
    [r] = list(gpai_runs.translate(tmp_path))
    assert (r.raw_name, r.benchmark, r.score, r.stderr) == ("m_none", "BenchA", 0.67, 0.03)
    assert "20261014_m_none_bencha" in r.source_label and "4 epochs x 183" in r.source_label
    assert r.source_url.endswith("/runs/20261014_m_none_bencha")

def _seal_page(entries):
    payload = json.dumps({"entries": entries})
    return ('<html><script>self.__next_f.push([1,"'
            + payload.replace('"', '\\"') + '"])</script></html>')


def test_seal_entries_reads_the_streaming_chunks_not_the_table():
    entries = [{"model": "Opus X", "score": 42.5, "version": ""}, {"model": "GPT Y", "score": 7}]
    html = _seal_page(entries) + "<table><tr><td>stale</td></tr></table>"
    assert seal.seal_entries(html) == entries
    assert seal.seal_entries("<html>nothing</html>") == []


def test_seal_entries_picks_the_labelled_table():
    full = [{"model": f"M{i}", "score": 90} for i in range(3)]
    hard = [{"model": "M0", "score": 50}, {"model": "M1", "score": 40}]
    payload = json.dumps([{"key": "full", "label": "Board Full", "entries": full},
                          {"key": "hard", "label": "Board HARD", "entries": hard}])
    html = ('<html><script>self.__next_f.push([1,"' + payload.replace('"', '\\"')
            + '"])</script></html>')
    assert seal.seal_entries(html) == full                    # the largest table by default
    assert seal.seal_entries(html, "Board HARD") == hard
    assert seal.seal_entries(html, "Board Other") == []


def test_seal_entries_reads_several_labelled_tables_together():
    """A board split into variants (AudioMultiChallenge's text and audio tables) is their union;
    one missing label empties it, so a renamed table is seen and never half-read."""
    text = [{"model": "a", "score": 50}, {"model": "b", "score": 40}]
    audio = [{"model": "c", "score": 30}]
    payload = json.dumps({"variants": [
        {"key": "text", "label": "Text Output", "entries": text},
        {"key": "audio", "label": "Audio Output", "entries": audio}]})
    html = ('<html><script>self.__next_f.push([1,"' + payload.replace('"', '\\"')
            + '"])</script></html>')
    assert [json.loads(x) for x in seal.table_labels(html)] == ["Text Output", "Audio Output"]
    assert seal.seal_entries(html) == text                    # the largest table by default
    assert seal.seal_entries(html, ("Text Output", "Audio Output")) == text + audio
    assert seal.seal_entries(html, ("Text Output", "Renamed")) == []


def test_seal_translate_scales_scores_and_skips_unknown_boards(tmp_path, caplog):
    d = tmp_path / "seal"
    d.mkdir()
    # a board read from its single table (those of SEAL_TABLE need their labelled tables)
    slug, bench = next((k, v) for k, v in seal.SEAL_SPEC.items() if k not in seal.SEAL_TABLE)
    (d / f"{slug}.html").write_text(_seal_page([{"model": "Opus X", "score": 42.5},
                                                {"model": "No score", "score": None}]))
    (d / "unknown_board.html").write_text(_seal_page([{"model": "Z", "score": 1}]))
    recs = list(seal.translate(tmp_path))
    assert [(r.raw_name, r.benchmark, r.score) for r in recs] == [("Opus X", bench, 0.425)]
    assert recs[0].source_url == seal.BOARD_URL.format(slug)
    assert "unknown_board" in caplog.text


def test_seal_translate_demands_the_pages(tmp_path):
    (tmp_path / "seal").mkdir()
    with pytest.raises(FileNotFoundError):
        list(seal.translate(tmp_path))


def test_epoch_cyber_reads_the_long_table_and_reports_unknown_benchmarks(tmp_path, caplog):
    from benchmark_data.sources import epoch_cyber
    d = tmp_path / "epoch_cyber"
    d.mkdir()
    bench = next(iter(epoch_cyber.CYBER_SPEC))
    pandas.DataFrame({
        "model_id": ["cyb_A", "cyb_B", "cyb_C"], "benchmark_id": ["cb1", "cb1", "cb9"],
        "performance": [0.25, None, 0.5], "benchmark": [bench, bench, "Mystery Range"],
        "Model": ["Model A", "Model B", "Model C"], "model_group": ["A", "B", "C"],
        "date": ["2025-01-01", "2025-02-01", "2025-03-01"],
    }).to_csv(d / epoch_cyber.FILE, index=False)
    recs = list(epoch_cyber.translate(tmp_path))
    assert [(r.raw_name, r.benchmark, r.score) for r in recs] == [("Model A", bench, 0.25)]
    assert recs[0].meta == {"publication_date": "2025-01-01"}
    assert recs[0].source_url == epoch_cyber.SOURCE_URL
    assert "Mystery Range" in caplog.text


def test_cybench_site_scales_percentages_and_labels_subsets(tmp_path):
    from benchmark_data.sources import cybench_site
    d = tmp_path / "cybench_site"
    d.mkdir()
    pandas.DataFrame({"Model": ["Model A ⁶", "Model B"], "Count": [35, 40],
                      "End-to-End % Solved": [96, None]}).to_csv(d / cybench_site.FILE, index=False)
    recs = list(cybench_site.translate(tmp_path))
    assert [(r.raw_name, r.benchmark, r.score) for r in recs] == [("Model A ⁶", "Cybench", 0.96)]
    assert "35/40 tasks" in recs[0].source_label


def test_geobench_runs_refusing_too_many_images_are_left_out():
    """FILE_REFUSAL: a GeoBench run refusing 5% of the images or more is no measurement of the
    model on the set (country accuracy counts a refusal as a miss; the average score skips it)."""
    from benchmark_data import config
    from benchmark_data.sources.epoch_zip import FILE_REFUSAL, translate
    geo = [r for r in translate(config.FEED_DIR) if r.benchmark == "GeoBench"]
    names = {str(r.raw_name) for r in geo}
    assert FILE_REFUSAL["geobench_external.csv"] == ("ACW Refusal", 0.05)
    assert "o3-2025-04-16_medium" in names and "o3-2025-04-16_high" not in names


def test_board_rows_yields_one_record_per_row_and_refuses_an_incomplete_one(tmp_path):
    from benchmark_data.sources import board_rows
    d = tmp_path / "board_rows"
    d.mkdir()
    row = {"benchmark": "OSWorld", "model": "model-a_high", "score": "0.5", "board_name": "Model A",
           "source_label": "a board, read 2026-11-17", "source_url": "https://example.org/",
           "read_on": "2026-11-17", "note": ""}
    pandas.DataFrame([row]).to_csv(d / board_rows.FILE, index=False)
    [r] = list(board_rows.translate(tmp_path))
    assert (r.raw_name, r.benchmark, r.score, r.source_url) == (
        "model-a_high", "OSWorld", 0.5, "https://example.org/")
    assert r.mode == "" and r.effort == ""   # nothing but what the name says
    pandas.DataFrame([{**row, "read_on": ""}]).to_csv(d / board_rows.FILE, index=False)
    with pytest.raises(ValueError, match="lack one of"):
        list(board_rows.translate(tmp_path))
    pandas.DataFrame([row]).drop(columns="note").to_csv(d / board_rows.FILE, index=False)
    with pytest.raises(ValueError, match="expected columns"):
        list(board_rows.translate(tmp_path))


def test_the_committed_board_rows_parse():
    from benchmark_data import config
    from benchmark_data.sources import board_rows
    recs = list(board_rows.translate(config.FEED_DIR))
    assert recs and all(0 <= r.score <= 1 for r in recs)
