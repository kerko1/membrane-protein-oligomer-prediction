import csv
import math

import pytest
from conftest import make_complete_protein, make_run

from homo_oligomers import results


@pytest.mark.parametrize(
    "name, expected",
    [
        ("1abc_3", ("1abc", 3)),
        ("1abc_7_20261027_141503", ("1abc", 7)),
        ("1ABC_2", ("1ABC", 2)),
        ("1abc_1", None),  # monomer not a candidate state
        ("1abc_8", None),
        ("1abc_3_123", None),  # not an AF3 timestamp
        ("1abc_A", None),  # MSA directory
        ("1abc_3_20261027", None),
    ],
)
def test_parse_job_dir(name, expected):
    assert results.parse_job_dir(name) == expected


def test_timestamped_rerun_is_found(tmp_path):
    """Regression test: files inside a timestamped dir are named after the ORIGINAL job."""
    make_run(tmp_path, "1abc_3", iptm=None, ptm=None, cif=False)  # failed first attempt (empty)
    make_run(tmp_path, "1abc_3_20261027_141503", iptm=0.8)
    jobs = results.scan_inference_runs(tmp_path)
    assert list(jobs) == ["1abc_3"]
    assert len(jobs["1abc_3"]) == 1
    assert jobs["1abc_3"][0].directory.name == "1abc_3_20261027_141503"
    assert jobs["1abc_3"][0].model_cif.name == "1abc_3_model.cif"


def test_best_results_picks_highest_iptm_and_its_directory(tmp_path):
    make_run(tmp_path, "1abc_3", iptm=0.5)
    make_run(tmp_path, "1abc_3_20261027_141503", iptm=0.9)
    make_run(tmp_path, "1abc_3_20261101_090000", iptm=0.7)
    make_run(tmp_path, "1abc_4", iptm=None, ptm=0.3)  # no ipTM -> ignored
    best = results.best_results(tmp_path)
    assert set(best["1abc"]) == {3}
    assert best["1abc"][3].iptm == 0.9
    assert best["1abc"][3].directory.name == "1abc_3_20261027_141503"


def test_unreadable_summary_is_ignored(tmp_path):
    d = make_run(tmp_path, "1abc_3", iptm=0.5)
    (d / "1abc_3_summary_confidences.json").write_text("{not json")
    assert results.scan_inference_runs(tmp_path) == {"1abc_3": []}


def test_aggregate(tmp_path):
    runs = tmp_path / "runs"
    make_run(runs, "1abc_2", iptm=0.4, ptm=0.6)
    make_run(runs, "1abc_3", iptm=0.5, ptm=0.6)
    make_run(runs, "1abc_3_20261027_141503", iptm=0.9, ptm=0.7)
    (runs / "2xyz_5").mkdir()  # job started but no output
    (runs / "unrelated").mkdir()
    out = tmp_path / "agg.csv"
    results.aggregate(runs, out)
    rows = list(csv.reader(out.open()))
    assert rows == [
        ["protein", "state", "dirname", "status", "iptm", "ptm"],
        ["1abc", "2", "1abc_2", "OK", "0.4", "0.6"],
        ["1abc", "3", "1abc_3_20261027_141503", "OK", "0.9", "0.7"],
        ["2xyz", "5", "2xyz_5", "NO_OUTPUT", "", ""],
    ]


def test_load_ground_truth(truth_fasta):
    assert results.load_ground_truth(truth_fasta) == {"1aaa": 3, "2bbb": 4, "3ccc": 3}


def test_rank_states_ties_go_to_lower_state():
    assert results.rank_states({2: 0.5, 3: 0.9, 4: 0.9, 5: 0.1}) == [(3, 0.9), (4, 0.9), (2, 0.5), (5, 0.1)]


def test_evaluate(tmp_path, truth_fasta):
    runs = tmp_path / "runs"
    base = {2: 0.1, 3: 0.2, 4: 0.3, 5: 0.2, 6: 0.1, 7: 0.1}
    make_complete_protein(runs, "1aaa", {**base, 3: 0.9})  # true 3, predicted 3 -> correct
    make_complete_protein(runs, "2bbb", {**base, 2: 0.9})  # true 4, predicted 2 -> wrong
    make_complete_protein(runs, "3ccc", {**base, 3: 0.5, 4: 0.5})  # tie 3/4 -> 3 -> correct
    make_complete_protein(runs, "9zzz", base)  # no ground truth
    make_complete_protein(runs, "8inc", {2: 0.9, 3: 0.1})  # incomplete -> not evaluated

    out = tmp_path / "eval.tsv"
    metrics = results.evaluate(runs, truth_fasta, out)
    assert metrics == {"n_proteins": 3, "n_correct": 2, "accuracy": pytest.approx(2 / 3)}

    rows = list(csv.DictReader(out.open(), delimiter="\t"))
    assert [r["protein"] for r in rows] == ["1aaa", "2bbb", "3ccc", "9zzz"]
    assert [r["predicted_state"] for r in rows] == ["3", "2", "3", "4"]
    assert [r["match"] for r in rows] == ["True", "False", "True", ""]
    assert rows[0]["iptm_3"] == "0.9"


def test_evaluate_with_no_proteins(tmp_path, truth_fasta):
    (tmp_path / "runs").mkdir()
    metrics = results.evaluate(tmp_path / "runs", truth_fasta, tmp_path / "e.tsv")
    assert metrics["n_proteins"] == 0 and math.isnan(metrics["accuracy"])
