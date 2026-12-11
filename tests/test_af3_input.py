import json

import pytest

from homo_oligomers import af3_input
from homo_oligomers.chains import Protein, ProteinChain
from homo_oligomers.fasta import FastaEntry


def _protein(name="1abc", seqs=("MKTA", "GGGG"), repeat=3):
    chains = [ProteinChain(name, chr(ord("A") + i), str(repeat), s) for i, s in enumerate(seqs)]
    p = Protein(chains[0])
    for c in chains[1:]:
        p.add_chain(c)
    return p


def test_build_msa_jsons_one_job_per_chain(tmp_path):
    jobs = af3_input.build_msa_jsons([_protein()], model_seeds=[7])
    assert [j["name"] for j in jobs] == ["1abc_A", "1abc_B"]
    assert jobs[1] == {
        "name": "1abc_B",
        "modelSeeds": [7],
        "sequences": [{"protein": {"id": "B", "sequence": "GGGG"}}],
        "dialect": "alphafold3",
        "version": 1,
    }
    assert af3_input.write_json_files(jobs, tmp_path / "out") == 2
    assert json.loads((tmp_path / "out" / "1abc_A.json").read_text())["sequences"][0]["protein"]["sequence"] == "MKTA"


def test_homooligomerise_assigns_ids_per_sequence():
    job = af3_input.af3_job(
        "1abc",
        [af3_input.protein_entry("A", "MKTA"), af3_input.protein_entry("B", "GGGG")],
    )
    out = af3_input.homooligomerise(job, 3)
    assert out["name"] == "1abc_3"
    assert [s["protein"]["id"] for s in out["sequences"]] == [["A", "B", "C"], ["D", "E", "F"]]
    # the input is not modified
    assert job["name"] == "1abc" and job["sequences"][0]["protein"]["id"] == "A"
    assert af3_input.count_tokens(out) == 3 * 4 + 3 * 4


def test_homooligomerise_beyond_26_chains():
    job = af3_input.af3_job("x", [af3_input.protein_entry("A", "M")] * 4)
    out = af3_input.homooligomerise(job, 7)
    assert out["sequences"][3]["protein"]["id"] == ["V", "W", "X", "Y", "Z", "AA", "BA"]


def test_homooligomerise_rejects_zero():
    with pytest.raises(ValueError):
        af3_input.homooligomerise(af3_input.af3_job("x", []), 0)


def test_dump_compact_json_keeps_content_and_compacts_lists(tmp_path):
    data = {
        "name": "x",
        "sequences": [
            {
                "protein": {
                    "id": ["A", "B"],
                    "templates": [{"queryIndices": [0, 1, 2], "templateIndices": [5, 6, 7], "other": [1, 2]}],
                }
            }
        ],
    }
    path = tmp_path / "new" / "x.json"
    af3_input.dump_compact_json(data, path)
    text = path.read_text()
    assert json.loads(text) == data
    assert '"queryIndices": [0, 1, 2]' in text
    assert '"templateIndices": [5, 6, 7]' in text
    assert '"id": ["A", "B"]' in text
    assert '"other": [\n' in text  # not in compact_keys -> still indented


def _write_msa_output(msa_dir, dirname, chain_id, seq):
    d = msa_dir / dirname
    d.mkdir(parents=True)
    data = af3_input.af3_job(dirname, [{"protein": {"id": chain_id, "sequence": seq, "unpairedMsa": f">q\n{seq}\n"}}])
    (d / f"{dirname}_data.json").write_text(json.dumps(data))


def test_unite_and_msa_to_inference(tmp_path):
    msa = tmp_path / "msa_runs"
    _write_msa_output(msa, "1abc_B", "B", "GGGG")
    _write_msa_output(msa, "1abc_A", "A", "MKTA")
    _write_msa_output(msa, "2xyz_a", "A", "WWW")  # AF3 lower-cases output dir names
    (msa / "README").write_text("not a dir")
    (msa / "weird_name_dir").mkdir()  # ignored with a warning

    found = af3_input.find_msa_outputs(msa)
    assert sorted(found) == ["1abc", "2xyz"]

    united = af3_input.unite_msa_jsons("1abc", found["1abc"])
    assert united["name"] == "1abc"
    assert [s["protein"]["sequence"] for s in united["sequences"]] == ["MKTA", "GGGG"]
    assert united["sequences"][0]["protein"]["unpairedMsa"] == ">q\nMKTA\n"

    out = tmp_path / "inference_input"
    assert af3_input.msa_to_inference(msa, out, states=[2, 7]) == 4
    assert sorted(p.name for p in out.iterdir()) == ["1abc_2.json", "1abc_7.json", "2xyz_2.json", "2xyz_7.json"]
    job = json.loads((out / "1abc_2.json").read_text())
    assert job["name"] == "1abc_2"
    assert [s["protein"]["id"] for s in job["sequences"]] == [["A", "B"], ["C", "D"]]


def test_msa_to_inference_skips_broken_protein(tmp_path):
    msa = tmp_path / "msa_runs"
    (msa / "1abc_A").mkdir(parents=True)  # no _data.json inside
    _write_msa_output(msa, "2xyz_A", "A", "WWW")
    assert af3_input.msa_to_inference(msa, tmp_path / "out", states=[2]) == 1


def test_build_inference_jsons_without_msa():
    entries = [FastaEntry(">1abc_A_3", "MK"), FastaEntry(">1abc_B_3", "GG"), FastaEntry(">2xyz_A_2", "W")]
    jobs = af3_input.build_inference_jsons_without_msa(entries, states=[2, 3])
    assert [j["name"] for j in jobs] == ["1abc_2", "1abc_3", "2xyz_2", "2xyz_3"]
    ids = [s["protein"]["id"] for s in jobs[1]["sequences"]]
    seqs = [s["protein"]["sequence"] for s in jobs[1]["sequences"]]
    assert ids == ["A", "B", "C", "D", "E", "F"]
    assert seqs == ["MK", "GG"] * 3


@pytest.mark.parametrize(
    "tokens, cls", [(0, "small"), (2047, "small"), (2048, "medium"), (3584, "medium"), (3585, "large")]
)
def test_size_class(tokens, cls):
    assert af3_input.size_class(tokens) == cls


def test_count_tokens_string_and_list_ids():
    job = af3_input.af3_job("x", [af3_input.protein_entry("A", "MKT"), af3_input.protein_entry(["B", "C"], "GG")])
    assert af3_input.count_tokens(job) == 3 + 4


def test_filter_by_tokens_and_report(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    for name, length in [("a_2", 10), ("b_2", 100), ("c_2", 1000)]:
        job = af3_input.homooligomerise(af3_input.af3_job(name[0], [af3_input.protein_entry("A", "M" * length)]), 2)
        (src / f"{name}.json").write_text(json.dumps(job))
    (src / "notes.txt").write_text("ignored")

    assert af3_input.token_report(src) == {"a_2": 20, "b_2": 200, "c_2": 2000}
    copied, skipped = af3_input.filter_by_tokens(src, tmp_path / "out", 20, 2000)
    assert (copied, skipped) == (2, 1)  # lower bound inclusive, upper bound exclusive
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["a_2.json", "b_2.json"]


def test_compare_sequences(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    for d, seqs in [
        (a, {"p1.json": "MKT", "p2.json": "MKT", "p3.json": "MKT"}),
        (b, {"p1.json": "MKT", "p2.json": "MKTA", "p3.json": "GGG"}),
    ]:
        for name, seq in seqs.items():
            (d / name).write_text(json.dumps(af3_input.af3_job("x", [af3_input.protein_entry("A", seq)])))
    # p2 is a prefix of p2 in b: must NOT count as a match; p4 is missing -> skipped
    assert af3_input.compare_sequences(a, b, ["p1.json", "p2.json", "p3.json", "p4.json"]) == ["p1.json"]
