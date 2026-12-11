"""End-to-end tests of the command-line interface, chaining the pipeline steps."""

import csv
import json
import subprocess
import sys

from conftest import make_complete_protein

from homo_oligomers import __version__
from homo_oligomers.cli import main


def test_version(capsys):
    try:
        main(["--version"])
    except SystemExit as e:
        assert e.code == 0
    assert __version__ in capsys.readouterr().out


def test_python_dash_m():
    out = subprocess.run([sys.executable, "-m", "homo_oligomers", "--help"], capture_output=True, text=True, check=True)
    assert "parse-pdbtm" in out.stdout


def test_preprocessing_chain(tmp_path, data_dir, capsys):
    parsed = tmp_path / "parsed.fasta"
    assert main(["parse-pdbtm", "--no-progress", str(data_dir / "pdbtm_mini.xml"), str(parsed)]) == 0
    assert "1 hetero-homo-oligomers found" in capsys.readouterr().out

    # pretend CD-HIT kept only chain B of 3het and dropped 6lng
    filtered = tmp_path / "filtered.fasta"
    filtered.write_text(">1hom_A_2\nMKTAYIAKQRQISFV\n>3het_B_3\nCCCC\n")
    refilled = tmp_path / "refill.fasta"
    assert main(["refill", str(filtered), str(parsed), str(refilled)]) == 0
    assert "Refilled: 3 chains, 1 homo-oligomers, 1 hetero-homo-oligomers" in capsys.readouterr().out

    assert main(["count", str(refilled)]) == 0

    msa_inputs = tmp_path / "msa_inputs"
    assert main(["build-msa-json", str(refilled), str(msa_inputs), "--seeds", "1", "2"]) == 0
    assert sorted(p.name for p in msa_inputs.iterdir()) == ["1hom_A.json", "3het_A.json", "3het_B.json"]
    assert json.loads((msa_inputs / "3het_B.json").read_text())["modelSeeds"] == [1, 2]

    no_msa = tmp_path / "json"
    assert main(["build-json", str(refilled), str(no_msa), "--states", "2", "3"]) == 0
    assert len(list(no_msa.iterdir())) == 4


def test_build_json_empty_fasta(tmp_path):
    empty = tmp_path / "e.fasta"
    empty.write_text("")
    assert main(["build-json", str(empty), str(tmp_path / "o")]) == 1


def test_inference_input_chain(tmp_path, capsys):
    msa = tmp_path / "msa_runs"
    for name, seq in [("1abc_A", "M" * 300), ("2xyz_A", "M" * 600)]:
        d = msa / name
        d.mkdir(parents=True)
        (d / f"{name}_data.json").write_text(
            json.dumps(
                {
                    "name": name,
                    "modelSeeds": [42],
                    "sequences": [{"protein": {"id": "A", "sequence": seq}}],
                    "dialect": "alphafold3",
                    "version": 1,
                }
            )
        )
    inf = tmp_path / "inference_input"
    assert main(["msa-to-inference", str(msa), str(inf)]) == 0
    assert len(list(inf.iterdir())) == 12

    assert main(["tokens", str(inf)]) == 0
    out = capsys.readouterr().out
    assert "1abc_2\t600\tsmall" in out and "2xyz_7\t4200\tlarge" in out

    small = tmp_path / "small"
    assert main(["filter-tokens", str(inf), str(small), "--min", "0", "--max", "2048"]) == 0
    # 1abc: 600..2100 tokens -> 2..6 are < 2048 (5 files); 2xyz: 1200, 1800 -> 2 files
    assert len(list(small.iterdir())) == 7


def test_compare_seqs(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    for d in (a, b):
        (d / "p.json").write_text(json.dumps({"sequences": [{"protein": {"id": "A", "sequence": "MKT"}}]}))
    names = tmp_path / "names.txt"
    names.write_text("p.json\n\n")
    out = tmp_path / "match.txt"
    assert main(["compare-seqs", str(a), str(b), str(names), str(out)]) == 0
    assert out.read_text() == "p.json\n"


def test_results_commands(tmp_path, truth_fasta, capsys):
    runs = tmp_path / "runs"
    make_complete_protein(runs, "1aaa", {2: 0.1, 3: 0.9, 4: 0.2, 5: 0.2, 6: 0.1, 7: 0.1})
    assert main(["aggregate", str(runs), str(tmp_path / "agg.csv")]) == 0
    assert len(list(csv.reader((tmp_path / "agg.csv").open()))) == 7
    assert main(["evaluate", str(runs), str(truth_fasta), str(tmp_path / "eval.tsv")]) == 0
    assert "1/1 proteins predicted correctly (100.00%)" in capsys.readouterr().out


def test_tmdet_requires_binary(tmp_path, truth_fasta, monkeypatch, capsys):
    monkeypatch.delenv("TMDET_BIN", raising=False)
    assert main(["tmdet", str(tmp_path), str(truth_fasta), str(tmp_path / "o")]) == 2
    assert "--tmdet-bin" in capsys.readouterr().err
