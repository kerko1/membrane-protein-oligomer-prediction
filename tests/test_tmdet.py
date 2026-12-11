import csv
import stat
import textwrap
from pathlib import Path

import pytest
from conftest import make_complete_protein

from homo_oligomers import tmdet

gemmi = pytest.importorskip("gemmi")

TMDET_XML = """<?xml version="1.0"?>
<pdbtm xmlns="https://pdbtm.unitmp.org" ID="x" transmembrane="{tm}">
  <rawData><qValue>{q}</qValue><tmType>Tm_Alpha</tmType></rawData>
  <membranes><membrane {sym}/></membranes>
</pdbtm>
"""


THREE_LETTER = {"M": "MET", "K": "LYS", "T": "THR", "A": "ALA", "Y": "TYR"}


def write_model_cif(path: Path, n_chains: int = 3, seq: str = "MKTAY") -> None:
    """A tiny AF3-like model: n identical chains, each declared as its own entity."""
    st = gemmi.Structure()
    st.name = path.stem
    model = gemmi.Model("1")
    for c in range(n_chains):
        chain = gemmi.Chain(chr(ord("A") + c))
        for i, one in enumerate(seq):
            res = gemmi.Residue()
            res.name = THREE_LETTER[one]
            res.seqid = gemmi.SeqId(i + 1, " ")
            res.entity_type = gemmi.EntityType.Polymer
            res.subchain = chain.name
            atom = gemmi.Atom()
            atom.name = "CA"
            atom.element = gemmi.Element("C")
            atom.pos = gemmi.Position(3.8 * i, 10.0 * c, 0)
            res.add_atom(atom)
            chain.add_residue(res)
        model.add_chain(chain)
        ent = gemmi.Entity(str(c + 1))
        ent.entity_type = gemmi.EntityType.Polymer
        ent.polymer_type = gemmi.PolymerType.PeptideL
        ent.subchains = [chain.name]
        ent.full_sequence = [THREE_LETTER[x] for x in seq]
        st.entities.append(ent)
    st.add_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    st.make_mmcif_document().write_file(str(path))


@pytest.fixture
def fake_tmdet(tmp_path):
    """An executable that behaves like TMDet: writes -xo XML and -po CIF; logs its arguments."""
    script = tmp_path / "bin" / "tmdet"
    script.parent.mkdir()
    log = tmp_path / "tmdet_calls.log"
    script.write_text(
        textwrap.dedent(f"""\
        #!/usr/bin/env python3
        import sys
        args = sys.argv[1:]
        open({str(log)!r}, "a").write(" ".join(args) + "\\n")
        pi = args[args.index("-pi") + 1]
        if "FAILME" in pi:
            sys.exit(3)
        xo = args[args.index("-xo") + 1]
        po = args[args.index("-po") + 1]
        sym = 'isSymmetryAxes="yes"' if "_3_" in pi else ""
        open(xo, "w").write({TMDET_XML!r}.format(tm="yes", q="42.5", sym=sym))
        open(po, "w").write("data_tr\\n")
    """)
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script, log


def test_parse_tmdet_xml(tmp_path):
    f = tmp_path / "a.xml"
    f.write_text(TMDET_XML.format(tm="yes", q="55.1", sym='isSymmetryAxes="yes"'))
    assert tmdet.parse_tmdet_xml(f) == {
        "transmembrane": "yes",
        "is_symmetry_axes": "yes",
        "qvalue": "55.1",
        "tm_type": "Tm_Alpha",
    }
    f.write_text(TMDET_XML.format(tm="no", q="", sym=""))
    assert tmdet.parse_tmdet_xml(f) == {
        "transmembrane": "no",
        "is_symmetry_axes": "no",
        "qvalue": "",
        "tm_type": "Tm_Alpha",
    }


def test_parse_tmdet_xml_missing_or_broken(tmp_path):
    empty = {"transmembrane": "", "is_symmetry_axes": "", "qvalue": "", "tm_type": ""}
    assert tmdet.parse_tmdet_xml(tmp_path / "missing.xml") == empty
    (tmp_path / "bad.xml").write_text("<pdbtm")
    assert tmdet.parse_tmdet_xml(tmp_path / "bad.xml") == empty
    (tmp_path / "bare.xml").write_text('<pdbtm xmlns="https://pdbtm.unitmp.org"/>')
    assert tmdet.parse_tmdet_xml(tmp_path / "bare.xml") == empty


def test_convert_cif_merges_identical_chains(tmp_path):
    src = tmp_path / "model.cif"
    write_model_cif(src, n_chains=3)
    before = gemmi.read_structure(str(src))
    assert len([e for e in before.entities if e.entity_type == gemmi.EntityType.Polymer]) == 3
    out = tmp_path / "conv" / "model_converted.cif"
    tmdet.convert_cif(src, out)
    st = gemmi.read_structure(str(out))
    assert len(st[0]) == 3
    polymers = [e for e in st.entities if e.entity_type == gemmi.EntityType.Polymer]
    assert len(polymers) == 1
    assert len(polymers[0].subchains) == 3


def test_command_line():
    cfg = tmdet.TmdetConfig(Path("/opt/tmdet"), Path("/x/.env"))
    assert cfg.command(Path("a.cif"), Path("a.xml"), Path("a.tr.cif")) == [
        "/opt/tmdet",
        "-e",
        "/x/.env",
        "-pi",
        "a.cif",
        "-xo",
        "a.xml",
        "-po",
        "a.tr.cif",
        "-r",
    ]
    assert "-e" not in tmdet.TmdetConfig(Path("t")).command(Path("a"), Path("b"), Path("c"))


def _runs_with_models(tmp_path):
    runs = tmp_path / "runs"
    base = {2: 0.1, 3: 0.2, 4: 0.3, 5: 0.25, 6: 0.15, 7: 0.05}
    make_complete_protein(runs, "1aaa", {**base, 3: 0.9})
    make_complete_protein(runs, "2bbb", base)
    make_complete_protein(runs, "5inc", {2: 0.5})  # incomplete -> never a candidate
    # replace the placeholder CIFs with real ones
    for cif in runs.glob("*/*_model.cif"):
        write_model_cif(cif, n_chains=int(cif.name.split("_")[1]))
    return runs


def test_find_candidates(tmp_path, truth_fasta):
    runs = _runs_with_models(tmp_path)
    # a better re-run of 1aaa_4 lives in a timestamped dir: its structure must be used
    rerun = runs / "1aaa_4_20261120_101010"
    rerun.mkdir()
    (rerun / "1aaa_4_summary_confidences.json").write_text('{"iptm": 0.95, "ptm": 0.5}')
    write_model_cif(rerun / "1aaa_4_model.cif", n_chains=4)

    cands = tmdet.find_candidates(runs, truth_fasta, ranks=[1, 2])
    by_key = {(c["protein"], c["rank"]): c for c in cands}
    assert set(by_key) == {("1aaa", 1), ("1aaa", 2), ("2bbb", 1), ("2bbb", 2)}
    assert by_key[("1aaa", 1)]["state"] == 4
    assert by_key[("1aaa", 1)]["cif"] == rerun / "1aaa_4_model.cif"
    assert by_key[("1aaa", 1)]["rank1_match"] is False  # true state 3
    assert by_key[("1aaa", 2)]["state"] == 3
    assert by_key[("2bbb", 1)]["state"] == 4
    assert by_key[("2bbb", 1)]["rank1_match"] is True
    assert by_key[("2bbb", 2)]["state"] == 5


def test_run_pipeline_end_to_end_and_resume(tmp_path, truth_fasta, fake_tmdet):
    binary, call_log = fake_tmdet
    runs = _runs_with_models(tmp_path)
    root = tmp_path / "tmdet_results"
    cfg = tmdet.TmdetConfig(binary, tmp_path / ".env")

    counts = tmdet.run_pipeline(runs, truth_fasta, root, cfg, ranks=[1, 2])
    assert counts[1] == {"done": 2} and counts[2] == {"done": 2}

    rows = list(csv.DictReader((root / "rank1" / "tracking.csv").open()))
    assert [r["protein"] for r in rows] == ["1aaa", "2bbb"]
    r = rows[0]
    assert (r["rank"], r["state"], r["iptm"], r["true_state"], r["rank1_match"]) == ("1", "3", "0.9", "3", "True")
    assert r["status"] == "done"
    assert (r["transmembrane"], r["is_symmetry_axes"], r["qvalue"], r["tm_type"]) == ("yes", "yes", "42.5", "Tm_Alpha")
    assert Path(r["converted_cif_path"]) == root / "rank1" / "converted_cif" / "1aaa_3_rank1_converted.cif"
    assert Path(r["xml_path"]).is_file() and Path(r["tr_cif_path"]).is_file()
    assert rows[1]["is_symmetry_axes"] == "no"
    assert len(call_log.read_text().splitlines()) == 4
    assert all(" -r" in line and "-e " in line for line in call_log.read_text().splitlines())

    # second run: nothing pending -> TMDet is not called again; new proteins are picked up
    base = {2: 0.1, 3: 0.2, 4: 0.3, 5: 0.25, 6: 0.15, 7: 0.85}
    make_complete_protein(runs, "3ccc", base)
    for cif in runs.glob("3ccc_*/*_model.cif"):
        write_model_cif(cif, n_chains=int(cif.name.split("_")[1]))
    counts = tmdet.run_pipeline(runs, truth_fasta, root, cfg, ranks=[1])
    assert counts[1] == {"done": 3}
    assert len(call_log.read_text().splitlines()) == 5


def test_failures_are_recorded(tmp_path, truth_fasta, fake_tmdet):
    binary, _ = fake_tmdet
    runs = tmp_path / "runs"
    iptms = {2: 0.1, 3: 0.2, 4: 0.3, 5: 0.9, 6: 0.15, 7: 0.05}
    make_complete_protein(runs, "1aaa", iptms)  # rank1 CIF is not a valid structure -> convert_failed
    make_complete_protein(runs, "2bbb", iptms)
    (runs / "2bbb_5" / "2bbb_5_model.cif").unlink()  # -> missing_cif
    root = tmp_path / "res"
    counts = tmdet.run_pipeline(runs, truth_fasta, root, tmdet.TmdetConfig(binary), ranks=[1])
    assert counts[1] == {"convert_failed": 1, "missing_cif": 1}

    # TMDet itself failing -> "failed"
    runs2 = tmp_path / "runs2"
    make_complete_protein(runs2, "1aaa", iptms)
    write_model_cif(runs2 / "1aaa_5" / "1aaa_5_model.cif")
    # the fake TMDet exits non-zero when "FAILME" is in the input path
    counts = tmdet.run_pipeline(runs2, truth_fasta, tmp_path / "FAILME", tmdet.TmdetConfig(binary), ranks=[1])
    assert counts[1] == {"failed": 1}


def test_invalid_ranks(tmp_path, truth_fasta):
    with pytest.raises(ValueError):
        tmdet.run_pipeline(tmp_path, truth_fasta, tmp_path / "o", tmdet.TmdetConfig(Path("x")), ranks=[0])
