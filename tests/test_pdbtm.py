import xml.etree.ElementTree as ET

import pytest

from homo_oligomers import pdbtm
from homo_oligomers.fasta import read_fasta


def test_load_xml(tmp_path):
    xml_file = tmp_path / "test.xml"
    xml_file.write_text('<?xml version="1.0"?><root><child>value</child></root>')
    root = pdbtm.load_xml(xml_file, progress=False)
    assert root.tag == "root"
    assert [c.text for c in root] == ["value"]


def test_extract_namespaces():
    root = ET.fromstring('<root><c1 xmlns="B" xmlns:A="A"><A:c2>v</A:c2><c2>v</c2></c1></root>')
    assert pdbtm.extract_namespaces(root) == ["{B}", "{A}"]


@pytest.mark.parametrize(
    "counts, expected",
    [
        ([1], (False, False)),  # monomer
        ([2], (True, False)),  # homo-dimer
        ([7], (True, False)),
        ([3, 3], (False, True)),  # A3B3
        ([2, 2], (False, False)),  # A2B2: copies must be > 2
        ([3, 4], (False, False)),  # unequal copies
        ([2, 1], (False, False)),
    ],
)
def test_classify(counts, expected):
    assert pdbtm.classify(counts) == expected


def _extract(xml: str):
    root = ET.fromstring(xml)
    return pdbtm.extract_fasta_entries(root, pdbtm.extract_namespaces(root))


def test_monomer_removed():
    res = _extract('<r xmlns="A"><pdbtm ID="p1"><CHAIN><SEQ>AAAA</SEQ></CHAIN></pdbtm></r>')
    assert res.entries == [] and res.n_entries == 1


def test_identical_chains_give_one_record_with_state():
    res = _extract(
        '<r xmlns="A"><pdbtm ID="p1"><CHAIN><SEQ>AAAA</SEQ></CHAIN><CHAIN><SEQ>AAAA</SEQ></CHAIN></pdbtm></r>'
    )
    assert res.entries == [">p1_A_2\nAAAA"]
    assert res.n_homooligomers == 1


def test_different_chains_removed():
    res = _extract(
        '<r xmlns="A"><pdbtm ID="p1"><CHAIN><SEQ>AAAA</SEQ></CHAIN><CHAIN><SEQ>CCCC</SEQ></CHAIN></pdbtm></r>'
    )
    assert res.entries == []


def test_xml_without_namespace_is_supported():
    res = _extract('<r><pdbtm ID="p1"><CHAIN><SEQ>AAAA</SEQ></CHAIN><CHAIN><SEQ>AAAA</SEQ></CHAIN></pdbtm></r>')
    assert res.entries == [">p1_A_2\nAAAA"]


def test_full_file(data_dir, tmp_path):
    out = tmp_path / "parsed.fasta"
    res = pdbtm.pdbtm_to_fasta(data_dir / "pdbtm_mini.xml", out, progress=False)
    assert res.n_entries == 6
    assert res.n_homooligomers == 2
    assert res.n_heterohomooligomers == 1

    entries = read_fasta(out)
    assert [e.header for e in entries] == [">1hom_A_2", ">3het_A_3", ">3het_B_3", ">6lng_A_3"]
    # whitespace inside <SEQ> is removed
    assert entries[0].sequence == "MKTAYIAKQRQISFV"
    # long sequences are wrapped at 60 characters in the file but read back intact
    assert len(entries[3].sequence) == 66
    lines = out.read_text().splitlines()
    assert max(len(line) for line in lines if not line.startswith(">")) == 60
