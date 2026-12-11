import pytest

from homo_oligomers.chains import (
    Protein,
    ProteinChain,
    af3_chain_id,
    build_protein_assemblies,
    parse_chains,
)


def test_valid_chain():
    c = ProteinChain("1abc", "A", "3", "MKTU")
    assert (c.name, c.chain_id, c.repeat, c.sequence) == ("1abc", "A", 3, "MKTU")


@pytest.mark.parametrize(
    "args",
    [
        ("1ABC", "A", "2", "MKT"),  # upper-case name
        ("1ab", "A", "2", "MKT"),  # wrong length
        ("1ab_", "A", "2", "MKT"),  # not alphanumeric
        ("1abc", "a", "2", "MKT"),  # lower-case chain
        ("1abc", "1", "2", "MKT"),  # non-letter chain
        ("1abc", "A", "x", "MKT"),  # non-numeric repeat
        ("1abc", "A", "2", "MKTX"),  # X is not an amino acid here
        ("1abc", "A", "2", "mkt"),  # lower-case sequence
        ("1abc", "A", "2", "MK T"),  # whitespace
        ("1abc", "A", "2", ""),  # empty
    ],
)
def test_invalid_chain(args):
    with pytest.raises(ValueError):
        ProteinChain(*args)


def test_protein_rejects_inconsistent_chains():
    p = Protein(ProteinChain("1abc", "A", "3", "MKT"))
    with pytest.raises(ValueError):
        p.add_chain(ProteinChain("1abc", "A", "3", "GGG"))  # duplicate chain ID
    with pytest.raises(ValueError):
        p.add_chain(ProteinChain("1abc", "B", "2", "GGG"))  # different repeat
    with pytest.raises(ValueError):
        p.add_chain(ProteinChain("2abc", "B", "3", "GGG"))  # different protein
    p.add_chain(ProteinChain("1abc", "B", "3", "GGG"))
    assert list(p.chains) == ["A", "B"]


def test_build_assemblies_drops_inconsistent_protein():
    chains = [
        ProteinChain("1abc", "A", "3", "MKT"),
        ProteinChain("1abc", "B", "3", "GGG"),
        ProteinChain("2bad", "A", "3", "MKT"),
        ProteinChain("2bad", "B", "4", "GGG"),  # different repeat -> whole protein dropped
        ProteinChain("2bad", "C", "3", "GGG"),
        ProteinChain("3ok0", "A", "2", "WWW"),
    ]
    proteins = build_protein_assemblies(chains)
    assert [p.name for p in proteins] == ["1abc", "3ok0"]
    assert list(proteins[0].chains) == ["A", "B"]


def test_parse_chains_skips_bad_records(tmp_path):
    f = tmp_path / "x.fasta"
    f.write_text(">1abc_A_2\nMKT\nGGG\n>BAD_A_2\nMKT\n>2abc_A\nMKT\n>3abc_A_3\nMKXT\n>4abc_B_3\nWWW\n")
    chains = parse_chains(f)
    assert [(c.name, c.chain_id, c.repeat, c.sequence) for c in chains] == [
        ("1abc", "A", 2, "MKTGGG"),
        ("4abc", "B", 3, "WWW"),
    ]


@pytest.mark.parametrize(
    "index, expected",
    [(0, "A"), (1, "B"), (25, "Z"), (26, "AA"), (27, "BA"), (51, "ZA"), (52, "AB"), (701, "ZZ")],
)
def test_af3_chain_id(index, expected):
    assert af3_chain_id(index) == expected


def test_af3_chain_id_range():
    with pytest.raises(ValueError):
        af3_chain_id(-1)
    with pytest.raises(ValueError):
        af3_chain_id(702)
    ids = [af3_chain_id(i) for i in range(702)]
    assert len(set(ids)) == 702
