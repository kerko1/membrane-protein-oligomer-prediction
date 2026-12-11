import pytest

from homo_oligomers.fasta import FastaEntry, count_entries, read_fasta, refill, write_fasta


@pytest.mark.parametrize(
    "header, protein, chain, state",
    [
        (">7a0w_A_2", "7a0w", "A", "2"),
        (">7a0w", "7a0w", "", ""),
        (">7a0w_A", "7a0w", "A", ""),
    ],
)
def test_entry_fields(header, protein, chain, state):
    entry = FastaEntry(header, "MKT")
    assert (entry.protein_name, entry.chain, entry.oligomeric) == (protein, chain, state)
    assert str(entry) == f"{header}\nMKT"


def test_read_fasta_joins_lines_and_skips_blank_lines(tmp_path):
    f = tmp_path / "t.fasta"
    f.write_text(">7a0w_A_2\nMKTLLILAL\nALALALALA\n\n>1abc_B\nGHIJ\n>2xyz\nAAAA\n")
    entries = read_fasta(f)
    assert [(e.header, e.sequence) for e in entries] == [
        (">7a0w_A_2", "MKTLLILALALALALALA"),
        (">1abc_B", "GHIJ"),
        (">2xyz", "AAAA"),
    ]


def test_read_empty_file(tmp_path):
    f = tmp_path / "empty.fasta"
    f.write_text("")
    assert read_fasta(f) == []


def test_write_and_wrap_roundtrip(tmp_path):
    f = tmp_path / "sub" / "o.fasta"
    write_fasta(f, [FastaEntry(">a_A_2", "A" * 130)], width=60)
    assert [len(x) for x in f.read_text().splitlines()] == [6, 60, 60, 10]
    assert read_fasta(f)[0].sequence == "A" * 130


def test_count_entries(tmp_path):
    f = tmp_path / "c.fasta"
    f.write_text(">1aaa_A_2\nAA\n>2bbb_A_3\nCC\n>2bbb_B_3\nDD\n")
    assert count_entries(f) == {"total_chains": 3, "homooligomers": 1, "heterohomooligomers": 1}


def test_refill_restores_chains_sorted(tmp_path):
    filtered = tmp_path / "filtered.fasta"
    filtered.write_text(">7a0w_A_2\nMKT\n>1abc_B\nGHI\n")
    full = tmp_path / "full.fasta"
    full.write_text(">7a0w_B_1\nXXXX\n>7a0w_A_2\nYYYY\n>1abc_B\nZZZZ\n>extra_C\nAAAA\n")
    out = tmp_path / "merged.fasta"

    written = refill(filtered, full, out)

    lines = out.read_text().strip().split("\n")
    assert [x for x in lines if x.startswith(">")] == [">1abc_B", ">7a0w_A_2", ">7a0w_B_1"]
    # sequences come from the unfiltered file
    assert [x for x in lines if not x.startswith(">")] == ["ZZZZ", "YYYY", "XXXX"]
    assert ">extra_C" not in lines
    assert len(written) == 3
