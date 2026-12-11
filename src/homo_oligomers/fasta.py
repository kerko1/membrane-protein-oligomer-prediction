"""FASTA input/output and the CD-HIT "refill" step.

Every FASTA header produced by this pipeline has the form::

    >{pdb_id}_{chain_letter}_{oligomeric_state}

for example ``>7a0w_A_2``: chain A of PDB entry 7a0w occurs twice in the assembly.
A *hetero-homo-oligomer* (several distinct sequences, each present the same number of
times, e.g. A3B3) is written as one record per distinct sequence (``_A_3``, ``_B_3``).

CD-HIT clusters at the chain level, so for a hetero-homo-oligomer it can keep chain A
and throw away chain B. :func:`refill` restores the missing chains of every protein that
survived redundancy filtering, using the unfiltered FASTA as the source.
"""

from __future__ import annotations

import logging
import textwrap
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

PathLike = str | Path


@dataclass
class FastaEntry:
    """One FASTA record.

    Attributes:
        header: The header line *including* the leading ``>``.
        sequence: The sequence on a single line (no whitespace).
    """

    header: str
    sequence: str

    def _parts(self) -> list[str]:
        return self.header.lstrip(">").split("_")

    @property
    def protein_name(self) -> str:
        """PDB ID, e.g. ``7a0w`` for ``>7a0w_A_2``."""
        return self._parts()[0]

    @property
    def chain(self) -> str:
        """Chain letter, or ``""`` if the header has no chain field."""
        parts = self._parts()
        return parts[1] if len(parts) > 1 else ""

    @property
    def oligomeric(self) -> str:
        """Oligomeric state as a string, or ``""`` if the header has no such field."""
        parts = self._parts()
        return parts[2] if len(parts) > 2 else ""

    def to_fasta(self, width: int | None = None) -> str:
        """Return the record as FASTA text (no trailing newline).

        Args:
            width: Wrap the sequence at this many characters; ``None`` keeps one line.
        """
        seq = textwrap.fill(self.sequence, width=width) if width else self.sequence
        return f"{self.header}\n{seq}"

    def __str__(self) -> str:
        return self.to_fasta()


def read_fasta(path: PathLike) -> list[FastaEntry]:
    """Read a FASTA file. Multi-line sequences are joined into a single line."""
    entries: list[FastaEntry] = []
    header: str | None = None
    seq_lines: list[str] = []
    with open(path) as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    entries.append(FastaEntry(header, "".join(seq_lines)))
                header = line
                seq_lines = []
            else:
                seq_lines.append(line)
    if header is not None:
        entries.append(FastaEntry(header, "".join(seq_lines)))
    return entries


def write_fasta(path: PathLike, entries: Iterable[FastaEntry | str], width: int | None = None) -> None:
    """Write records to ``path``, one per entry, each followed by a newline.

    ``entries`` may be :class:`FastaEntry` objects or ready-made FASTA strings.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        for entry in entries:
            text = entry.to_fasta(width) if isinstance(entry, FastaEntry) else entry
            handle.write(text + "\n")


def count_entries(path: PathLike) -> dict[str, int]:
    """Summarise a pipeline FASTA file.

    Returns:
        ``total_chains`` (number of records), ``homooligomers`` (proteins with exactly
        one distinct chain sequence) and ``heterohomooligomers`` (proteins with more than
        one record).
    """
    names = [e.protein_name for e in read_fasta(path)]
    counts = Counter(names)
    return {
        "total_chains": len(names),
        "homooligomers": sum(1 for c in counts.values() if c == 1),
        "heterohomooligomers": sum(1 for c in counts.values() if c > 1),
    }


def refill(filtered_fasta: PathLike, full_fasta: PathLike, output_fasta: PathLike) -> list[FastaEntry]:
    """Restore every chain of the proteins that survived redundancy filtering.

    Args:
        filtered_fasta: CD-HIT output; only the *protein names* in it are used.
        full_fasta: The unfiltered FASTA (output of :mod:`homo_oligomers.pdbtm`), the source
            of the records that are written.
        output_fasta: Destination. Records are sorted by protein name, then by
            ``(chain, oligomeric state)``, with single-line sequences.

    Returns:
        The records that were written.
    """
    kept = {e.protein_name for e in read_fasta(filtered_fasta)}
    by_protein: dict[str, list[FastaEntry]] = defaultdict(list)
    for entry in read_fasta(full_fasta):
        if entry.protein_name in kept:
            by_protein[entry.protein_name].append(entry)

    written: list[FastaEntry] = []
    for protein in sorted(by_protein):
        written.extend(sorted(by_protein[protein], key=lambda e: (e.chain, e.oligomeric)))
    write_fasta(output_fasta, written)
    log.info("Wrote %d records for %d proteins to %s", len(written), len(by_protein), output_fasta)
    return written
