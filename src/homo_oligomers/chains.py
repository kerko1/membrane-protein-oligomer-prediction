"""Validated protein-chain and protein-assembly objects, and AlphaFold 3 chain IDs."""

from __future__ import annotations

import logging
import string

from .fasta import PathLike, read_fasta

log = logging.getLogger(__name__)

#: The 20 standard amino acids plus selenocysteine (U).
AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWYU")


class ProteinChain:
    """A single polypeptide chain parsed from a ``>{name}_{chain}_{repeat}`` FASTA record.

    All attributes are validated on assignment and raise :class:`ValueError` if invalid:

    * ``name``: a 4-character, lower-case, alphanumeric PDB ID;
    * ``chain_id``: upper-case letters;
    * ``repeat``: a non-negative integer (string digits are accepted and converted);
    * ``sequence``: upper-case one-letter amino-acid codes from :data:`AMINO_ACIDS`.
    """

    def __init__(self, name: str, chain_id: str, repeat: str | int, sequence: str):
        self.name = name
        self.chain_id = chain_id
        self.repeat = repeat
        self.sequence = sequence

    @property
    def name(self) -> str:
        return self._name

    @name.setter
    def name(self, name: str) -> None:
        if len(name) != 4 or not name.isalnum() or not name.islower():
            raise ValueError(f"Invalid protein name: {name!r}")
        self._name = name

    @property
    def chain_id(self) -> str:
        return self._chain_id

    @chain_id.setter
    def chain_id(self, chain_id: str) -> None:
        if not (chain_id.isalpha() and chain_id.isupper()):
            raise ValueError(f"Invalid chain id: {chain_id!r} (protein {self.name})")
        self._chain_id = chain_id

    @property
    def repeat(self) -> int:
        return self._repeat

    @repeat.setter
    def repeat(self, repeat: str | int) -> None:
        if isinstance(repeat, bool) or not str(repeat).isdigit():
            raise ValueError(f"Invalid number of repeats: {repeat!r} (protein {self.name})")
        self._repeat = int(repeat)

    @property
    def sequence(self) -> str:
        return self._sequence

    @sequence.setter
    def sequence(self, sequence: str) -> None:
        forbidden = set(sequence) - AMINO_ACIDS
        if forbidden or not sequence:
            raise ValueError(f"Sequence contains invalid amino acids {sorted(forbidden)} (protein {self.name})")
        self._sequence = sequence

    def __repr__(self) -> str:
        return f"ProteinChain({self.name!r}, {self.chain_id!r}, {self.repeat}, {self.sequence[:10]!r}...)"


class Protein:
    """A protein assembly: one or more :class:`ProteinChain` objects with the same name.

    All chains must share the same ``repeat`` (oligomeric state) and have distinct chain IDs.
    """

    def __init__(self, chain: ProteinChain):
        self.name = chain.name
        self.repeats = chain.repeat
        self.chains: dict[str, ProteinChain] = {}
        self.add_chain(chain)

    def add_chain(self, chain: ProteinChain) -> None:
        if chain.name != self.name:
            raise ValueError(f"Chain {chain.name} does not belong to protein {self.name}")
        if chain.chain_id in self.chains:
            raise ValueError(f"Duplicate chain ID {chain.chain_id} in protein {self.name}")
        if chain.repeat != self.repeats:
            raise ValueError(f"Chains of protein {self.name} have different numbers of repeats")
        self.chains[chain.chain_id] = chain

    def __repr__(self) -> str:
        return f"Protein({self.name!r}, chains={list(self.chains)}, repeats={self.repeats})"


def parse_chains(fasta: PathLike) -> list[ProteinChain]:
    """Read a pipeline FASTA file into validated :class:`ProteinChain` objects.

    Records whose header is not ``name_chain_repeat`` or that fail validation are logged
    and skipped.
    """
    chains: list[ProteinChain] = []
    for entry in read_fasta(fasta):
        parts = entry.header.lstrip(">").split("_", 2)
        if len(parts) != 3 or not all(parts):
            log.warning("Invalid FASTA header, skipping: %s", entry.header)
            continue
        try:
            chains.append(ProteinChain(parts[0], parts[1], parts[2], entry.sequence))
        except ValueError as err:
            log.warning("Invalid FASTA record, skipping: %s", err)
    return chains


def build_protein_assemblies(chains: list[ProteinChain]) -> list[Protein]:
    """Group chains into :class:`Protein` objects by name.

    A protein with any inconsistent chain (duplicate chain ID or different repeat count)
    is dropped entirely. Proteins are returned in order of first appearance.
    """
    proteins: dict[str, Protein] = {}
    dropped: set[str] = set()
    for chain in chains:
        if chain.name in dropped:
            continue
        if chain.name not in proteins:
            proteins[chain.name] = Protein(chain)
            continue
        try:
            proteins[chain.name].add_chain(chain)
        except ValueError as err:
            log.warning("Could not assign chain to protein (%s); dropping %s", err, chain.name)
            dropped.add(chain.name)
            del proteins[chain.name]
    return list(proteins.values())


def af3_chain_id(index: int) -> str:
    """Return the AlphaFold 3 chain ID for the 0-based chain ``index``.

    AF3 uses A-Z for the first 26 chains, then a *reverse* spreadsheet scheme:
    26 -> ``AA``, 27 -> ``BA``, ..., 51 -> ``ZA``, 52 -> ``AB``, ...
    """
    letters = string.ascii_uppercase
    if index < 0:
        raise ValueError("Chain index must be non-negative")
    if index < 26:
        return letters[index]
    if index >= 26 * 27:
        raise ValueError(f"Chain index {index} is beyond the supported two-letter range")
    return letters[index % 26] + letters[index // 26 - 1]
