"""Extract homo-oligomers from the PDBTM XML dump.

PDBTM (https://pdbtm.unitmp.org) distributes all transmembrane protein entries as one
large XML file. Each ``<pdbtm ID="...">`` element contains one ``<CHAIN>`` element per
chain, each with a ``<SEQ>`` child holding the chain's sequence.

An entry is kept when it is either

* a **homo-oligomer**: more than one chain, all with the same sequence; or
* a **hetero-homo-oligomer**: more than one distinct sequence, every distinct sequence
  occurring the same number of times, and that number is greater than 2
  (e.g. A3B3 is kept, A2B2 and A2B are not).

For each kept entry, one FASTA record is written per *distinct* sequence::

    >{pdb_id}_{chain_letter}_{copies}

where ``chain_letter`` is A, B, ... in order of first appearance and ``copies`` is the
number of times that sequence occurs (the true oligomeric state used as ground truth).
"""

from __future__ import annotations

import logging
import os
import re
import textwrap
import xml.etree.ElementTree as ET
from collections import defaultdict
from typing import NamedTuple

from .fasta import PathLike, write_fasta

log = logging.getLogger(__name__)

#: Sequences in the output FASTA are wrapped at this width (as in the original script).
FASTA_WIDTH = 60


class ExtractionResult(NamedTuple):
    """Return value of :func:`extract_fasta_entries`."""

    entries: list[str]
    n_homooligomers: int
    n_heterohomooligomers: int
    n_entries: int


def _progress(iterable, **kwargs):
    """Wrap ``iterable`` in a tqdm progress bar if tqdm is installed."""
    try:
        from tqdm import tqdm
    except ImportError:  # pragma: no cover - tqdm is a declared dependency
        return iterable
    return tqdm(iterable, **kwargs)


def load_xml(xml_path: PathLike, chunk_size: int = 64 * 1024, progress: bool = True) -> ET.Element:
    """Parse an XML file incrementally (with a byte-level progress bar) and return its root."""
    parser = ET.XMLParser()
    file_size = os.path.getsize(xml_path)
    bar = None
    if progress:
        try:
            from tqdm import tqdm

            bar = tqdm(total=file_size, unit="B", unit_scale=True, desc="Loading XML")
        except ImportError:  # pragma: no cover
            bar = None
    with open(xml_path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            parser.feed(chunk)
            if bar is not None:
                bar.update(len(chunk))
    if bar is not None:
        bar.close()
    return parser.close()


def extract_namespaces(root: ET.Element) -> list[str]:
    """Return every distinct ``{namespace}`` prefix used by element tags, in document order."""
    namespaces: list[str] = []
    for element in root.iter():
        if element.tag.startswith("{"):
            namespace = element.tag.split("}")[0] + "}"
            if namespace not in namespaces:
                namespaces.append(namespace)
    return namespaces


def classify(counts: list[int]) -> tuple[bool, bool]:
    """Classify an entry from the copy number of each distinct chain sequence.

    Args:
        counts: For each distinct sequence, how many chains carry it.

    Returns:
        ``(is_homooligomer, is_heterohomooligomer)``.
    """
    n_chains = sum(counts)
    homo = len(counts) == 1 and n_chains > 1
    hetero_homo = len(counts) > 1 and all(c == counts[0] for c in counts) and all(c > 2 for c in counts)
    return homo, hetero_homo


def extract_fasta_entries(root: ET.Element, namespaces: list[str], progress: bool = False) -> ExtractionResult:
    """Build FASTA records for every homo- and hetero-homo-oligomer under ``root``.

    Args:
        root: Root element of the PDBTM XML.
        namespaces: Namespace prefixes to search (see :func:`extract_namespaces`). If empty,
            un-namespaced tags are searched.
        progress: Show a progress bar.
    """
    entries: list[str] = []
    n_homo = n_hetero = n_entries = 0

    for namespace in namespaces or [""]:
        elements = list(root.iter(namespace + "pdbtm"))
        iterator = _progress(elements, desc=f"Extracting {namespace or 'entries'}") if progress else elements
        for element in iterator:
            protein_name = element.get("ID", "").strip()
            n_entries += 1

            sequences: dict[str, int] = defaultdict(int)  # insertion order = first appearance
            for chain in element.iter(namespace + "CHAIN"):
                seq_el = chain.find(namespace + "SEQ")
                if seq_el is None or seq_el.text is None:
                    continue
                sequence = re.sub(r"\s+", "", seq_el.text)
                sequences[sequence] += 1

            homo, hetero_homo = classify(list(sequences.values()))
            if not (homo or hetero_homo):
                continue
            for index, (sequence, copies) in enumerate(sequences.items()):
                chain_id = chr(ord("A") + index)
                wrapped = textwrap.fill(sequence, width=FASTA_WIDTH)
                entries.append(f">{protein_name}_{chain_id}_{copies}\n{wrapped}")
            n_homo += homo
            n_hetero += hetero_homo

    return ExtractionResult(entries, n_homo, n_hetero, n_entries)


def pdbtm_to_fasta(xml_path: PathLike, fasta_path: PathLike, progress: bool = True) -> ExtractionResult:
    """Run the full extraction: load ``xml_path``, write the FASTA to ``fasta_path``."""
    root = load_xml(xml_path, progress=progress)
    result = extract_fasta_entries(root, extract_namespaces(root), progress=progress)
    write_fasta(fasta_path, result.entries)
    log.info(
        "%d entries in %s: %d homo-oligomers, %d hetero-homo-oligomers -> %s",
        result.n_entries,
        xml_path,
        result.n_homooligomers,
        result.n_heterohomooligomers,
        fasta_path,
    )
    return result
