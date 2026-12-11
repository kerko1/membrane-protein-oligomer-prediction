"""Build AlphaFold 3 input JSON files.

AlphaFold 3 is run in two stages:

1. **MSA / data pipeline** (CPU, ``--run_inference=false``). One input JSON per *distinct
   chain* (:func:`build_msa_jsons`), named ``{pdb_id}_{chain}``. AF3 writes
   ``{out}/{job}/{job}_data.json`` containing the sequence plus its MSAs and templates.
2. **Inference** (GPU, ``--run_data_pipeline=false``). The per-chain ``_data.json`` files
   of a protein are merged (:func:`unite_msa_jsons`) and every chain is copied *n* times
   for each candidate oligomeric state n = 2..7 (:func:`homooligomerise`), giving
   ``{pdb_id}_{n}.json`` (:func:`msa_to_inference`).

Inference jobs are then split by size (:func:`count_tokens`, :func:`filter_by_tokens`)
so each one can be sent to a GPU with enough memory.
"""

from __future__ import annotations

import copy
import json
import logging
import re
import shutil
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

from . import STATES
from .chains import Protein, af3_chain_id
from .fasta import FastaEntry, PathLike

log = logging.getLogger(__name__)

#: JSON keys whose list values are written on one line by :func:`dump_compact_json`.
COMPACT_KEYS: tuple[str, ...] = ("queryIndices", "templateIndices", "id")

#: Token thresholds used to route inference jobs to GPUs (see docs/pipeline.md).
SMALL_MAX_TOKENS = 2048
MEDIUM_MAX_TOKENS = 3584


# --------------------------------------------------------------------------------------
# Generic JSON builders
# --------------------------------------------------------------------------------------
def protein_entry(chain_id: str | list[str], sequence: str) -> dict:
    """An AF3 ``sequences`` item for a protein chain (``id`` may be a list for copies)."""
    return {"protein": {"id": chain_id, "sequence": sequence}}


def af3_job(
    name: str,
    sequences: list[dict],
    model_seeds: Sequence[int] = (42,),
    dialect: str = "alphafold3",
    version: int = 1,
) -> dict:
    """An AF3 input job dictionary."""
    return {
        "name": name,
        "modelSeeds": list(model_seeds),
        "sequences": sequences,
        "dialect": dialect,
        "version": version,
    }


def write_json_files(jobs: Iterable[dict], out_dir: PathLike) -> int:
    """Write each job to ``{out_dir}/{job['name']}.json`` (indent 2). Returns the count."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    count = 0
    for job in jobs:
        with open(out / f"{job['name']}.json", "w") as handle:
            json.dump(job, handle, indent=2)
        count += 1
    return count


def dump_compact_json(data: dict, path: PathLike, compact_keys: Sequence[str] = COMPACT_KEYS) -> None:
    """Write ``data`` as indented JSON, but put the lists under ``compact_keys`` on one line.

    MSA-bearing AF3 JSONs contain very long index lists; keeping them on one line keeps the
    files readable and much smaller. The output is still valid JSON with identical content.
    """
    text = json.dumps(data, indent=4)
    if compact_keys:
        keys = "|".join(re.escape(k) for k in compact_keys)
        pattern = rf'("(?:{keys})":\s*\[)([^\]]*?)(\])'
        text = re.sub(
            pattern,
            lambda m: m.group(1) + re.sub(r"\s+", " ", m.group(2)).strip() + m.group(3),
            text,
            flags=re.DOTALL,
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


# --------------------------------------------------------------------------------------
# Stage 1: MSA inputs
# --------------------------------------------------------------------------------------
def build_msa_jsons(proteins: Iterable[Protein], model_seeds: Sequence[int] = (42,)) -> list[dict]:
    """One single-chain AF3 job per distinct chain, named ``{protein}_{chain}``."""
    jobs = []
    for protein in proteins:
        for chain in protein.chains.values():
            jobs.append(
                af3_job(
                    f"{protein.name}_{chain.chain_id}",
                    [protein_entry(chain.chain_id, chain.sequence)],
                    model_seeds=model_seeds,
                )
            )
    return jobs


# --------------------------------------------------------------------------------------
# Stage 2: inference inputs
# --------------------------------------------------------------------------------------
def find_msa_outputs(msa_dir: PathLike) -> dict[str, dict[str, Path]]:
    """Index AF3 data-pipeline output directories named ``{protein}_{chain}``.

    Returns:
        ``{protein: {chain_id: directory}}``. Directory names that do not split into
        exactly two ``_``-separated fields are ignored.
    """
    found: dict[str, dict[str, Path]] = defaultdict(dict)
    for directory in sorted(Path(msa_dir).iterdir()):
        if not directory.is_dir():
            continue
        parts = directory.name.split("_")
        if len(parts) != 2:
            log.warning("Ignoring unexpected MSA output directory %s", directory)
            continue
        protein, chain = parts
        found[protein][chain] = directory
    return dict(found)


def unite_msa_jsons(protein: str, chain_dirs: dict[str, Path]) -> dict:
    """Merge the per-chain ``_data.json`` files of one protein into a single AF3 job.

    Chain A (case-insensitive) is used as the template; the ``sequences`` entries of the
    other chains are appended in chain-ID order. The job is renamed to ``protein``.
    """
    data = {}
    for chain, directory in chain_dirs.items():
        data_file = directory / f"{directory.name}_data.json"
        data[chain] = json.loads(data_file.read_text())

    order = sorted(data, key=lambda c: (c.upper() != "A", c.upper()))
    template = data[order[0]]
    template["name"] = protein
    for chain in order[1:]:
        template["sequences"].append(data[chain]["sequences"][0])
    return template


def homooligomerise(job: dict, n: int) -> dict:
    """Return a copy of ``job`` in which every sequence is present ``n`` times.

    Copies are expressed through AF3's list-valued ``id`` field: with two distinct
    sequences and n = 3 the first gets ``["A", "B", "C"]`` and the second
    ``["D", "E", "F"]``. The job name gets the suffix ``_{n}``.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    result = copy.deepcopy(job)
    result["name"] = f"{result['name']}_{n}"
    ids = [af3_chain_id(i) for i in range(n * len(result["sequences"]))]
    for k, seq in enumerate(result["sequences"]):
        seq["protein"]["id"] = ids[k * n : (k + 1) * n]
    return result


def msa_to_inference(msa_dir: PathLike, out_dir: PathLike, states: Iterable[int] = STATES) -> int:
    """Create ``{out_dir}/{protein}_{n}.json`` for every protein in ``msa_dir`` and every n.

    Returns:
        Number of JSON files written.
    """
    states = list(states)
    written = 0
    for protein, chain_dirs in sorted(find_msa_outputs(msa_dir).items()):
        try:
            united = unite_msa_jsons(protein, chain_dirs)
        except (OSError, json.JSONDecodeError, KeyError, IndexError) as err:
            log.warning("Skipping %s: could not read MSA output (%s)", protein, err)
            continue
        for n in states:
            dump_compact_json(homooligomerise(united, n), Path(out_dir) / f"{protein}_{n}.json")
            written += 1
    log.info("%d inference JSON files written to %s", written, out_dir)
    return written


def build_inference_jsons_without_msa(
    entries: Iterable[FastaEntry],
    states: Iterable[int] = STATES,
    model_seeds: Sequence[int] = (42,),
) -> list[dict]:
    """Inference jobs straight from FASTA, with no MSA (AF3 then runs its own data pipeline).

    This is the port of the original ``json_builder.py``. Each protein's chains are
    repeated n times; every copy gets its own single-letter chain ID entry.
    """
    groups: dict[str, list[str]] = defaultdict(list)
    for entry in entries:
        groups[entry.protein_name].append(entry.sequence)

    jobs = []
    for name, seqs in groups.items():
        for n in states:
            sequences = []
            for _ in range(n):
                for seq in seqs:
                    sequences.append(protein_entry(af3_chain_id(len(sequences)), seq))
            jobs.append(af3_job(f"{name}_{n}", sequences, model_seeds=model_seeds))
    return jobs


# --------------------------------------------------------------------------------------
# Job sizing
# --------------------------------------------------------------------------------------
def count_tokens(job: dict) -> int:
    """Approximate AF3 token count: sum over sequences of (number of copies x length)."""
    tokens = 0
    for seq in job["sequences"]:
        protein = seq["protein"]
        ids = protein["id"]
        copies = len(ids) if isinstance(ids, list) else 1
        tokens += copies * len(protein["sequence"])
    return tokens


def size_class(tokens: int) -> str:
    """``small`` (< 2048), ``medium`` (2048-3584) or ``large`` (> 3584)."""
    if tokens < SMALL_MAX_TOKENS:
        return "small"
    if tokens <= MEDIUM_MAX_TOKENS:
        return "medium"
    return "large"


def token_report(json_dir: PathLike) -> dict[str, int]:
    """``{job_name: tokens}`` for every ``*.json`` in ``json_dir``, sorted by file name."""
    report = {}
    for file in sorted(Path(json_dir).glob("*.json")):
        job = json.loads(file.read_text())
        report[job["name"]] = count_tokens(job)
    return report


def filter_by_tokens(in_dir: PathLike, out_dir: PathLike, min_tokens: int, max_tokens: int) -> tuple[int, int]:
    """Copy JSON jobs with ``min_tokens <= tokens < max_tokens`` from ``in_dir`` to ``out_dir``.

    Returns:
        ``(copied, not_copied)``.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    copied = skipped = 0
    for file in sorted(f for f in Path(in_dir).iterdir() if f.is_file() and f.suffix == ".json"):
        tokens = count_tokens(json.loads(file.read_text()))
        if min_tokens <= tokens < max_tokens:
            shutil.copy2(file, out / file.name)
            copied += 1
        else:
            skipped += 1
    log.info("Copied %d jobs with %d <= tokens < %d; %d outside range", copied, min_tokens, max_tokens, skipped)
    return copied, skipped


# --------------------------------------------------------------------------------------
# QC
# --------------------------------------------------------------------------------------
def first_sequence(json_file: PathLike) -> str:
    """The first protein sequence in an AF3 JSON file."""
    return json.loads(Path(json_file).read_text())["sequences"][0]["protein"]["sequence"]


def compare_sequences(dir_a: PathLike, dir_b: PathLike, file_names: Iterable[str]) -> list[str]:
    """Return the file names whose first sequence is identical in ``dir_a`` and ``dir_b``.

    Used to check that MSAs computed elsewhere belong to exactly the same sequences
    before reusing them.
    """
    matching = []
    for name in file_names:
        try:
            same = first_sequence(Path(dir_a) / name) == first_sequence(Path(dir_b) / name)
        except (OSError, KeyError, IndexError, json.JSONDecodeError) as err:
            log.warning("Could not compare %s: %s", name, err)
            continue
        if same:
            matching.append(name)
        else:
            log.info("Sequences differ for %s", name)
    return matching
