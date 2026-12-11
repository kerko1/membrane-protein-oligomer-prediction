"""Run TMDet on the top-ranked AlphaFold 3 assemblies and record membrane/symmetry results.

For every protein with results for all six states (2-7), the states are ranked by ipTM
(ties -> lower state) and, for each requested rank (1 = highest ipTM), the predicted
structure is

1. converted with gemmi (:func:`convert_cif`) so that identical chains share one entity,
   as in wwPDB files. TMDet's homo-oligomer detection relies on this;
2. passed to TMDet with ``-r`` and *without* ``-fr`` (fragment analysis disables
   TMDet's symmetry check);
3. summarised from the TMDet XML (:func:`parse_tmdet_xml`): ``transmembrane``,
   ``isSymmetryAxes``, ``qValue`` and ``tmType``.

The TMDet build used in the thesis is the ``symaxes`` branch (commit ``22a2cf6``, which
adds the ``isSymmetryAxes`` membrane attribute).

Progress is kept in ``{results_root}/rank{r}/tracking.csv``, saved after every candidate
(atomically), so the run can be killed (e.g. by a SLURM time limit) and simply restarted:
only rows still marked ``pending`` are processed, and newly completed proteins are added.

Layout::

    {results_root}/rank{r}/
        tracking.csv
        converted_cif/{protein}_{state}_rank{r}_converted.cif
        {protein}_{state}_rank{r}/{protein}_{state}_rank{r}_converted.xml
        {protein}_{state}_rank{r}/{protein}_{state}_rank{r}_converted.tr.cif
"""

from __future__ import annotations

import csv
import logging
import os
import subprocess
import time
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .fasta import PathLike
from .results import best_results, complete_proteins, load_ground_truth, rank_states

log = logging.getLogger(__name__)

#: XML namespace of TMDet output files.
NS = {"p": "https://pdbtm.unitmp.org"}

FIELDNAMES = [
    "protein",
    "rank",
    "state",
    "iptm",
    "true_state",
    "rank1_match",
    "status",
    "cif_path",
    "converted_cif_path",
    "xml_path",
    "tr_cif_path",
    "transmembrane",
    "is_symmetry_axes",
    "qvalue",
    "tm_type",
]

#: Possible values of the ``status`` column.
STATUSES = ("pending", "done", "failed", "missing_cif", "convert_failed")


@dataclass(frozen=True)
class TmdetConfig:
    """How to call TMDet.

    Attributes:
        binary: Path to the ``tmdet`` executable.
        env_file: Optional TMDet ``.env`` file passed with ``-e`` (configures the
            chemical-component dictionary and a writable cache directory).
        extra_args: Further arguments appended to every call (default ``("-r",)``).
    """

    binary: Path
    env_file: Path | None = None
    extra_args: tuple[str, ...] = ("-r",)

    def command(self, cif: Path, xml_out: Path, tr_cif_out: Path) -> list[str]:
        cmd = [str(self.binary)]
        if self.env_file is not None:
            cmd += ["-e", str(self.env_file)]
        cmd += ["-pi", str(cif), "-xo", str(xml_out), "-po", str(tr_cif_out), *self.extra_args]
        return cmd


def convert_cif(cif_file: PathLike, out_path: PathLike) -> None:
    """Group identical chains into shared entities (wwPDB convention) with gemmi."""
    import gemmi  # optional dependency: pip install "homo-oligomers[tmdet]"

    structure = gemmi.read_structure(str(cif_file))
    if len(structure) == 0 or structure[0].count_atom_sites() == 0:
        raise ValueError(f"{cif_file} contains no atoms")
    structure.setup_entities()
    structure.assign_label_seq_id()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    structure.make_mmcif_document().write_file(str(out_path))


def parse_tmdet_xml(xml_path: PathLike) -> dict[str, str]:
    """Extract ``transmembrane``, ``is_symmetry_axes``, ``qvalue`` and ``tm_type``.

    Missing values are returned as ``""``; a membrane without the ``isSymmetryAxes``
    attribute is reported as ``"no"``.
    """
    out = {"transmembrane": "", "is_symmetry_axes": "", "qvalue": "", "tm_type": ""}
    xml_path = Path(xml_path)
    if not xml_path.exists():
        return out
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError as err:
        log.warning("XML parse error for %s: %s", xml_path, err)
        return out
    out["transmembrane"] = root.get("transmembrane", "")
    raw = root.find("p:rawData", NS)
    if raw is not None:
        qvalue, tm_type = raw.find("p:qValue", NS), raw.find("p:tmType", NS)
        out["qvalue"] = (qvalue.text or "") if qvalue is not None else ""
        out["tm_type"] = (tm_type.text or "") if tm_type is not None else ""
    membrane = root.find("p:membranes/p:membrane", NS)
    if membrane is not None:
        out["is_symmetry_axes"] = membrane.get("isSymmetryAxes", "no")
    return out


def run_tmdet_on_cif(config: TmdetConfig, cif: Path, out_dir: Path, workdir: Path) -> tuple[bool, Path, Path]:
    """Run TMDet on ``cif``; outputs go to ``out_dir``. Returns ``(ok, xml, tr_cif)``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_file = out_dir / f"{cif.stem}.xml"
    tr_cif = out_dir / f"{cif.stem}.tr.cif"
    cmd = config.command(cif, xml_file, tr_cif)
    log.info("Running: %s", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True, cwd=workdir)
        return True, xml_file, tr_cif
    except (subprocess.CalledProcessError, OSError) as err:
        log.error("TMDet failed on %s: %s", cif, err)
        return False, xml_file, tr_cif


# --------------------------------------------------------------------------------------
# Candidate selection and tracking
# --------------------------------------------------------------------------------------
def find_candidates(runs_dir: PathLike, truth_fasta: PathLike, ranks: Iterable[int] = (1, 2, 3)) -> list[dict]:
    """One candidate per (complete protein, rank).

    Each candidate dict has the tracking-CSV identity fields plus ``cif`` (the model from
    the same AF3 directory whose ipTM was used).
    """
    truth = load_ground_truth(truth_fasta)
    complete = complete_proteins(best_results(runs_dir))
    candidates = []
    for protein in sorted(complete):
        results = complete[protein]
        ranked = rank_states({s: r.iptm for s, r in results.items()})
        true_state = truth.get(protein)
        rank1_match: bool | str = (ranked[0][0] == true_state) if true_state is not None else ""
        for rank in ranks:
            state, iptm = ranked[rank - 1]
            candidates.append(
                {
                    "protein": protein,
                    "rank": rank,
                    "state": state,
                    "iptm": round(iptm, 4),
                    "true_state": true_state if true_state is not None else "",
                    "rank1_match": rank1_match,
                    "cif": results[state].model_cif,
                }
            )
    return candidates


def tracking_path(results_root: Path, rank: int) -> Path:
    return results_root / f"rank{rank}" / "tracking.csv"


def load_tracking(path: Path) -> dict[str, dict]:
    """``{protein: row}`` from a tracking CSV (empty if the file does not exist)."""
    if not path.exists():
        return {}
    with open(path, newline="") as handle:
        return {row["protein"]: row for row in csv.DictReader(handle)}


def save_tracking(path: Path, rows: dict[str, dict]) -> None:
    """Write the tracking CSV atomically (temp file + rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows.values())
    os.replace(tmp, path)


def update_tracking(results_root: Path, candidates: list[dict], ranks: Iterable[int]) -> dict[int, dict[str, dict]]:
    """Add new candidates as ``pending``; existing rows are left untouched."""
    tracking = {}
    for rank in ranks:
        path = tracking_path(results_root, rank)
        rows = load_tracking(path)
        added = 0
        for c in candidates:
            if c["rank"] != rank or c["protein"] in rows:
                continue
            row = {k: "" for k in FIELDNAMES}
            row.update({k: c[k] for k in ("protein", "rank", "state", "iptm", "true_state", "rank1_match")})
            row["status"] = "pending"
            row["cif_path"] = str(c["cif"])
            rows[c["protein"]] = row
            added += 1
        save_tracking(path, rows)
        log.info("rank%d: %d newly added, %d tracked in total", rank, added, len(rows))
        tracking[rank] = rows
    return tracking


def process_pending(results_root: Path, rank: int, config: TmdetConfig) -> Counter:
    """Convert and run TMDet for every ``pending`` row of one rank. Returns status counts."""
    path = tracking_path(results_root, rank)
    rank_dir = path.parent
    rows = load_tracking(path)
    ran = 0
    start = time.time()
    for row in rows.values():
        if row["status"] != "pending":
            continue
        protein, state = row["protein"], row["state"]
        cif = Path(row["cif_path"])
        if not cif.is_file():
            log.warning("No model CIF for %s_%s (rank %d): %s", protein, state, rank, cif)
            row["status"] = "missing_cif"
            save_tracking(path, rows)
            continue

        stem = f"{protein}_{state}_rank{rank}"
        converted = rank_dir / "converted_cif" / f"{stem}_converted.cif"
        try:
            convert_cif(cif, converted)
        except Exception as err:  # gemmi raises a variety of exception types
            log.error("Could not convert %s: %s", cif, err)
            row["status"] = "convert_failed"
            save_tracking(path, rows)
            continue

        ok, xml_file, tr_cif = run_tmdet_on_cif(config, converted, rank_dir / stem, workdir=rank_dir)
        row.update(converted_cif_path=str(converted), xml_path=str(xml_file), tr_cif_path=str(tr_cif))
        if ok:
            row.update(parse_tmdet_xml(xml_file))
            row["status"] = "done"
        else:
            row["status"] = "failed"
        ran += 1
        save_tracking(path, rows)
        if ran % 20 == 0:
            elapsed = time.time() - start
            log.info("rank%d: %d processed, %.1f s/candidate", rank, ran, elapsed / ran)

    counts = Counter(row["status"] for row in rows.values())
    log.info("rank%d: %d TMDet runs this pass; status counts %s", rank, ran, dict(counts))
    return counts


def run_pipeline(
    runs_dir: PathLike,
    truth_fasta: PathLike,
    results_root: PathLike,
    config: TmdetConfig,
    ranks: Iterable[int] = (1, 2, 3),
) -> dict[int, Counter]:
    """Update the candidate lists, then process every pending candidate for each rank."""
    ranks = list(ranks)
    if any(r < 1 or r > 6 for r in ranks):
        raise ValueError("ranks must be between 1 and 6")
    results_root = Path(results_root)
    update_tracking(results_root, find_candidates(runs_dir, truth_fasta, ranks), ranks)
    return {rank: process_pending(results_root, rank, config) for rank in ranks}
