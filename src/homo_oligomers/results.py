"""Collect AlphaFold 3 inference results, aggregate them and evaluate state predictions.

Output layout produced by AF3 for a job named ``{protein}_{n}``::

    inference_runs/
        1abc_3/
            1abc_3_summary_confidences.json   <- contains "iptm" and "ptm"
            1abc_3_model.cif                  <- top-ranked model
        1abc_3_20261027_141503/               <- re-run: AF3 adds a timestamp suffix
            1abc_3_summary_confidences.json   <- ...but files keep the ORIGINAL job name

**Important:** when the target directory already exists and is not empty, AF3 writes to
a new directory with a ``_YYYYMMDD_HHMMSS`` suffix, but names the files inside it after
the *original* job name. Results must therefore be looked up by the canonical job name,
not by the directory name. Matching on the directory name silently treats every re-run
as missing (this caused real data loss during the project).

When a job has several valid result directories, the one with the highest ipTM is used,
and the structure for downstream analysis (TMDet) is taken from that same directory.

The predicted oligomeric state of a protein is the state with the highest ipTM among
n = 2..7; exact ties are broken in favour of the lower state.
"""

from __future__ import annotations

import csv
import json
import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from . import STATES
from .fasta import PathLike, read_fasta

log = logging.getLogger(__name__)

#: ``{protein}_{state}`` with an optional AF3 ``_YYYYMMDD_HHMMSS`` collision suffix.
JOB_DIR_RE = re.compile(r"^(?P<protein>[0-9a-zA-Z]+)_(?P<state>[2-7])(?:_\d{8}_\d{6})?$")


@dataclass(frozen=True)
class RunResult:
    """One AF3 output directory for job ``{protein}_{state}``."""

    protein: str
    state: int
    directory: Path
    iptm: float | None
    ptm: float | None

    @property
    def job_name(self) -> str:
        return f"{self.protein}_{self.state}"

    @property
    def model_cif(self) -> Path:
        """Path of the top-ranked model structure inside :attr:`directory`."""
        return self.directory / f"{self.job_name}_model.cif"


def parse_job_dir(name: str) -> tuple[str, int] | None:
    """Return ``(protein, state)`` for an AF3 output directory name, or ``None``."""
    m = JOB_DIR_RE.match(name)
    return (m["protein"], int(m["state"])) if m else None


def read_summary(directory: Path, job_name: str) -> tuple[float | None, float | None] | None:
    """Read ``(iptm, ptm)`` from ``{directory}/{job_name}_summary_confidences.json``.

    Returns ``None`` if the file is missing or unreadable.
    """
    path = directory / f"{job_name}_summary_confidences.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as err:
        log.warning("Unreadable %s: %s", path, err)
        return None
    return data.get("iptm"), data.get("ptm")


def scan_inference_runs(runs_dir: PathLike) -> dict[str, list[RunResult]]:
    """Find every AF3 output directory and its result, grouped by canonical job name.

    Returns:
        ``{job_name: [RunResult, ...]}``. Directories without a readable summary are not
        listed, but their job name is still present (with an empty list) so callers can
        report it as missing.
    """
    jobs: dict[str, list[RunResult]] = defaultdict(list)
    for directory in sorted(Path(runs_dir).iterdir()):
        if not directory.is_dir():
            continue
        parsed = parse_job_dir(directory.name)
        if parsed is None:
            continue
        protein, state = parsed
        job_name = f"{protein}_{state}"
        jobs.setdefault(job_name, [])
        summary = read_summary(directory, job_name)
        if summary is not None:
            jobs[job_name].append(RunResult(protein, state, directory, *summary))
    return dict(jobs)


def _iptm_key(result: RunResult) -> float:
    return result.iptm if result.iptm is not None else -1.0


def best_results(runs_dir: PathLike) -> dict[str, dict[int, RunResult]]:
    """``{protein: {state: RunResult}}``, keeping the highest-ipTM result per job.

    Results whose ipTM is missing are ignored.
    """
    best: dict[str, dict[int, RunResult]] = defaultdict(dict)
    for results in scan_inference_runs(runs_dir).values():
        valid = [r for r in results if r.iptm is not None]
        if valid:
            top = max(valid, key=_iptm_key)
            best[top.protein][top.state] = top
    return dict(best)


def aggregate(runs_dir: PathLike, out_csv: PathLike) -> list[list]:
    """Write one row per canonical job: ``protein, state, dirname, status, iptm, ptm``.

    ``status`` is ``OK`` (``dirname`` is the best-ipTM directory) or ``NO_OUTPUT``
    (``dirname`` is the job name, ipTM/pTM empty). Rows are sorted by job name.
    """
    rows: list[list] = []
    multi_valid = 0
    for job_name, results in sorted(scan_inference_runs(runs_dir).items()):
        protein, state = job_name.rsplit("_", 1)
        if not results:
            rows.append([protein, state, job_name, "NO_OUTPUT", "", ""])
            continue
        multi_valid += len(results) > 1
        best = max(results, key=_iptm_key)
        rows.append([protein, state, best.directory.name, "OK", best.iptm, best.ptm])

    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["protein", "state", "dirname", "status", "iptm", "ptm"])
        writer.writerows(rows)

    n_ok = sum(r[3] == "OK" for r in rows)
    log.info(
        "%d canonical jobs: %d OK, %d NO_OUTPUT, %d with several valid results (best ipTM used) -> %s",
        len(rows),
        n_ok,
        len(rows) - n_ok,
        multi_valid,
        out_csv,
    )
    return rows


# --------------------------------------------------------------------------------------
# Ground truth and evaluation
# --------------------------------------------------------------------------------------
def load_ground_truth(fasta: PathLike) -> dict[str, int]:
    """``{protein: true oligomeric state}`` from a ``name_chain_state`` FASTA.

    Proteins whose records disagree on the state, or have malformed headers, are omitted.
    """
    states: dict[str, set[int]] = defaultdict(set)
    for entry in read_fasta(fasta):
        parts = entry.header.lstrip(">").split("_")
        if len(parts) != 3:
            continue
        try:
            states[parts[0]].add(int(parts[2]))
        except ValueError:
            continue
    return {name: next(iter(s)) for name, s in states.items() if len(s) == 1}


def rank_states(state_iptm: dict[int, float]) -> list[tuple[int, float]]:
    """States sorted by ipTM, highest first; exact ties go to the lower state."""
    return sorted(state_iptm.items(), key=lambda kv: (-kv[1], kv[0]))


def complete_proteins(best: dict[str, dict[int, RunResult]], states=STATES) -> dict[str, dict[int, RunResult]]:
    """Only the proteins that have a result for every state in ``states``."""
    wanted = set(states)
    return {p: r for p, r in best.items() if set(r) == wanted}


def evaluate(runs_dir: PathLike, truth_fasta: PathLike, out_tsv: PathLike) -> dict[str, float]:
    """Compare the argmax-ipTM state with the true state for every complete protein.

    Writes a TSV with columns ``protein, true_state, predicted_state, predicted_iptm,
    match, iptm_2 .. iptm_7`` (sorted by protein) and returns summary metrics:
    ``n_proteins``, ``n_correct``, ``accuracy`` (0-1; NaN if no proteins).

    Proteins without a ground-truth state are written with an empty ``true_state`` and
    ``match`` and are excluded from the metrics.
    """
    truth = load_ground_truth(truth_fasta)
    complete = complete_proteins(best_results(runs_dir))

    header = ["protein", "true_state", "predicted_state", "predicted_iptm", "match"] + [f"iptm_{s}" for s in STATES]
    rows = []
    n_scored = n_correct = 0
    for protein in sorted(complete):
        state_iptm = {s: r.iptm for s, r in complete[protein].items()}
        predicted, predicted_iptm = rank_states(state_iptm)[0]
        true_state = truth.get(protein)
        match: bool | str = ""
        if true_state is not None:
            match = predicted == true_state
            n_scored += 1
            n_correct += match
        rows.append(
            [protein, true_state if true_state is not None else "", predicted, predicted_iptm, match]
            + [state_iptm[s] for s in STATES]
        )

    Path(out_tsv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_tsv, "w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(header)
        writer.writerows(rows)

    accuracy = n_correct / n_scored if n_scored else float("nan")
    log.info("%d/%d complete proteins predicted correctly (%.2f%%) -> %s", n_correct, n_scored, 100 * accuracy, out_tsv)
    return {"n_proteins": n_scored, "n_correct": n_correct, "accuracy": accuracy}
