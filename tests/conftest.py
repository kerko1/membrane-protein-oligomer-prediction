"""Shared fixtures and helpers for building fake AlphaFold 3 output trees."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

DATA = Path(__file__).parent / "data"
REPO = Path(__file__).resolve().parent.parent
SCRIPTS = REPO / "scripts"


def make_run(runs_dir: Path, dirname: str, iptm: float | None, ptm: float | None = 0.5, cif: bool = True) -> Path:
    """Create a fake AF3 inference output directory.

    ``dirname`` may carry a timestamp suffix; files inside are named after the canonical
    job name (``protein_state``), exactly as AF3 does.
    """
    job = "_".join(dirname.split("_")[:2])
    d = runs_dir / dirname
    d.mkdir(parents=True, exist_ok=True)
    if iptm is not None or ptm is not None:
        (d / f"{job}_summary_confidences.json").write_text(json.dumps({"iptm": iptm, "ptm": ptm}))
    if cif:
        (d / f"{job}_model.cif").write_text(f"data_{job}\n# from {dirname}\n")
    return d


def make_complete_protein(runs_dir: Path, protein: str, iptms: dict[int, float]) -> None:
    for state, iptm in iptms.items():
        make_run(runs_dir, f"{protein}_{state}", iptm)


@pytest.fixture
def data_dir() -> Path:
    return DATA


@pytest.fixture
def truth_fasta(tmp_path: Path) -> Path:
    path = tmp_path / "refill.fasta"
    path.write_text(
        ">1aaa_A_3\nMKTAYIAK\n"
        ">2bbb_A_4\nGILGFVFT\n"
        ">3ccc_A_3\nAAAA\n>3ccc_B_3\nCCCC\n"
        ">4ddd_A_2\nWWWW\n>4ddd_B_5\nYYYY\n"  # inconsistent -> no ground truth
    )
    return path
