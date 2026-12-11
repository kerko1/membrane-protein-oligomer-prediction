"""Tests of the shell scripts, using fake ``cd-hit`` and ``sbatch`` executables."""

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest
from conftest import SCRIPTS, make_run

ALL_SCRIPTS = sorted(SCRIPTS.glob("*.sh")) + sorted((SCRIPTS / "slurm").glob("*.slurm"))
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")


def _exe(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/usr/bin/env bash\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def _run(cmd, env=None, cwd=None, input_text=None):
    full_env = {**os.environ, **(env or {})}
    return subprocess.run(cmd, env=full_env, cwd=cwd, capture_output=True, text=True, input=input_text)


@pytest.mark.parametrize("script", ALL_SCRIPTS, ids=lambda p: p.name)
def test_bash_syntax(script):
    assert _run(["bash", "-n", str(script)]).returncode == 0


@pytest.mark.parametrize("script", ALL_SCRIPTS, ids=lambda p: p.name)
def test_shellcheck(script):
    if shutil.which("shellcheck") is None:
        pytest.skip("shellcheck not installed")
    res = _run(["shellcheck", "-S", "warning", str(script)])
    assert res.returncode == 0, res.stdout


# --------------------------------------------------------------------------------------
# run_cd_hit.sh
# --------------------------------------------------------------------------------------
@pytest.fixture
def fake_cdhit(tmp_path):
    calls = tmp_path / "cdhit_calls.txt"
    exe = _exe(
        tmp_path / "bin" / "cd-hit",
        f"""
echo "$@" >> {calls}
while [[ $# -gt 0 ]]; do case $1 in -i) in=$2; shift 2;; -o) out=$2; shift 2;; *) shift;; esac; done
[[ -n "${{CDHIT_FAIL:-}}" ]] && {{ echo "boom" >&2; exit 1; }}
cp "$in" "$out"; echo "clusters" > "$out.clstr"
""",
    )
    return exe, calls


def test_cd_hit_runs_five_decreasing_steps(tmp_path, fake_cdhit):
    exe, calls = fake_cdhit
    inp = tmp_path / "in.fasta"
    inp.write_text(">a_A_2\nMKT\n")
    out = tmp_path / "out.fasta"
    res = _run(
        ["bash", str(SCRIPTS / "run_cd_hit.sh"), str(inp), str(out)],
        env={"CD_HIT": str(exe), "CD_HIT_LOG": str(tmp_path / "logs" / "cd.log"), "CD_HIT_ARGS": "-T 4"},
    )
    assert res.returncode == 0, res.stderr
    assert out.read_text() == inp.read_text()
    assert not (tmp_path / "out.fasta.clstr").exists()
    lines = calls.read_text().splitlines()
    assert [(line.split("-c ")[1].split()[0], line.split("-n ")[1].split()[0]) for line in lines] == [
        ("0.9", "5"),
        ("0.75", "5"),
        ("0.60", "4"),
        ("0.50", "3"),
        ("0.40", "2"),
    ]
    assert all(line.endswith("-T 4") for line in lines)
    assert lines[0].startswith(f"-i {inp}")
    assert f"-o {out}" in lines[-1]
    assert "=== STEP 5" in (tmp_path / "logs" / "cd.log").read_text()


def test_cd_hit_failure_is_reported(tmp_path, fake_cdhit):
    exe, _ = fake_cdhit
    inp = tmp_path / "in.fasta"
    inp.write_text(">a\nM\n")
    res = _run(
        ["bash", str(SCRIPTS / "run_cd_hit.sh"), str(inp), str(tmp_path / "o.fasta")],
        env={"CD_HIT": str(exe), "CD_HIT_LOG": str(tmp_path / "cd.log"), "CDHIT_FAIL": "1"},
    )
    assert res.returncode == 1
    assert "step 1 failed" in res.stderr


def test_cd_hit_usage_and_missing_input(tmp_path, fake_cdhit):
    exe, _ = fake_cdhit
    assert _run(["bash", str(SCRIPTS / "run_cd_hit.sh")]).returncode == 1
    res = _run(
        ["bash", str(SCRIPTS / "run_cd_hit.sh"), str(tmp_path / "nope"), str(tmp_path / "o")], env={"CD_HIT": str(exe)}
    )
    assert res.returncode == 1 and "does not exist" in res.stderr


# --------------------------------------------------------------------------------------
# submit_inference.sh
# --------------------------------------------------------------------------------------
@pytest.fixture
def fake_sbatch(tmp_path):
    calls = tmp_path / "sbatch_calls.txt"
    counter = tmp_path / "jobid"
    counter.write_text("100")
    exe = _exe(
        tmp_path / "bin" / "sbatch",
        f"""
id=$(( $(cat {counter}) + 1 )); echo $id > {counter}
printf '%s\\n' "$@" > {tmp_path}/sbatch_args_$id.txt
echo "$@" >> {calls}
echo "Submitted batch job $id"
""",
    )
    return exe, calls


def _inference_inputs(tmp_path, names):
    inp = tmp_path / "inference_input" / "small"
    inp.mkdir(parents=True)
    for n in names:
        (inp / f"{n}.json").write_text("{}")
    return inp


def test_submit_inference_skips_completed_including_timestamped(tmp_path, fake_sbatch):
    exe, calls = fake_sbatch
    inp = _inference_inputs(tmp_path, ["1abc_2", "1abc_3", "1abc_4", "2xyz_2", "2xyz_3"])
    out = tmp_path / "runs"
    make_run(out, "1abc_2", 0.5)  # done
    make_run(out, "1abc_3_20261027_141503", 0.5)  # done (re-run dir)
    make_run(out, "1abc_4", None, None, cif=False)  # started, no model -> pending
    make_run(out, "x1abc_2", 0.5)  # must NOT count for 1abc_2 / 2xyz_2

    res = _run(
        ["bash", str(SCRIPTS / "submit_inference.sh"), "-i", str(inp), "-o", str(out), "-t", "2", "-p", "quad56"],
        env={"SBATCH": str(exe), "LOG_ROOT": str(tmp_path / "logs"), "PROJECT_DIR": str(tmp_path)},
    )
    assert res.returncode == 0, res.stderr
    assert "5 jobs: 2 already complete, 3 pending" in res.stdout

    log_dir = next((tmp_path / "logs").iterdir())
    pending = (log_dir / "pending_jobs.txt").read_text().splitlines()
    assert [p.split(":")[0] for p in pending] == ["1abc_4", "2xyz_2", "2xyz_3"]
    assert pending[0].split(":")[1] == str(inp)
    manifest = (log_dir / "manifest.csv").read_text().splitlines()
    assert manifest[1:] == ["1abc_2,-,-,SKIPPED,-,-,-", "1abc_3,-,-,SKIPPED,-,-,-"]

    args = (tmp_path / "sbatch_args_101.txt").read_text().splitlines()
    assert "--array=1-3%2" in args
    assert "--nodelist=quad-5,quad-6" in args and "--mem=24G" in args
    export = next(a for a in args if a.startswith("--export="))
    assert "GPU_PROFILE=ptxas_xla" in export and f"OUTPUT_DIR={out}" in export
    assert args[-1].endswith("af3_inference.slurm")


def test_submit_inference_chunks_and_chains(tmp_path, fake_sbatch):
    exe, calls = fake_sbatch
    inp = _inference_inputs(tmp_path, [f"p{i:03d}_2" for i in range(5)])
    res = _run(
        ["bash", str(SCRIPTS / "submit_inference.sh"), "-i", str(inp), "-o", str(tmp_path / "runs")],
        env={
            "SBATCH": str(exe),
            "LOG_ROOT": str(tmp_path / "logs"),
            "MAX_ARRAY_SIZE": "2",
            "PROJECT_DIR": str(tmp_path),
        },
    )
    assert res.returncode == 0, res.stderr
    lines = calls.read_text().splitlines()
    assert len(lines) == 3
    assert "--array=1-2%2" in lines[0] and "--dependency" not in lines[0]
    assert "--dependency=afterany:101" in lines[1]
    assert "--array=1-1%1" in lines[2] and "--dependency=afterany:102" in lines[2]
    assert "GPU_PROFILE=unified_memory" in lines[0]


def test_submit_inference_nothing_pending_and_dry_run(tmp_path, fake_sbatch):
    exe, calls = fake_sbatch
    inp = _inference_inputs(tmp_path, ["1abc_2", "1abc_3"])
    out = tmp_path / "runs"
    env = {"SBATCH": str(exe), "LOG_ROOT": str(tmp_path / "logs"), "PROJECT_DIR": str(tmp_path)}
    res = _run(["bash", str(SCRIPTS / "submit_inference.sh"), "-i", str(inp), "-o", str(out), "--dry-run"], env=env)
    assert res.returncode == 0 and "Dry run" in res.stdout
    make_run(out, "1abc_2", 0.5)
    make_run(out, "1abc_3", 0.5)
    res = _run(["bash", str(SCRIPTS / "submit_inference.sh"), "-i", str(inp), "-o", str(out)], env=env)
    assert res.returncode == 0 and "No pending jobs" in res.stdout
    assert not calls.exists()
    # the manifest lists the skipped jobs (the original script lost them here)
    newest = sorted((tmp_path / "logs").iterdir())[-1]
    assert len((newest / "manifest.csv").read_text().splitlines()) == 3


def test_submit_inference_requires_args(tmp_path):
    res = _run(["bash", str(SCRIPTS / "submit_inference.sh"), "-i", str(tmp_path)])
    assert res.returncode == 1 and "-i and -o are required" in res.stderr
    res = _run(
        ["bash", str(SCRIPTS / "submit_inference.sh"), "-i", "a", "-o", "b", "-p", "nope"],
        env={"LOG_ROOT": str(tmp_path / "l")},
    )
    assert res.returncode == 1


# --------------------------------------------------------------------------------------
# submit_msa.sh
# --------------------------------------------------------------------------------------
def test_submit_msa_missing_only(tmp_path, fake_sbatch):
    exe, calls = fake_sbatch
    inp = tmp_path / "msa_inputs"
    inp.mkdir()
    for n in ["1abc_A", "1abc_B", "2xyz_A"]:
        (inp / f"{n}.json").write_text("{}")
    out = tmp_path / "msa_runs"
    (out / "1abc_a").mkdir(parents=True)  # AF3 lower-cases names
    (out / "1abc_a" / "1abc_a_data.json").write_text("{}")
    (out / "2xyz_A").mkdir()  # empty dir = failed job

    env = {"SBATCH": str(exe), "INPUT_DIR": str(inp), "OUTPUT_DIR": str(out), "LOG_DIR": str(tmp_path / "logs")}
    res = _run(["bash", str(SCRIPTS / "submit_msa.sh"), "--missing-only", "-y"], env=env)
    assert res.returncode == 0, res.stderr
    assert "Inputs found: 3; to submit: 2" in res.stdout
    args = (tmp_path / "sbatch_args_101.txt").read_text().splitlines()
    assert "--array=1-2%5" in args
    list_file = Path(next(a for a in args if a.startswith("--export=")).split("LIST_FILE=")[1].split(",")[0])
    assert list_file.read_text().splitlines() == ["1abc_B.json", "2xyz_A.json"]

    # interactive "no" cancels
    res = _run(["bash", str(SCRIPTS / "submit_msa.sh")], env=env, input_text="n\n")
    assert res.returncode == 0 and "Cancelled" in res.stdout
    assert len(calls.read_text().splitlines()) == 1


# --------------------------------------------------------------------------------------
# flatten_json_dirs.sh
# --------------------------------------------------------------------------------------
def test_flatten_json_dirs(tmp_path):
    for name, files in {"a": ["a_data.json"], "b": ["x.json", "y.json"], "c": ["c.txt"], "d": []}.items():
        (tmp_path / name).mkdir()
        for f in files:
            (tmp_path / name / f).write_text(name)
    res = _run(["bash", str(SCRIPTS / "flatten_json_dirs.sh"), str(tmp_path)])
    assert res.returncode == 0
    assert (tmp_path / "a.json").read_text() == "a" and not (tmp_path / "a").exists()
    for kept in ["b", "c", "d"]:
        assert (tmp_path / kept).is_dir()
    assert "Flattened 1 directories; skipped 3" in res.stdout


# --------------------------------------------------------------------------------------
# af3_inference.slurm, run locally with a fake singularity
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("profile, expected", [("unified_memory", "triton"), ("ptxas_xla", "xla")])
def test_inference_slurm_job(tmp_path, profile, expected):
    calls = tmp_path / "singularity_calls.txt"
    fake_bin = tmp_path / "bin"
    _exe(fake_bin / "singularity", f'echo "$@" >> {calls}; env | grep ^SINGULARITYENV_ >> {calls} || true\n')
    joblist = tmp_path / "jobs.txt"
    joblist.write_text(f"1abc_2:{tmp_path}/in\n2xyz_3\n")
    env = {
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "JOBLIST": str(joblist),
        "BATCH_DIR": str(tmp_path / "batch"),
        "SLURM_ARRAY_TASK_ID": "2",
        "SLURM_JOB_ID": "77",
        "PROJECT_DIR": str(tmp_path),
        "GPU_PROFILE": profile,
        "LOG_DIR": str(tmp_path / "logs"),
    }
    res = _run(["bash", str(SCRIPTS / "slurm" / "af3_inference.slurm")], env=env)
    assert res.returncode == 0, res.stderr
    call = calls.read_text()
    assert f"--json_path={tmp_path}/batch/2xyz_3.json" in call
    assert f"--flash_attention_implementation={expected}" in call
    assert ("TF_FORCE_UNIFIED_MEMORY=true" in call) == (profile == "unified_memory")
    assert ("newer_ptxas" in call) == (profile == "ptxas_xla")
    manifest = (tmp_path / "logs" / "manifest.csv").read_text().splitlines()
    assert manifest[0].startswith("job_name,task_id")
    assert manifest[1].startswith("2xyz_3,2,") and ",SUCCESS," in manifest[1]

    env["SLURM_ARRAY_TASK_ID"] = "1"
    assert _run(["bash", str(SCRIPTS / "slurm" / "af3_inference.slurm")], env=env).returncode == 0
    assert f"--json_path={tmp_path}/in/1abc_2.json" in calls.read_text()

    env["SLURM_ARRAY_TASK_ID"] = "9"  # beyond the list: nothing to do
    res = _run(["bash", str(SCRIPTS / "slurm" / "af3_inference.slurm")], env=env)
    assert res.returncode == 0 and "No job" in res.stdout
