# homo-oligomers

Predicting the oligomeric state of transmembrane homo-oligomers with AlphaFold 3.

This repository contains the code used in the thesis. Starting from the PDBTM database
of transmembrane protein structures, it:

1. extracts every homo-oligomer (and hetero-homo-oligomer such as A3B3) together with its
   true oligomeric state;
2. removes redundancy with CD-HIT (40 % sequence identity);
3. runs the AlphaFold 3 data pipeline (MSAs, templates) once per distinct chain;
4. predicts every protein as a 2-, 3-, 4-, 5-, 6- and 7-mer with AlphaFold 3 on a SLURM GPU cluster;
5. takes the state with the highest ipTM as the predicted oligomeric state and compares it
   with the true state;
6. runs TMDet on the best-scoring assemblies (ipTM ranks 1-3) to test whether they are
   placed correctly in the membrane and have a membrane-normal symmetry axis.

```
PDBTM XML ──parse-pdbtm──▶ parsed.fasta ──run_cd_hit.sh──▶ redun_filtered.fasta
                                │                                │
                                └────────────refill◀─────────────┘
                                               │
                                       refill.fasta (ground truth)
                                               │ build-msa-json
                                               ▼
                         msa_inputs/{pdb}_{chain}.json ──AF3 data pipeline (submit_msa.sh)──▶ msa_runs/
                                                                                              │ msa-to-inference
                                                                                              ▼
           inference_runs/ ◀──AF3 inference (submit_inference.sh)── inference_input/{pdb}_{2..7}.json
                 │                                                     (split by size: tokens, filter-tokens)
                 ├── aggregate ──▶ agg_results.csv
                 ├── evaluate  ──▶ evaluation.tsv (+ accuracy)
                 └── tmdet     ──▶ tmdet_results_by_rank/rank{1,2,3}/tracking.csv
```

Full details of every step, the file formats and the design decisions are in
[docs/pipeline.md](docs/pipeline.md). How the files in this repository relate to the
original scripts, and every bug that was fixed while cleaning them up, is recorded in
[docs/provenance.md](docs/provenance.md).

## Repository layout

```
homo-oligomers/
├── src/homo_oligomers/      Python package (all data handling)
│   ├── pdbtm.py             PDBTM XML -> FASTA
│   ├── fasta.py             FASTA I/O, refill after CD-HIT
│   ├── chains.py            validated chain/protein objects, AF3 chain IDs
│   ├── af3_input.py         AF3 input JSONs (MSA and inference stage), token sizing
│   ├── results.py           collect ipTM, aggregate, evaluate
│   ├── tmdet.py             TMDet post-processing (resumable)
│   └── cli.py               `homo-oligomers` command-line interface
├── scripts/                 cluster side (bash)
│   ├── run_cd_hit.sh        stepwise CD-HIT 90 -> 40 %
│   ├── submit_msa.sh        submit the AF3 data pipeline as a SLURM array
│   ├── submit_inference.sh  submit AF3 inference as chained SLURM arrays
│   ├── flatten_json_dirs.sh helper: <name>/x.json -> <name>.json
│   └── slurm/               SLURM job scripts
│       ├── preprocess.slurm    steps 1-4 in one job
│       ├── af3_msa.slurm       AF3 data pipeline, one chain per array task
│       ├── af3_inference.slurm AF3 inference, one job per array task
│       └── tmdet.slurm         TMDet post-processing
├── tests/                   pytest suite (Python code and shell scripts)
└── docs/                    pipeline description and provenance
```

## Installation

The Python package needs Python ≥ 3.10.

```bash
git clone <this repository> homo-oligomers
cd homo-oligomers
python -m venv .venv && source .venv/bin/activate
pip install -e ".[tmdet,test]"     # tmdet: gemmi for CIF conversion; test: pytest
homo-oligomers --help
```

or with conda:

```bash
conda env create -f environment.yml
conda activate homo-oligomers
```

### Dependencies

Python packages (installed automatically, also listed in `requirements.txt`):

| Package | Version | Used for |
|---|---|---|
| [tqdm](https://github.com/tqdm/tqdm) | ≥ 4.60 | progress bars while parsing PDBTM |
| [gemmi](https://gemmi.readthedocs.io) | ≥ 0.6 (optional extra `tmdet`) | entity consolidation of AF3 CIFs before TMDet |
| [pytest](https://pytest.org) | ≥ 7 (optional extra `test`) | test suite |

Everything else in the package is from the Python standard library.

External software (not installed by pip):

| Tool | Version used | Used for |
|---|---|---|
| [PDBTM](https://pdbtm.unitmp.org) XML dump | *fill in download date* | input data |
| [CD-HIT](https://github.com/weizhongli/cdhit) | *fill in* | redundancy filtering (`scripts/run_cd_hit.sh`) |
| [AlphaFold 3](https://github.com/google-deepmind/alphafold3) | AlphaPulldown container `af3_kosinski.sif` (*fill in version*) | MSAs and structure prediction |
| AlphaFold 3 model parameters | obtained from Google DeepMind under their terms of use | inference |
| TMDet (C++ version, *fill in source URL*) | `symaxes` branch, commit `22a2cf6` | membrane placement and symmetry axes |
| SLURM | — | job scheduling |
| Singularity / Apptainer | — | running the AF3 and preprocessing containers |
| bash ≥ 4.4, GNU coreutils, `flock` | — | shell scripts |

The AlphaFold 3 model parameters are not redistributable and are not part of this repository.

## Usage

All Python steps are available as `homo-oligomers <subcommand>` (or `python -m homo_oligomers`).
Every subcommand has `--help`.

### 1-4. Data preparation

```bash
homo-oligomers parse-pdbtm data/pdbtm.xml data/parsed.fasta
scripts/run_cd_hit.sh data/parsed.fasta data/redun_filtered.fasta
homo-oligomers refill data/redun_filtered.fasta data/parsed.fasta data/refill.fasta
homo-oligomers build-msa-json data/refill.fasta data/msa_inputs
```

or all four as one cluster job: `sbatch scripts/slurm/preprocess.slurm`.

### 5. AlphaFold 3 data pipeline (MSAs)

```bash
scripts/submit_msa.sh                 # all inputs
scripts/submit_msa.sh --missing-only  # resubmit only those without output
```

### 6. Inference inputs and size classes

```bash
homo-oligomers msa-to-inference data/msa_runs data/inference_input
homo-oligomers tokens data/inference_input                      # tokens and size class per job
homo-oligomers filter-tokens data/inference_input data/small_proteins_inference  --min 0    --max 2048
homo-oligomers filter-tokens data/inference_input data/medium_proteins_inference --min 2048 --max 3584
```

### 7. AlphaFold 3 inference

```bash
scripts/submit_inference.sh -i data/small_proteins_inference  -o data/inference_runs -p quad56
scripts/submit_inference.sh -i data/medium_proteins_inference -o data/inference_runs --quad6-only
scripts/submit_inference.sh -i data/inference_input -o data/inference_runs --dry-run   # what is still missing?
```

Already finished jobs are skipped, so the same command can be run again after failures.
GPU profiles (`-p`) and why they are needed are explained in [docs/pipeline.md](docs/pipeline.md#7-alphafold-3-inference).

### 8. Results

```bash
homo-oligomers aggregate data/inference_runs agg_results.csv
homo-oligomers evaluate  data/inference_runs data/refill.fasta evaluation.tsv
```

### 9. TMDet

```bash
homo-oligomers tmdet data/inference_runs data/refill.fasta data/tmdet_results_by_rank \
    --tmdet-bin tools/TmDet_symaxes/build/src/tmdet \
    --tmdet-env data/tmdet_results/.env_cif_writable \
    --ranks 1 2 3
# or: sbatch scripts/slurm/tmdet.slurm     (resubmit if it hits the time limit)
```

### Cluster configuration

The cluster scripts default to the paths used for the thesis
(`/bigdisk/users/kornel/holigomers`, …). On another system, set environment variables
instead of editing the scripts:

| Variable | Default | Meaning |
|---|---|---|
| `PROJECT_DIR` | `/bigdisk/users/kornel/holigomers` | project root on the cluster |
| `AF3_IMAGE` | `$PROJECT_DIR/af3_kosinski.sif` | AlphaFold 3 Singularity image |
| `AF3_SCRIPT` | `/app/AlphaPulldown/alphafold3/run_alphafold.py` | AF3 entry point inside the image |
| `AF3_WEIGHTS` | `$PROJECT_DIR/weights` | AF3 model parameters |
| `AF3_DB_DIR` | `/bigdisk/programs/alphafold/databases_v3/databases` | AF3 sequence/structure databases |
| `BIND_PATHS` | `/bigdisk:/bigdisk` | Singularity bind mount |
| `NEWPTXAS` | `$PROJECT_DIR/newer_ptxas/.../ptxas` | newer `ptxas` for the Blackwell GPU (quad-5) |
| `TMDET_BIN`, `TMDET_ENV` | see `scripts/slurm/tmdet.slurm` | TMDet executable and `.env` file |

The SLURM partitions (`rall`, `gpu`) and node names (`quad-5`, `quad-6`) in the scripts are
those of the thesis cluster.

## Tests

```bash
pip install -e ".[test]"
pytest
```

The suite (120 tests) covers every module and every shell script. Cluster tools are
replaced by small fakes (`cd-hit`, `sbatch`, `singularity`, `tmdet`), so the tests run on
any machine in about a second, without GPUs, AlphaFold 3 or SLURM. They check, among other
things:

* PDBTM parsing and the homo-/hetero-homo-oligomer rules on a small sample XML
  (`tests/data/pdbtm_mini.xml`);
* that CD-HIT is run in five steps with the right identity thresholds and word sizes;
* that chains dropped by CD-HIT are restored and the AF3 JSONs (chain IDs, copies, MSAs)
  are built correctly, including chain IDs beyond Z;
* that AF3 re-runs in timestamped directories are found and the best ipTM is used;
* the state prediction (including ties) and the accuracy calculation;
* the TMDet stage end to end with a fake TMDet, including resuming and failure statuses;
* that the submission scripts skip finished jobs, split arrays into chunks and chain them.

Tests run automatically on GitHub for Python 3.10-3.13 (`.github/workflows/tests.yml`).

