# Pipeline description

This document describes each step of the pipeline: what it does, the exact rules it
applies, the files it reads and writes, and why it is done that way. Commands assume the
project directory layout used on the cluster (`data/`, `logs/`, …).

## File naming conventions

| Thing | Pattern | Example |
|---|---|---|
| FASTA header | `>{pdb_id}_{chain}_{state}` | `>7a0w_A_3` = chain A of 7a0w, present 3 times |
| MSA-stage AF3 job | `{pdb_id}_{chain}` | `7a0w_A` |
| Inference AF3 job | `{pdb_id}_{n}`, n = 2..7 | `7a0w_5` |
| AF3 output directory | `{job}` or `{job}_YYYYMMDD_HHMMSS` | `7a0w_5_20261027_141503` |
| AF3 summary file | `{job}_summary_confidences.json` (always the original job name) | `7a0w_5_summary_confidences.json` |

PDB IDs must be four lower-case alphanumeric characters; chain IDs are upper-case letters.

## 1. Extract homo-oligomers from PDBTM — `homo-oligomers parse-pdbtm`

Input: the PDBTM XML dump. Output: `data/parsed.fasta`.

For each `<pdbtm ID=...>` entry, the `<SEQ>` of every `<CHAIN>` is read (whitespace
removed) and identical sequences are counted. The entry is kept if

* **homo-oligomer**: one distinct sequence, more than one chain; or
* **hetero-homo-oligomer**: several distinct sequences, all with the same copy number,
  and that number is greater than 2 (A3B3 and A4B4 are kept; A2B2 and A2B1 are not).

One FASTA record is written per distinct sequence, with chain letters A, B, … in order of
first appearance and the copy number as the state. Sequences are wrapped at 60
characters. Monomers and other heteromers are counted but not written.

## 2. Redundancy filtering — `scripts/run_cd_hit.sh`

Input: `parsed.fasta`. Output: `data/redun_filtered.fasta`.

CD-HIT is run five times, each on the previous output, at 90 %, 75 %, 60 %, 50 % and 40 %
sequence identity with word sizes 5, 5, 4, 3 and 2. Stepwise clustering is the approach the
CD-HIT user guide recommends for low thresholds, and CD-HIT requires smaller word sizes at
lower identities. The final set has no two chains above 40 % identity. The full CD-HIT
output is written to `logs/cd_hit_pipeline.log` (`CD_HIT_LOG`); extra arguments such as
threads and memory can be passed with `CD_HIT_ARGS="-T 4 -M 16000"`.

## 3. Restore chains — `homo-oligomers refill`

Input: `redun_filtered.fasta` and `parsed.fasta`. Output: `data/refill.fasta`.

CD-HIT works per chain, so it can keep chain A of an A3B3 protein and remove chain B (as
redundant with some other chain). Every protein with at least one chain left after
filtering gets **all** of its records back from `parsed.fasta`. Records are sorted by
protein, then chain, and written with single-line sequences.

`refill.fasta` is the final data set and the ground truth for the evaluation: the state
in its headers is the true oligomeric state.

## 4. MSA-stage inputs — `homo-oligomers build-msa-json`

Input: `refill.fasta`. Output: `data/msa_inputs/{pdb_id}_{chain}.json`.

Records are validated (PDB ID, chain ID, numeric state, amino-acid alphabet
`ACDEFGHIKLMNPQRSTVWYU`). Invalid records are skipped with a warning; a protein whose
chains disagree on the state or repeat a chain ID is dropped completely. One single-chain
AF3 job (model seed 42) is written per distinct chain, so each MSA is computed once and
reused for all six oligomeric states.

Steps 1-4 can be run as one job with `sbatch scripts/slurm/preprocess.slurm`.

## 5. AlphaFold 3 data pipeline — `scripts/submit_msa.sh`

Runs AF3 with `--run_inference=false` (CPU only: MSA and template search) for every file in
`data/msa_inputs/`, as a SLURM array (`scripts/slurm/af3_msa.slurm`, 16 CPUs, 62 GB,
24 h, at most 5 tasks at once by default). Each task waits a random 0-2 minutes before
starting, so that many tasks do not hit the shared databases simultaneously.

Output: `data/msa_runs/{job}/{job}_data.json`. `--missing-only` resubmits only the inputs
without such a file.

## 6. Inference inputs — `homo-oligomers msa-to-inference`, `tokens`, `filter-tokens`

Input: `data/msa_runs/`. Output: `data/inference_input/{pdb_id}_{n}.json`, n = 2..7.

The `_data.json` files of all chains of a protein are merged into one job (chain A first,
then the others in chain order), keeping their MSAs and templates. For each n, every
sequence entry gets n chain IDs (AF3's list-valued `id`, e.g. `["A","B","C"]`), so the
assembly contains n copies of each chain. Chain IDs after Z follow AF3's scheme
(AA, BA, CA, …). Long index lists (`queryIndices`, `templateIndices`, `id`) are written on
one line to keep the files small.

The size of a job is estimated as Σ (copies × sequence length), which is the number of AF3
tokens for a standard protein. Jobs are grouped by size so they can be sent to GPUs
with enough memory:

| Class | Tokens | Where it ran |
|---|---|---|
| small | < 2048 | any GPU (in practice quad-5 / quad-6, see below) |
| medium | 2048 - 3584 | quad-6 (48 GB) with unified memory |
| large | > 3584 | not attempted |

`homo-oligomers tokens DIR` prints the size of every job; `homo-oligomers filter-tokens IN OUT
--min A --max B` copies the jobs with A ≤ tokens < B.

## 7. AlphaFold 3 inference — `scripts/submit_inference.sh`

Runs AF3 with `--run_data_pipeline=false --run_inference=true` (one model seed, 42) for
every JSON under the input directory. The wrapper

* skips jobs that already have `{job}_model.cif`, in `{out}/{job}/` **or** in a timestamped
  re-run directory `{out}/{job}_YYYYMMDD_HHMMSS/`;
* writes a fresh log directory per call (`inference_logs/<timestamp>_<pid>/`) with the job
  lists and a `manifest.csv` (one line per job: skipped, success or failure, node, times);
* splits the pending jobs into arrays of at most 1000 tasks (the cluster's limit) and
  makes each array wait for the previous one (`--dependency=afterany`);
* runs at most `-t` tasks of an array at the same time.

The job script `scripts/slurm/af3_inference.slurm` has two GPU profiles, selected with
`-p`:

* `default` (`GPU_PROFILE=unified_memory`, 100 GB RAM, 24 h): sets
  `TF_FORCE_UNIFIED_MEMORY=true`, `XLA_PYTHON_CLIENT_PREALLOCATE=false` and
  `XLA_CLIENT_MEM_FRACTION=3.2`, so that JAX can spill GPU memory into host RAM, and uses
  triton flash attention. This was needed for medium jobs on the 48 GB card (quad-6):
  e.g. 4a82_6 (3468 tokens) otherwise fails with `RESOURCE_EXHAUSTED` asking for 52.6 GB;
  flash attention alone does not avoid that. `XLA_PYTHON_CLIENT_MEM_FRACTION` must not be
  set at the same time (JAX treats the combination as an error).
* `quad5` / `quad56` (`GPU_PROFILE=ptxas_xla`, 24 GB RAM, 2 h, nodes quad-5 or quad-5 +
  quad-6): bind-mounts a newer `ptxas` over the one in the container and uses XLA
  attention. The container's `ptxas` does not support quad-5's Blackwell GPU. This profile is
  for jobs up to about 2200 tokens. The rtx4500 node is not used: every job sent to it failed with
  `RESOURCE_EXHAUSTED`, including one of 1708 tokens.

The JAX compilation cache is kept per node (`jax_compilation_cache_<hostname>`) because
compiled kernels cannot be shared between GPU architectures.

Output: `data/inference_runs/{job}/` with `{job}_summary_confidences.json` and
`{job}_model.cif` (top-ranked of the five diffusion samples).

**AF3 re-runs.** If AF3 is run again for a job whose output directory is not empty, it
writes to `{job}_YYYYMMDD_HHMMSS/` but names the files inside after the original job.
Every step downstream looks results up by the canonical job name for this reason.

## 8. Results — `homo-oligomers aggregate`, `homo-oligomers evaluate`

`aggregate` writes one CSV row per job: `protein, state, dirname, status, iptm, ptm`.
`status` is `OK` or `NO_OUTPUT`. When a job has several valid result directories, the one
with the highest ipTM is reported (`dirname`).

`evaluate` uses the proteins with results for all six states. The **predicted state** is
the n with the highest ipTM; exact ties go to the lower n. It is compared with the
true state from `refill.fasta`. The TSV has one row per protein (true state, predicted
state, its ipTM, match, and the ipTM of every state); the accuracy is printed. Proteins without
a consistent true state are listed but not scored.

## 9. TMDet — `homo-oligomers tmdet`

For each protein with all six states, the states are ranked by ipTM (ties to the lower
state), and for each requested rank (default 1, 2, 3):

1. the model CIF is taken from the **same AF3 directory** that provided the ipTM;
2. it is converted with gemmi (`setup_entities`, `assign_label_seq_id`) so identical
   chains form one entity, as in wwPDB files. TMDet only recognises a structure as a
   homo-oligomer if this is so;
3. TMDet (symaxes build) is run with `-e <env> -pi <cif> -xo <xml> -po <tr.cif> -r`.
   `-fr` (fragment analysis) is **not** used: it prevents TMDet's symmetry check from
   running, and in tests on 1a0s and on an AF3 model (6kuw_4) leaving it out did not
   change the classification;
4. from the XML: `transmembrane` (yes/no), `isSymmetryAxes` of the membrane (yes/no),
   `qValue`, `tmType`.

Each rank has its own `rank{r}/tracking.csv` with one row per protein and a `status`:
`pending`, `done`, `failed` (TMDet error), `missing_cif` or `convert_failed`. The CSV is
saved (atomically) after every protein, so if the job is killed (for example by the
SLURM time limit) nothing is lost; running the command again only processes rows that are
still `pending` and adds proteins that have become complete since.
