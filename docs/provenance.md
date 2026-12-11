# Provenance: original scripts → this repository

The code was developed as a set of scripts on the cluster (`/bigdisk/users/kornel/holigomers/src`,
copied to `thesis/code/v1/src`). This repository is a cleaned-up version of the same code.
The scientific logic (selection rules, CD-HIT thresholds, AF3 inputs and settings, token
thresholds, ipTM-based prediction, TMDet settings) is unchanged. The changes are:

* code is organised as a package with a command-line interface;
* hard-coded cluster paths are now arguments or environment variables (the old paths are the defaults);
* duplicate scripts are merged;
* the bugs and fragile spots listed below are fixed;
* tests and documentation are added.

## File mapping

| Original file | Now | Notes |
|---|---|---|
| `parse_xml.py` | `homo_oligomers/pdbtm.py`, `homo-oligomers parse-pdbtm` | same selection rules |
| `refill.py` | `homo_oligomers/fasta.py` (`refill`, `count_entries`), `homo-oligomers refill` / `count` | |
| `alphafold_pipeline.py` — `ProteinChain`, `Protein`, `parse_fasta` | `homo_oligomers/chains.py` | |
| `alphafold_pipeline.py` — `build_json`, `generate_json_files`, `build_msa()` | `homo_oligomers/af3_input.py`, `homo-oligomers build-msa-json` | |
| `alphafold_pipeline.py` — `get_protein_names`, `unite_jsons`, `get_af3_chain_id`, `homooligomerise`, `pretty_save_to_json`, `msa_to_iference` | `homo_oligomers/af3_input.py`, `homo-oligomers msa-to-inference` | |
| `alphafold_pipeline.py` — `estimate_tokens`, `filter_by_token` | `homo-oligomers tokens`, `homo-oligomers filter-tokens` | |
| `alphafold_pipeline.py` — `evaluate_predictions`, `get_af3_results`, `build_eval_df`, `test()` | replaced by `homo-oligomers evaluate` | the originals were unfinished (`evaluate_predictions` ran on hard-coded dummy data, `build_eval_df` only printed) |
| `json_builder.py` | `af3_input.build_inference_jsons_without_msa`, `homo-oligomers build-json` | n-mer JSONs without MSA; not on the main path (MSAs come from step 5) |
| `check_seq.py`, `generic.slurm` | `af3_input.compare_sequences`, `homo-oligomers compare-seqs` | one-off check that externally computed MSAs belong to the same sequences |
| `aggregate_results.py` | `homo_oligomers/results.py`, `homo-oligomers aggregate` | |
| `run_tmdet_pipeline.py` (v1) | — | superseded by v2 (see its docstring): v1 required a correct prediction, used `-fr` and no CIF conversion |
| `run_tmdet_pipeline_v2.py` (rank 1) + `run_tmdet_pipeline_v3.py` (ranks 2, 3) | `homo_oligomers/tmdet.py`, `homo-oligomers tmdet --ranks 1 2 3`, `scripts/slurm/tmdet.slurm` | merged; one CSV schema for all ranks |
| `run_cd_hit.sh` | `scripts/run_cd_hit.sh` | same thresholds and word sizes |
| `pre_proccess.sh` | `scripts/slurm/preprocess.slurm` | now ends with `build-msa-json` (the MSA-stage inputs used by step 5) instead of `json_builder.py` |
| `submit_af3.sh` + `submit_af3_failed.sh` | `scripts/submit_msa.sh` (`--missing-only`) | |
| `af3_msa.slurm` | `scripts/slurm/af3_msa.slurm` | |
| `run_inference.sh`, `run_inference1000.sh`, `rerun_inference1000.sh` | `scripts/submit_inference.sh` | merged: chunking + unique log dir + timestamp-aware completion check |
| `inference.slurm` | `scripts/slurm/af3_inference.slurm`, `GPU_PROFILE=unified_memory` (`-p default`) | |
| `inference_quad5_generic.slurm` | same script, `GPU_PROFILE=ptxas_xla` (`-p quad5`) | |
| `inference_quad56_generic.slurm` | same script, `GPU_PROFILE=ptxas_xla` (`-p quad56`) | |
| `inference_quad5.slurm`, `inference_parallel_small.slurm` | — | one-off recovery runs with hard-coded job lists; same settings as `quad5` / `quad56` |
| `run_single_inference.slurm`, `inference.slurm.bak_pre_oom_fix` | — | earlier versions of `inference.slurm` without the out-of-memory fix |
| `arrange.sh` | `scripts/flatten_json_dirs.sh` | made safe (see below) |
| `status_check.sh` | — | interactive progress monitor for the running project; depends on files that only existed on the cluster |
| `test_fasta_to_json.py`, `test_parse_xml.py`, `test_refill.py` | `tests/` | the old tests imported modules that no longer existed (`fasta_to_json`, `XMLParser`, `scripts.refill`) and could not run; their test cases are kept in the new suite |

## Bugs fixed

These could change results compared with the original scripts **only in the situations
described**. In all other cases the output is the same.

1. **TMDet used the wrong structure after AF3 re-runs** (`run_tmdet_pipeline_v2/v3.py`). The
   ipTM was taken from the best of several result directories for a job, but the CIF was taken
   from the un-suffixed directory if it existed. If a protein-state had more than one valid
   result directory and the best ipTM was in a timestamped one, TMDet analysed a different
   model than the one whose ipTM was ranked. Now both come from the same directory.
   *Only affects proteins with several valid result directories for the analysed state.*
2. **Timestamped directory pattern differed between scripts.** `aggregate_results.py` accepted
   `_YYYYMMDD_HHMMSS`, the TMDet scripts accepted any `_<digits>` suffixes. Both now use the
   AF3 format `_YYYYMMDD_HHMMSS`. *Only affects directories with other numeric suffixes.*
3. **`rerun_inference1000.sh` matched finished jobs too loosely** (`*${job}*`), so e.g. a
   finished `x1abc_2` would make `1abc_2` count as done. Now only `{job}/` and
   `{job}_YYYYMMDD_HHMMSS/` count.
4. **Empty manifest when nothing was pending** (`run_inference*.sh`): the completed-jobs file
   was deleted before it was read into the manifest.
5. **`parse_xml.py` imported `xml.etree.cElementTree`**, which was removed in Python 3.9.
   It now uses `xml.etree.ElementTree`. Also, XML without namespaces gave no entries
   (PDBTM uses a namespace, so the thesis data were not affected).
6. **`unite_jsons` relied on the path depth** (`str(dir).split("/")[2]`), which only worked
   for a two-component relative path such as `real_data/msa_runs`. It now uses the
   directory name. Chains are now merged in chain-ID order instead of file-system order,
   and chain A is found regardless of case (AF3 lower-cases output directory names).
7. **`json_builder.py` generated invalid chain IDs after Z** (`chr(ord('A') + i)` gives `[`,
   `\`, …). It now uses AF3's chain ID scheme.
8. **`check_seq.py` compared sequences character by character with `zip`**, so a sequence
   was reported as matching a longer sequence that starts with it. It now compares whole sequences.
9. **`submit_af3_failed.sh` treated any existing output directory as success**, even an
   empty one from a crashed job, and did not look for AF3's lower-cased directory names.
   Now an input counts as done only if `<name>_data.json` exists.
10. **`arrange.sh` could delete data**: with several files in a directory, each was moved
    to the same `<dir>.json` (overwriting the previous one) and the directory was then
    removed with `rm -r`. The new script only acts on directories that contain exactly one
    `.json` file, never overwrites, and removes directories with `rmdir`.
11. **`inference_quad5/56_generic.slurm`** used `LOG_DIR` without a default (`mkdir -p ""`
    fails if it is not exported); it now defaults to `$PROJECT_DIR/inference_logs`.
12. **`run_cd_hit.sh`** used `eval` on a string containing the file names; it now passes
    arguments directly, so file names with spaces or quotes work.
13. **Empty CIF files** were passed to TMDet; they are now reported as `convert_failed`.

## Other differences to be aware of

* **TMDet output layout for rank 1.** v2 wrote `rank1/{protein}_{state}/` with columns
  `predicted_state, match, winning_iptm`. All ranks now use the v3 layout and columns
  (`{protein}_{state}_rank{r}/`, `rank, state, iptm, rank1_match`). The values are the same.
  An existing v2 `rank1/tracking.csv` is not compatible; use a new results directory.
* **Ground truth.** As before, a protein whose FASTA records give different states is left out
  of the evaluation.
* **`homo-oligomers evaluate` is new code**: the original evaluation function was a stub. It
  implements the rule used by `run_tmdet_pipeline_v2.py` and `_v3.py` (argmax ipTM over
  2-7, ties to the lower state). Check that its accuracy matches the figure in the thesis.
