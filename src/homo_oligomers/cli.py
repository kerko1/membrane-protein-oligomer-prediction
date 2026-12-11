"""Command-line interface: ``homo-oligomers <subcommand> ...``.

Run ``homo-oligomers --help`` or ``homo-oligomers <subcommand> --help`` for details.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from . import STATES, __version__, af3_input, chains, fasta, pdbtm, results


def _cmd_parse_pdbtm(args: argparse.Namespace) -> int:
    res = pdbtm.pdbtm_to_fasta(args.xml, args.output, progress=not args.no_progress)
    print(f"{res.n_entries} entries found in {args.xml}")
    print(f"{res.n_homooligomers} homo-oligomers found")
    print(f"{res.n_heterohomooligomers} hetero-homo-oligomers found")
    print(f"Results saved to {args.output}")
    return 0


def _print_counts(label: str, path: str) -> None:
    c = fasta.count_entries(path)
    print(
        f"{label}: {c['total_chains']} chains, {c['homooligomers']} homo-oligomers, "
        f"{c['heterohomooligomers']} hetero-homo-oligomers"
    )


def _cmd_refill(args: argparse.Namespace) -> int:
    _print_counts("Redundancy-filtered", args.filtered)
    _print_counts("Unfiltered", args.full)
    fasta.refill(args.filtered, args.full, args.output)
    _print_counts("Refilled", args.output)
    return 0


def _cmd_count(args: argparse.Namespace) -> int:
    _print_counts(args.fasta, args.fasta)
    return 0


def _cmd_build_msa_json(args: argparse.Namespace) -> int:
    proteins = chains.build_protein_assemblies(chains.parse_chains(args.fasta))
    n = af3_input.write_json_files(af3_input.build_msa_jsons(proteins, args.seeds), args.out_dir)
    print(f"{n} MSA input JSON files for {len(proteins)} proteins written to {args.out_dir}")
    return 0


def _cmd_build_json(args: argparse.Namespace) -> int:
    entries = fasta.read_fasta(args.fasta)
    if not entries:
        print(f"No sequences found in {args.fasta}", file=sys.stderr)
        return 1
    jobs = af3_input.build_inference_jsons_without_msa(entries, args.states, args.seeds)
    n = af3_input.write_json_files(jobs, args.out_dir)
    print(f"{n} JSON files written to {args.out_dir}")
    return 0


def _cmd_msa_to_inference(args: argparse.Namespace) -> int:
    n = af3_input.msa_to_inference(args.msa_dir, args.out_dir, args.states)
    print(f"{n} inference JSON files written to {args.out_dir}")
    return 0


def _cmd_tokens(args: argparse.Namespace) -> int:
    report = af3_input.token_report(args.json_dir)
    print("job\ttokens\tsize_class")
    for name, tokens in report.items():
        print(f"{name}\t{tokens}\t{af3_input.size_class(tokens)}")
    return 0


def _cmd_filter_tokens(args: argparse.Namespace) -> int:
    copied, skipped = af3_input.filter_by_tokens(args.in_dir, args.out_dir, args.min, args.max)
    print(f"Copied {copied} files ({args.min} <= tokens < {args.max}); {skipped} outside range")
    return 0


def _cmd_compare_seqs(args: argparse.Namespace) -> int:
    names = [line.strip() for line in Path(args.names).read_text().splitlines() if line.strip()]
    matching = af3_input.compare_sequences(args.dir_a, args.dir_b, names)
    Path(args.output).write_text("".join(f"{n}\n" for n in matching))
    print(f"{len(matching)}/{len(names)} files have identical sequences; list written to {args.output}")
    return 0


def _cmd_aggregate(args: argparse.Namespace) -> int:
    rows = results.aggregate(args.runs_dir, args.output)
    ok = sum(r[3] == "OK" for r in rows)
    print(f"{len(rows)} jobs: {ok} OK, {len(rows) - ok} NO_OUTPUT -> {args.output}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    m = results.evaluate(args.runs_dir, args.truth, args.output)
    print(
        f"{m['n_correct']}/{m['n_proteins']} proteins predicted correctly ({100 * m['accuracy']:.2f}%) -> {args.output}"
    )
    return 0


def _cmd_tmdet(args: argparse.Namespace) -> int:
    from . import tmdet

    binary = args.tmdet_bin or os.environ.get("TMDET_BIN")
    if not binary:
        print("Give the TMDet executable with --tmdet-bin or $TMDET_BIN", file=sys.stderr)
        return 2
    env_file = args.tmdet_env or os.environ.get("TMDET_ENV")
    config = tmdet.TmdetConfig(Path(binary), Path(env_file) if env_file else None)
    counts = tmdet.run_pipeline(args.runs_dir, args.truth, args.results_root, config, args.ranks)
    for rank, c in counts.items():
        print(f"rank{rank}: {dict(c)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="homo-oligomers",
        description="AlphaFold 3 oligomeric-state prediction pipeline for transmembrane homo-oligomers.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True, metavar="<subcommand>")

    p = sub.add_parser("parse-pdbtm", help="PDBTM XML -> FASTA of homo-oligomers")
    p.add_argument("xml", help="PDBTM XML file")
    p.add_argument("output", help="output FASTA")
    p.add_argument("--no-progress", action="store_true", help="hide progress bars")
    p.set_defaults(func=_cmd_parse_pdbtm)

    p = sub.add_parser("refill", help="restore chains of proteins kept by CD-HIT")
    p.add_argument("filtered", help="CD-HIT output FASTA")
    p.add_argument("full", help="unfiltered FASTA (output of parse-pdbtm)")
    p.add_argument("output", help="output FASTA")
    p.set_defaults(func=_cmd_refill)

    p = sub.add_parser("count", help="count chains / proteins in a pipeline FASTA")
    p.add_argument("fasta")
    p.set_defaults(func=_cmd_count)

    p = sub.add_parser("build-msa-json", help="FASTA -> one AF3 data-pipeline JSON per chain")
    p.add_argument("fasta")
    p.add_argument("out_dir")
    p.add_argument("--seeds", type=int, nargs="+", default=[42], help="model seeds (default: 42)")
    p.set_defaults(func=_cmd_build_msa_json)

    p = sub.add_parser("build-json", help="FASTA -> AF3 n-mer JSONs without MSA (legacy)")
    p.add_argument("fasta")
    p.add_argument("out_dir")
    p.add_argument("--states", type=int, nargs="+", default=list(STATES), help="oligomeric states (default: 2-7)")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.set_defaults(func=_cmd_build_json)

    p = sub.add_parser("msa-to-inference", help="AF3 MSA outputs -> n-mer inference JSONs")
    p.add_argument("msa_dir", help="AF3 data-pipeline output directory")
    p.add_argument("out_dir")
    p.add_argument("--states", type=int, nargs="+", default=list(STATES), help="oligomeric states (default: 2-7)")
    p.set_defaults(func=_cmd_msa_to_inference)

    p = sub.add_parser("tokens", help="print token count and size class of each JSON")
    p.add_argument("json_dir")
    p.set_defaults(func=_cmd_tokens)

    p = sub.add_parser("filter-tokens", help="copy JSONs with min <= tokens < max")
    p.add_argument("in_dir")
    p.add_argument("out_dir")
    p.add_argument("--min", type=int, required=True)
    p.add_argument("--max", type=int, required=True)
    p.set_defaults(func=_cmd_filter_tokens)

    p = sub.add_parser("compare-seqs", help="list JSONs whose first sequence matches in two dirs")
    p.add_argument("dir_a")
    p.add_argument("dir_b")
    p.add_argument("names", help="text file with one JSON file name per line")
    p.add_argument("output", help="output list of matching names")
    p.set_defaults(func=_cmd_compare_seqs)

    p = sub.add_parser("aggregate", help="one CSV row per AF3 job with best ipTM/pTM")
    p.add_argument("runs_dir", help="AF3 inference output directory")
    p.add_argument("output", help="output CSV")
    p.set_defaults(func=_cmd_aggregate)

    p = sub.add_parser("evaluate", help="argmax-ipTM state vs. true state")
    p.add_argument("runs_dir")
    p.add_argument("truth", help="ground-truth FASTA (refilled)")
    p.add_argument("output", help="output TSV")
    p.set_defaults(func=_cmd_evaluate)

    p = sub.add_parser("tmdet", help="run TMDet on the rank-1..k ipTM structures (resumable)")
    p.add_argument("runs_dir")
    p.add_argument("truth", help="ground-truth FASTA (refilled)")
    p.add_argument("results_root", help="output directory (rank{r}/ subdirectories)")
    p.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 3], help="ipTM ranks (default: 1 2 3)")
    p.add_argument("--tmdet-bin", help="TMDet executable (or $TMDET_BIN)")
    p.add_argument("--tmdet-env", help="TMDet .env file passed with -e (or $TMDET_ENV)")
    p.set_defaults(func=_cmd_tmdet)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
