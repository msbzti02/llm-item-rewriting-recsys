"""Command-line workflow for the CMP5104 item rewriting studies."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path


def arguments():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scope = ArgumentParser(add_help=False)
    scope.add_argument("--study", required=True, choices=("full", "reduced", "plot"))
    scope.add_argument("--dataset", required=True, choices=("amazon", "movielens20m", "foodcom"))
    scope.add_argument("--permit", type=Path, required=True, help="externally approved input permit")
    scope.add_argument("--permit-sha256", required=True, help="independently trusted SHA-256 of the permit")
    scope.add_argument("--output", type=Path, required=True, help="new output file")

    def step(name, description, *paths):
        item = commands.add_parser(name, help=description, parents=[scope])
        for name in paths:
            item.add_argument(f"--{name}", type=Path, required=True)
        return item

    def source_inputs(step_parser):
        step_parser.add_argument("--parent-graph", type=Path, help="original graph for projecting packets to a reduced graph")
        return step_parser

    step("prepare", "derive an original validation graph from authorized releases", "interactions", "metadata")
    step("import-graph", "import frozen training and validation arrays", "catalog", "train", "history", "seen", "targets")
    step("reduce", "construct the training-only fixed point on a validation graph", "graph")
    source_inputs(step("plan", "seal nested assignment and source-bound cases", "graph", "packets")).add_argument(
        "--tier", required=True, help="tier key from configs/study.json, or plot for the targeted study")
    step("generate", "settle a scoped plan with verified vLLM, reuses and Raw fallbacks", "plan", "ledger",
         "execution-permit", "qwen-manifest", "minilm-manifest").add_argument("--reuse", type=Path)
    step("import-deliveries", "revalidate compatible terminal JSONL rows without generating", "plan", "legacy-pairs", "minilm-manifest")
    source_inputs(step("encode", "produce the six matched vector matrices", "graph", "packets", "plan",
                       "minilm-manifest", "cache")).add_argument("--deliveries", type=Path)
    evaluation = step("evaluate", "score a tier on a fixed graph", "graph", "bundle")
    evaluation.add_argument("--split", choices=("validation", "test"), default="validation")
    evaluation.add_argument("--validation-graph", type=Path, help="required validation binding for sealed test only")
    for name, help_text in (("coverage", "compare the complete validation coverage ladder"),
                            ("crossover", "run the planned validation profile-candidate transitions")):
        step(name, help_text, "graph").add_argument("--bundle", action="append", required=True, metavar="TIER=PATH")
    step("audit-seal", "bind the authorized source-first item sample and anchors", "plan", "sample")
    step("audit-cards", "prepare private source-grounded AI-assisted review cards", "plan", "sample", "deliveries")
    step("audit-summary", "validate judgments and summarize the audit", "plan", "sample", "deliveries", "reviews")
    return parser.parse_args()


def main():
    args = arguments()
    # Match the recorded CPU ranking process before NumPy or Torch imports.
    os.environ.update({"MKL_NUM_THREADS": "8", "OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "2",
                       "TOKENIZERS_PARALLELISM": "false"})
    from experiments.workflow import Workflow

    workflow = Workflow(args)
    if args.command in {"coverage", "crossover"}:
        result = workflow.analyze_tiers(crossover=args.command == "crossover")
    elif args.command.startswith("audit-"):
        result = workflow.audit()
    else:
        result = getattr(workflow, args.command.replace("-", "_"))()
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
