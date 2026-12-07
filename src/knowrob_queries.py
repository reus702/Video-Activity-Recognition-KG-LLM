import argparse
from pathlib import Path

from src.common.artifacts import write_json


def main():
    parser = argparse.ArgumentParser(description="Export phase rules from KnowRob 2")
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--phases", action="store_true", help="Export REASSEMBLE subaction rules")
    mode.add_argument("--baxter", action="store_true", help="Verify and export Baxter rules")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    try:
        if args.baxter:
            from src.datasets.baxter.knowledge import baxter_rule_export

            evidence = baxter_rule_export(verify_with_knowrob=True)
        else:
            from src.datasets.reassemble.knowledge import query_phase_rules

            evidence = query_phase_rules()
    except RuntimeError as exc:
        parser.exit(1, f"{exc}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, evidence)
    print(f"Saved {len(evidence['phase_rules'])} KnowRob answers to {args.output}")


if __name__ == "__main__":
    main()
