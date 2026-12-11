import argparse
from pathlib import Path

from src.common.artifacts import write_json


def main():
    parser = argparse.ArgumentParser(description="Export activity rules from KnowRob 2")
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--phases", action="store_true", help="Export REASSEMBLE subaction rules")
    mode.add_argument("--baxter", action="store_true", help="Verify and export Baxter rules")
    mode.add_argument("--atlas-dione", action="store_true", help="Verify and export Atlas Dione rules")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    try:
        if args.atlas_dione:
            from src.datasets.atlas_dione.knowledge import atlas_rule_export

            evidence = atlas_rule_export(verify_with_knowrob=True)
            count = len(evidence["transitions"]) + len(evidence["motion_rules"])
        elif args.baxter:
            from src.datasets.baxter.knowledge import baxter_rule_export

            evidence = baxter_rule_export(verify_with_knowrob=True)
        else:
            from src.datasets.reassemble.knowledge import query_phase_rules

            evidence = query_phase_rules()
    except RuntimeError as exc:
        parser.exit(1, f"{exc}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, evidence)
    if not args.atlas_dione:
        count = len(evidence["phase_rules"])
    print(f"Saved {count} KnowRob rules to {args.output}")


if __name__ == "__main__":
    main()
