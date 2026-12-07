"""Entry point for the dataset modules and legacy commands."""
import argparse
import sys
from importlib import import_module

from src.datasets import DATASETS


def main():
    args = sys.argv[1:]
    dataset = args[0] if args else None
    if dataset in DATASETS:
        commands = DATASETS[dataset]
        parser = argparse.ArgumentParser(prog=f"main.py {dataset}")
        parser.add_argument("command", choices=commands)
        if len(args) < 2 or args[1] not in commands:
            parser.parse_args(args[1:])
            return
        command, remaining = args[1], args[2:]
    else:
        if dataset in ("-h", "--help"):
            parser = argparse.ArgumentParser(description="REASSEMBLE and Baxter activity recognition")
            parser.add_argument("dataset", choices=DATASETS)
            parser.print_help()
            return
        dataset, command, remaining = "reassemble", "prepare-visual", args
        for name, commands in DATASETS.items():
            if args and args[0] in commands and args[0] != "prepare-visual":
                dataset, command, remaining = name, args[0], args[1:]
                break
    handler, *prefix = DATASETS[dataset][command]
    module = import_module(f"src.datasets.{dataset}.cli")
    getattr(module, handler)(*prefix, remaining)


if __name__ == "__main__":
    main()
