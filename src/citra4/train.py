"""Training command for the recognition methods."""

import argparse

from citra4.dataset import read_rps_split
from citra4.rps.classic import RPS_CLASSIC_MODEL, train_rps_classic


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train a Citra4 recognition model")
    parser.add_argument("--problem", choices=["rps"], required=True)
    parser.add_argument("--method", choices=["classic"], required=True)
    parser.parse_args(argv)

    try:
        split = read_rps_split("train")
        train_rps_classic(split)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    print(f"Saved {RPS_CLASSIC_MODEL} after fitting all {len(split.images)} training images.")
