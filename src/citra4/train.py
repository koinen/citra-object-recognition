"""Training command for the recognition methods."""

import argparse

from citra4.cards.classic import CARDS_CLASSIC_MODEL, train_cards_classic
from citra4.dataset import read_cards_split, read_rps_split
from citra4.rps.classic import RPS_CLASSIC_MODEL, train_rps_classic


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train a Citra4 recognition model")
    parser.add_argument("--problem", choices=["rps", "cards"], required=True)
    parser.add_argument("--method", choices=["classic"], required=True)
    args = parser.parse_args(argv)

    try:
        if args.problem == "cards":
            split = read_cards_split("train")
            skipped = train_cards_classic(split.classes, split.images)
            trained_images = len(split.images) - sum(skipped.values())
            print(f"Saved {CARDS_CLASSIC_MODEL} after fitting {trained_images} training images.")
            print(f"Contour failures by Class: {skipped}")
        else:
            split = read_rps_split("train")
            train_rps_classic(split)
            print(f"Saved {RPS_CLASSIC_MODEL} after fitting all {len(split.images)} training images.")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
