"""Training command for the recognition methods."""

import argparse

from citra4.cards.classic import CARDS_CLASSIC_MODEL, train_cards_classic
from citra4.dataset import read_cards_split, read_rps_split
from citra4.rps.classic import RPS_CLASSIC_MODEL, train_rps_classic
from citra4.yolo.train import train_yolo


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train a Citra4 recognition model")
    parser.add_argument("--problem", choices=["rps", "cards"], required=True)
    parser.add_argument("--method", choices=["classic", "yolo"], required=True)
    parser.add_argument("--epochs", type=_positive_int, default=50, help="YOLO epochs (default: 50)")
    parser.add_argument("--batch", type=_positive_int, default=4, help="YOLO batch size (default: 4)")
    parser.add_argument("--device", default="0", help="YOLO device (default: 0, the first GPU)")
    args = parser.parse_args(argv)

    try:
        if args.method == "yolo":
            model_path = train_yolo(
                args.problem, epochs=args.epochs, batch=args.batch, device=args.device
            )
            print(f"Saved {model_path} from the best YOLO checkpoint.")
        elif args.problem == "cards":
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
