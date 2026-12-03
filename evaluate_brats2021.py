"""Evaluate a SegMamba checkpoint on BraTS 2021 or compare reports."""

from evaluate_brats2020 import main as evaluate
from brats2021 import data


def main(argv=None):
    evaluate(argv, data=data)


if __name__ == "__main__":
    main()
