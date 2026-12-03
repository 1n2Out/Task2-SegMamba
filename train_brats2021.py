"""Train SegMamba on the fixed BraTS 2021 patient split."""

from train_brats2020 import PROJECT, main as train
from brats2021 import data


def main(argv=None):
    train(argv, data=data, results_dir=PROJECT / "results/brats2021")


if __name__ == "__main__":
    main()
