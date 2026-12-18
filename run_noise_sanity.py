"""Noise sanity check: PBFL-OP with a noise multiplier of 100 (sigma_0 = 1 in the
main tables). If the shared heads mattered for utility, this run would degrade
sharply relative to the sigma_0 = 1 run. Results are saved as PBFL_OP_sigma100_seed*.json."""

import argparse

from common import report
from train_pbflop import train as train_pbflop

SIGMA = 100.0


def main(seeds=(42, 7, 123)):
    for seed in seeds:
        report("PBFL_OP_sigma100", seed, train_pbflop(seed, sigma=SIGMA))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123])
    main(p.parse_args().seeds)
