"""PBFL-OP (No Priv): the full PBFL-OP procedure with Phase 3 disabled."""

from common import report, seed_arg
from train_pbflop import train as train_pbflop


def train(seed=42):
    return train_pbflop(seed, sigma=None)


if __name__ == "__main__":
    seed = seed_arg()
    report("PBFL_OP_NoPriv", seed, train(seed))
