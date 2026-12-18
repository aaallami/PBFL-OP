"""Untrained reference: the randomly initialized network, evaluated without any
training. Shows where a federated model that has barely moved from its
initialization sits."""

from common import (SITE_NAMES, PBFLOPNET, evaluate, load_cohort, report,
                    seed_all, seed_arg)


def train(seed=42):
    _, sites_test = load_cohort()
    seed_all(seed)
    model = PBFLOPNET()
    return evaluate({s: model for s in SITE_NAMES}, sites_test)


if __name__ == "__main__":
    seed = seed_arg()
    report("Untrained", seed, train(seed))
