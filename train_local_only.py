"""Local Only: each site trains an independent model on its own records."""

from common import (ETA_LOC, K_INNER, R, SITE_NAMES, PBFLOPNET, evaluate,
                    load_cohort, local_sgd, report, seed_all, seed_arg)


def train(seed=42):
    sites_train, sites_test = load_cohort()
    rng = seed_all(seed)
    models = {}
    for s in SITE_NAMES:
        models[s] = local_sgd(PBFLOPNET(), sites_train[s], R * K_INNER, ETA_LOC, rng)
    return evaluate(models, sites_test)


if __name__ == "__main__":
    seed = seed_arg()
    report("Local_Only", seed, train(seed))
