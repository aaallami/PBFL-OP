"""FedAvg (McMahan et al., 2017): sample-size-weighted averaging of site updates."""

import copy

from common import (ETA_LOC, K_INNER, R, SITE_NAMES, WEIGHTS, PBFLOPNET,
                    evaluate, load_cohort, local_sgd, report, seed_all,
                    seed_arg, server_update, site_delta)


def train(seed=42, server_lr=None):
    sites_train, sites_test = load_cohort()
    rng = seed_all(seed)
    gm = PBFLOPNET()
    for _ in range(R):
        deltas = []
        for i, s in enumerate(SITE_NAMES):
            lm = local_sgd(copy.deepcopy(gm), sites_train[s], K_INNER, ETA_LOC,
                           rng, clip=False)
            deltas.append((site_delta(gm, lm), WEIGHTS[i]))
        server_update(gm, deltas, eta=server_lr)
    return evaluate({s: gm for s in SITE_NAMES}, sites_test)


if __name__ == "__main__":
    seed = seed_arg()
    report("FedAvg", seed, train(seed))
