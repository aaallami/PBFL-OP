"""Per-FedAvg (Fallah et al., 2020): first-order MAML meta-initialization with
on-site personalization; no differential privacy."""

import copy

from common import (ALPHA_INN, K_INNER, R, SITE_NAMES, WEIGHTS, PBFLOPNET,
                    evaluate, load_cohort, local_sgd, personalize, report,
                    seed_all, seed_arg, server_update, site_delta)


def train(seed=42):
    sites_train, sites_test = load_cohort()
    rng = seed_all(seed)
    gm = PBFLOPNET()
    pers = {s: copy.deepcopy(gm) for s in SITE_NAMES}
    for _ in range(R):
        deltas = []
        for i, s in enumerate(SITE_NAMES):
            adapted = local_sgd(copy.deepcopy(gm), sites_train[s], K_INNER,
                                ALPHA_INN, rng)
            deltas.append((site_delta(gm, adapted), WEIGHTS[i]))
        server_update(gm, deltas)
        for s in SITE_NAMES:
            pers[s] = personalize(pers[s], gm, sites_train[s], rng)
    return evaluate(pers, sites_test)


if __name__ == "__main__":
    seed = seed_arg()
    report("Per_FedAvg", seed, train(seed))
