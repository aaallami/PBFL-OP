"""FedAvg + pi_DTT: FedAvg in which each site's acquisition-rate loss is scaled
by (1 + beta * pi_bar_i), where pi_bar_i is the site's DTT label fraction."""

import copy

import torch

from common import (ETA_LOC, K_INNER, Q_S, R, SITE_NAMES, WEIGHTS, PBFLOPNET,
                    evaluate, load_cohort, loss_fn, poisson_loader, report,
                    seed_all, seed_arg, server_update, site_delta)

BETA_DTT = 1.0


def train(seed=42):
    sites_train, sites_test = load_cohort()
    rng = seed_all(seed)
    gm = PBFLOPNET()
    pi_bar = {s: float(sites_train[s]["g_true"].mean()) for s in SITE_NAMES}
    for _ in range(R):
        deltas = []
        for i, s in enumerate(SITE_NAMES):
            lm = copy.deepcopy(gm)
            lm.train()
            opt = torch.optim.SGD(lm.parameters(), lr=ETA_LOC)
            rho_weight = 1.0 + BETA_DTT * pi_bar[s]
            for _ in range(K_INNER):
                X, y0, y1, y2 = poisson_loader(sites_train[s], Q_S, rng)
                opt.zero_grad()
                rp, mp, pp = lm(X)
                loss_fn(rp, mp, pp, y0, y1, y2, rho_weight=rho_weight).backward()
                opt.step()
            deltas.append((site_delta(gm, lm), WEIGHTS[i]))
        server_update(gm, deltas)
    return evaluate({s: gm for s in SITE_NAMES}, sites_test)


if __name__ == "__main__":
    seed = seed_arg()
    report("FedAvg_piDTT", seed, train(seed))
