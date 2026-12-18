"""FedProx (Li et al., 2020): FedAvg with a proximal term mu/2 * ||w_local - w_global||^2."""

import copy

import torch

from common import (ETA_LOC, GRAD_CLIP, K_INNER, MU, Q_S, R, SITE_NAMES,
                    WEIGHTS, PBFLOPNET, evaluate, load_cohort, loss_fn,
                    poisson_loader, report, seed_all, seed_arg,
                    server_update, site_delta)


def train(seed=42, server_lr=None):
    sites_train, sites_test = load_cohort()
    rng = seed_all(seed)
    gm = PBFLOPNET()
    for _ in range(R):
        deltas = []
        for i, s in enumerate(SITE_NAMES):
            lm = copy.deepcopy(gm)
            lm.train()
            opt = torch.optim.SGD(lm.parameters(), lr=ETA_LOC)
            anchor = {n: p.data.clone() for n, p in gm.named_parameters()}
            for _ in range(K_INNER):
                X, y0, y1, y2 = poisson_loader(sites_train[s], Q_S, rng)
                opt.zero_grad()
                rp, mp, pp = lm(X)
                task = loss_fn(rp, mp, pp, y0, y1, y2)
                prox = sum((p - anchor[n]).norm() ** 2
                           for n, p in lm.named_parameters()) * (MU / 2)
                (task + prox).backward()
                torch.nn.utils.clip_grad_norm_(lm.parameters(), GRAD_CLIP)
                opt.step()
            deltas.append((site_delta(gm, lm), WEIGHTS[i]))
        server_update(gm, deltas, eta=server_lr)
    return evaluate({s: gm for s in SITE_NAMES}, sites_test)


if __name__ == "__main__":
    seed = seed_arg()
    report("FedProx", seed, train(seed))
