"""pFedMe (Dinh et al., 2020): personalized models regularized by a Moreau envelope.

Each site solves min_theta f_i(theta) + lambda/2 * ||theta - w||^2 by inner SGD.
The global model moves toward the weighted mean of personalized models:
w <- w - eta_server * lambda * (w - mean_i theta_i).
"""

import copy

import torch

from common import (ETA_SRV, GRAD_CLIP, K_INNER, Q_S, R, SITE_NAMES, TOTAL_W,
                    WEIGHTS, PBFLOPNET, evaluate, load_cohort, loss_fn,
                    poisson_loader, report, seed_all, seed_arg)

LAM_PFEDME = 15.0
ETA_PFEDME = 0.05


def train(seed=42):
    sites_train, sites_test = load_cohort()
    rng = seed_all(seed)
    gm = PBFLOPNET()
    pers = {s: copy.deepcopy(gm) for s in SITE_NAMES}
    for _ in range(R):
        for s in SITE_NAMES:
            pm = copy.deepcopy(pers[s])
            pm.train()
            opt = torch.optim.SGD(pm.parameters(), lr=ETA_PFEDME)
            anchor = {n: p.data.clone() for n, p in gm.named_parameters()}
            for _ in range(K_INNER):
                X, y0, y1, y2 = poisson_loader(sites_train[s], Q_S, rng)
                opt.zero_grad()
                rp, mp, pp = pm(X)
                task = loss_fn(rp, mp, pp, y0, y1, y2)
                moreau = sum((p - anchor[n]).norm() ** 2
                             for n, p in pm.named_parameters()) * (LAM_PFEDME / 2)
                (task + moreau).backward()
                torch.nn.utils.clip_grad_norm_(pm.parameters(), GRAD_CLIP)
                opt.step()
            pers[s] = pm
        with torch.no_grad():
            sd = gm.state_dict()
            for name in sd:
                if not sd[name].is_floating_point():
                    continue
                avg = sum(pers[s].state_dict()[name].float() * WEIGHTS[i]
                          for i, s in enumerate(SITE_NAMES)) / TOTAL_W
                sd[name] = sd[name] - ETA_SRV * LAM_PFEDME * (sd[name].float() - avg)
            gm.load_state_dict(sd)
    return evaluate(pers, sites_test)


if __name__ == "__main__":
    seed = seed_arg()
    report("pFedMe", seed, train(seed))
