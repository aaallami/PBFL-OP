"""Centralized oracle: all sites' training records pooled into one model."""

import numpy as np
import torch

from common import (K_INNER, Q_S, R, ETA_LOC, GRAD_CLIP, SITE_NAMES, PBFLOPNET,
                    evaluate, load_cohort, loss_fn, make_tensors, report,
                    seed_all, seed_arg)


def train(seed=42):
    sites_train, sites_test = load_cohort()
    pool = {k: np.concatenate([sites_train[s][k] for s in SITE_NAMES], axis=0)
            for k in ("X", "rho", "mastery", "g_true")}
    rng = seed_all(seed)
    model = PBFLOPNET()
    opt = torch.optim.SGD(model.parameters(), lr=ETA_LOC)
    n_pool = pool["X"].shape[0]
    batch_size = max(1, int(n_pool * Q_S))
    for _ in range(R * K_INNER * 5):
        idx = rng.integers(0, n_pool, size=batch_size)
        X, y0, y1, y2 = make_tensors({k: v[idx] for k, v in pool.items()})
        model.train()
        opt.zero_grad()
        rp, mp, pp = model(X)
        loss_fn(rp, mp, pp, y0, y1, y2).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
    return evaluate({s: model for s in SITE_NAMES}, sites_test)


if __name__ == "__main__":
    seed = seed_arg()
    report("Centralized", seed, train(seed))
