"""PBFL-OP: each site keeps its temporal encoder locally; only the three
prediction heads are federated. Phase 1 runs local adaptation from the shared
heads, Phase 2 personalizes each site model with a proximal term on the heads,
and Phase 3 clips each transmitted head update and adds Gaussian noise, with
RDP accounting."""

import argparse
import copy

import torch

from common import (ALPHA_INN, ALPHA_RDP, DELTA, ETA_PERS, ETA_SRV, GRAD_CLIP,
                    K_INNER, K_PERS, LAM, Q_S, R, SIGMA0, SITE_NAMES, TOTAL_W,
                    WEIGHTS, PBFLOPNET, delta_norm, dp_clip_noise, epsilon_rdp,
                    evaluate, load_cohort, local_sgd, loss_fn, mia_advantage,
                    poisson_loader, quantile_clip, report, seed_all)

SHARED = ("rho_head.", "mastery_head.", "protocol_head.")


def is_shared(name):
    return name.startswith(SHARED)


def load_shared(site_model, global_model):
    with torch.no_grad():
        g = dict(global_model.named_parameters())
        for n, p in site_model.named_parameters():
            if is_shared(n):
                p.copy_(g[n])


def head_delta(global_model, site_model):
    g, s = global_model.state_dict(), site_model.state_dict()
    return {n: g[n] - s[n] for n in g if is_shared(n)}


def apply_update(global_model, weighted_deltas):
    with torch.no_grad():
        sd = global_model.state_dict()
        for n in weighted_deltas[0][0]:
            sd[n] -= ETA_SRV * sum(d[n] * w for d, w in weighted_deltas) / TOTAL_W
        global_model.load_state_dict(sd)


def personalize(site_model, global_model, data, rng):
    """Phase 2: local fine-tuning with a proximal term tying the heads to the global heads."""
    pm = copy.deepcopy(site_model)
    pm.train()
    opt = torch.optim.SGD(pm.parameters(), lr=ETA_PERS)
    anchor = {n: p.data.clone() for n, p in global_model.named_parameters() if is_shared(n)}
    for _ in range(K_PERS):
        X, y0, y1, y2 = poisson_loader(data, min(1.0, Q_S * 4), rng)
        opt.zero_grad()
        rp, mp, pp = pm(X)
        prox = sum((p - anchor[n]).norm() ** 2
                   for n, p in pm.named_parameters() if is_shared(n)) * (LAM / 2)
        (loss_fn(rp, mp, pp, y0, y1, y2) + prox).backward()
        torch.nn.utils.clip_grad_norm_(pm.parameters(), GRAD_CLIP)
        opt.step()
    return pm


def train(seed=42, sigma=SIGMA0, alpha=ALPHA_RDP):
    """Train PBFL-OP. sigma=None disables Phase 3 (no clipping, no noise)."""
    sites_train, sites_test = load_cohort()
    rng = seed_all(seed)
    gm = PBFLOPNET()
    site_models = {s: copy.deepcopy(gm) for s in SITE_NAMES}
    nonfinite = 0
    for _ in range(R):
        updates = []
        for i, s in enumerate(SITE_NAMES):
            m = copy.deepcopy(site_models[s])
            load_shared(m, gm)
            m = local_sgd(m, sites_train[s], K_INNER, ALPHA_INN, rng)
            updates.append((head_delta(gm, m), WEIGHTS[i]))

        if sigma is not None:
            C = quantile_clip([delta_norm(d) for d, _ in updates])
            updates = [(dp_clip_noise(d, C, sigma), w) for d, w in updates]
        apply_update(gm, updates)

        for s in SITE_NAMES:
            site_models[s] = personalize(site_models[s], gm, sites_train[s], rng)

        models = [gm] + list(site_models.values())
        nonfinite += sum(not all(torch.isfinite(p).all() for p in m.parameters())
                         for m in models)

    result = evaluate(site_models, sites_test)
    result["nonfinite_events"] = nonfinite
    if sigma is not None:
        eps = float(epsilon_rdp(sigma, rounds=R, q_s=Q_S, alpha=alpha, delta=DELTA))
        result.update(sigma=round(float(sigma), 4), alpha=alpha,
                      epsilon=round(eps, 4),
                      mia_advantage=round(float(mia_advantage(eps)), 4))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sigma", type=float, default=SIGMA0)
    args = p.parse_args()
    report("PBFL_OP", args.seed, train(args.seed, sigma=args.sigma))
