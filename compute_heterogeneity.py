"""Cohort description and pairwise Wasserstein-1 distances between site
acquisition-rate distributions."""

import json
import os

import numpy as np
from scipy.stats import wasserstein_distance

from common import DATA_SEED, RESULTS_DIR, SITE_NAMES, SITES, generate_site_data


def main():
    rng = np.random.default_rng(DATA_SEED)
    raw = {s: generate_site_data(cfg, rng) for s, cfg in SITES.items()}

    print("Cohort")
    print(f"{'Site':<6}{'n':>5}{'DTT label frac':>16}{'rho mean':>10}{'rho SD':>8}")
    for s in SITE_NAMES:
        d = raw[s]
        print(f"{s:<6}{SITES[s]['n']:>5}{d['g_true'].mean():>16.3f}"
              f"{d['rho'].mean():>10.3f}{d['rho'].std(ddof=1):>8.3f}")

    k = len(SITE_NAMES)
    W = np.zeros((k, k))
    for i, a in enumerate(SITE_NAMES):
        for j, b in enumerate(SITE_NAMES):
            if i != j:
                W[i, j] = wasserstein_distance(raw[a]["rho"], raw[b]["rho"])

    pairs = [(SITE_NAMES[i], SITE_NAMES[j], W[i, j])
             for i in range(k) for j in range(i + 1, k)]
    vals = np.array([w for _, _, w in pairs])
    lo = min(pairs, key=lambda p: p[2])
    hi = max(pairs, key=lambda p: p[2])

    print("\nPairwise W1 (programs/month)")
    print("      " + "".join(f"{s:>8}" for s in SITE_NAMES))
    for i, s in enumerate(SITE_NAMES):
        print(f"{s:<6}" + "".join(f"{W[i, j]:>8.3f}" for j in range(k)))
    print(f"\nbeta (min pairwise W1) = {lo[2]:.3f}  (sites {lo[0]}, {lo[1]})")
    print(f"max pairwise W1        = {hi[2]:.3f}  (sites {hi[0]}, {hi[1]})")
    print(f"mean W1 = {vals.mean():.3f}, SD = {vals.std(ddof=1):.3f} over {len(vals)} pairs")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "heterogeneity.json"), "w") as f:
        json.dump(dict(sites=SITE_NAMES, W1=W.round(4).tolist(),
                       beta=round(lo[2], 4), beta_pair=lo[:2],
                       max=round(hi[2], 4), max_pair=hi[:2],
                       mean=round(float(vals.mean()), 4),
                       sd=round(float(vals.std(ddof=1)), 4)), f, indent=2)


if __name__ == "__main__":
    main()
