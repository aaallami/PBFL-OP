"""Privacy-utility sweep for PBFL-OP (privacy-utility table).

For each target epsilon the noise multiplier is obtained by inverting
eps = R * q_s^2 * alpha / (2 sigma^2) + log(1/delta) / (alpha - 1) at alpha = 50.
The default operating point uses sigma_0 = 1.0 accounted at alpha = 10.
"""

import json
import os

from common import ALPHA_RDP, ALPHA_TIGHT, RESULTS_DIR, SIGMA0, seed_arg, sigma_for_eps
from train_pbflop import train as train_pbflop

TARGETS = [0.5, 1.0, 1.5, 4.0]


def main(seed=42):
    out = {}
    for eps in TARGETS:
        sigma = sigma_for_eps(eps, alpha=ALPHA_TIGHT)
        r = train_pbflop(seed, sigma=sigma, alpha=ALPHA_TIGHT)
        out[str(eps)] = r
        print(f"eps={eps}: sigma={r['sigma']:.4f} MSE={r['agg_mse']:.4f} "
              f"kappa={r['agg_kap']:.4f} MIA bound={r['mia_advantage']:.4f}")
    r = train_pbflop(seed, sigma=SIGMA0, alpha=ALPHA_RDP)
    out["default"] = r
    print(f"default: sigma={r['sigma']:.4f} eps={r['epsilon']:.4f} "
          f"MSE={r['agg_mse']:.4f} kappa={r['agg_kap']:.4f} "
          f"MIA bound={r['mia_advantage']:.4f}")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"privacy_sweep_seed{seed}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved: {path}")


if __name__ == "__main__":
    main(seed_arg())
