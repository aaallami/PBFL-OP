"""Build the MSE, kappa, privacy-utility and multi-seed tables from the JSON files in results/."""

import glob
import json
import os
import re

import numpy as np

from common import (RESULTS_DIR, SITE_NAMES, epsilon_sgm_exact,
                    epsilon_site_level, mia_advantage)

ORDER = ["Untrained", "Constant", "Centralized", "Local_Only", "FedAvg", "FedProx",
         "FedAvg_eta1", "FedProx_eta1", "pFedMe", "Per_FedAvg", "FedAvg_piDTT",
         "PBFL_OP_NoPriv", "PBFL_OP"]


def load_runs():
    runs = {}
    for path in glob.glob(os.path.join(RESULTS_DIR, "*_seed*.json")):
        m = re.match(r"(.+)_seed(\d+)\.json$", os.path.basename(path))
        if not m or m.group(1) == "privacy_sweep":
            continue
        with open(path) as f:
            runs.setdefault(m.group(1), {})[int(m.group(2))] = json.load(f)
    return runs


def per_site_table(runs, metric, seed, title):
    key_site, key_agg = ("per_mse", "agg_mse") if metric == "mse" else ("per_kap", "agg_kap")
    print(f"\n{title} (seed={seed})")
    print(f"{'Method':<16}" + "".join(f"{s:>8}" for s in SITE_NAMES)
          + f"{'Pooled':>8}{'SiteMean':>9}")
    for name in ORDER:
        r = runs.get(name, {}).get(seed)
        if r is None:
            continue
        site_mean = float(np.mean([r[key_site][s] for s in SITE_NAMES]))
        print(f"{name:<16}" + "".join(f"{r[key_site][s]:>8.3f}" for s in SITE_NAMES)
              + f"{r[key_agg]:>8.3f}{site_mean:>9.3f}")


def multiseed_table(runs):
    print("\nMulti-seed summary (mean +/- sample SD across available seeds)")
    print("Pooled = metric over all test clients; SiteMean = mean of the five per-site values.")
    print(f"{'Method':<16}{'seeds':>10}{'MSE pooled':>16}{'MSE SiteMean':>16}"
          f"{'kappa pooled':>16}{'kappa SiteMean':>16}")
    for name in ORDER:
        rs = runs.get(name, {})
        if len(rs) < 2:
            continue
        mse = np.array([r["agg_mse"] for r in rs.values()])
        kap = np.array([r["agg_kap"] for r in rs.values()])
        mse_m = np.array([np.mean(list(r["per_mse"].values())) for r in rs.values()])
        kap_m = np.array([np.mean(list(r["per_kap"].values())) for r in rs.values()])
        seeds = ",".join(str(x) for x in sorted(rs))
        f = lambda a: f"{a.mean():.3f}+/-{a.std(ddof=1):.3f}"
        print(f"{name:<16}{seeds:>10}{f(mse):>16}{f(mse_m):>16}{f(kap):>16}{f(kap_m):>16}")


def noise_sanity_table(runs):
    rs = runs.get("PBFL_OP_sigma100", {})
    if not rs:
        return
    print("\nNoise sanity check: PBFL-OP with sigma_0 = 100 versus sigma_0 = 1")
    print(f"{'seed':<6}{'MSE s=1':>10}{'MSE s=100':>11}{'kappa s=1':>11}{'kappa s=100':>13}")
    for seed in sorted(rs):
        base = runs.get("PBFL_OP", {}).get(seed)
        if base:
            print(f"{seed:<6}{base['agg_mse']:>10.3f}{rs[seed]['agg_mse']:>11.3f}"
                  f"{base['agg_kap']:>11.3f}{rs[seed]['agg_kap']:>13.3f}")


def privacy_table(runs, seed=42):
    path = os.path.join(RESULTS_DIR, f"privacy_sweep_seed{seed}.json")
    if not os.path.exists(path):
        return
    with open(path) as f:
        sweep = json.load(f)
    nopriv = runs.get("PBFL_OP_NoPriv", {}).get(seed)
    cols = [("0.5", "0.5"), ("1.0", "1.0"), ("default", "1.435*"), ("1.5", "1.5"), ("4.0", "4.0")]
    print(f"\nPrivacy-utility tradeoff (seed={seed}); * = default operating point")
    print(f"{'':<22}" + "".join(f"{lbl:>9}" for _, lbl in cols))
    rows = [("sigma", "sigma"), ("Agg. MSE", "agg_mse"), ("kappa", "agg_kap"),
            ("MIA adv. bound", "mia_advantage")]
    for label, key in rows:
        print(f"{label:<22}" + "".join(f"{sweep[k][key]:>9.3f}" for k, _ in cols))
    sig = [sweep[k]["sigma"] for k, _ in cols]
    ex50 = [epsilon_sgm_exact(x, steps=50) for x in sig]
    ex250 = [epsilon_sgm_exact(x, steps=250) for x in sig]
    site = [epsilon_site_level(x) for x in sig]
    print(f"{'eps (paper formula)':<22}" + "".join(
        f"{sweep[k]['epsilon'] if k == 'default' else float(k):>9.3f}" for k, _ in cols))
    print(f"{'eps exact, 50 steps':<22}" + "".join(f"{e:>9.2f}" for e, _ in ex50))
    print(f"{'eps exact, 250 steps':<22}" + "".join(f"{e:>9.2f}" for e, _ in ex250))
    print(f"{'eps site-level':<22}" + "".join(f"{e:>9.1f}" for e, _ in site))
    print(f"{'MIA bound at exact50':<22}" + "".join(
        f"{mia_advantage(e):>9.3f}" for e, _ in ex50))
    if nopriv:
        base = nopriv["agg_mse"]
        print(f"{'Delta vs No Priv (%)':<22}" + "".join(
            f"{100 * (sweep[k]['agg_mse'] - base) / base:>9.1f}" for k, _ in cols))


def main():
    runs = load_runs()
    per_site_table(runs, "mse", 42, "Acquisition-rate MSE")
    per_site_table(runs, "kap", 42, "Protocol-classification Cohen's kappa")
    privacy_table(runs)
    multiseed_table(runs)
    noise_sanity_table(runs)


if __name__ == "__main__":
    main()
