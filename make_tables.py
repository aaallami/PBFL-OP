"""Build the MSE, kappa, privacy-utility and multi-seed tables from the JSON files in results/."""

import glob
import json
import os
import re

import numpy as np

from common import RESULTS_DIR, SITE_NAMES

ORDER = ["Centralized", "Local_Only", "FedAvg", "FedProx", "pFedMe",
         "Per_FedAvg", "FedAvg_piDTT", "PBFL_OP_NoPriv", "PBFL_OP"]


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
    print(f"{'Method':<16}" + "".join(f"{s:>8}" for s in SITE_NAMES) + f"{'Avg.':>8}")
    for name in ORDER:
        r = runs.get(name, {}).get(seed)
        if r is None:
            continue
        print(f"{name:<16}" + "".join(f"{r[key_site][s]:>8.3f}" for s in SITE_NAMES)
              + f"{r[key_agg]:>8.3f}")


def multiseed_table(runs):
    print("\nMulti-seed summary (mean +/- sample SD across available seeds)")
    print(f"{'Method':<16}{'seeds':>10}{'MSE mean':>10}{'MSE SD':>8}{'kappa mean':>12}{'kappa SD':>10}")
    for name in ORDER:
        rs = runs.get(name, {})
        if len(rs) < 2:
            continue
        mse = np.array([r["agg_mse"] for r in rs.values()])
        kap = np.array([r["agg_kap"] for r in rs.values()])
        seeds = ",".join(str(s) for s in sorted(rs))
        print(f"{name:<16}{seeds:>10}{mse.mean():>10.3f}{mse.std(ddof=1):>8.3f}"
              f"{kap.mean():>12.3f}{kap.std(ddof=1):>10.3f}")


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


if __name__ == "__main__":
    main()
