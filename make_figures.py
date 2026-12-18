"""Paper figures from the JSON files in results/:
fig2_mse_bar.png, fig4_privacy_utility.png, fig7_wasserstein_heatmap.png."""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import RESULTS_DIR, SITE_NAMES
from make_tables import ORDER, load_runs

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
LABELS = {"Untrained": "Untrained init", "Constant": "Constant mean", "FedAvg_eta1": "FedAvg ($\\eta_s$=1)",
          "FedProx_eta1": "FedProx ($\\eta_s$=1)", "Centralized": "Centralized", "Local_Only": "Local Only",
          "FedAvg": "FedAvg ($\\eta_s$=0.01)", "FedProx": "FedProx ($\\eta_s$=0.01)", "pFedMe": "pFedMe",
          "Per_FedAvg": "Per-FedAvg", "FedAvg_piDTT": "FedAvg+$\\pi_{DTT}$",
          "PBFL_OP_NoPriv": "PBFL-OP (No Priv)", "PBFL_OP": "PBFL-OP"}

plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})


def fig_mse(runs, seed=42):
    names = [n for n in ORDER if seed in runs.get(n, {})]
    x = np.arange(len(SITE_NAMES) + 1)
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(11, 4.4))
    cmap = plt.get_cmap("tab20")
    for i, n in enumerate(names):
        r = runs[n][seed]
        vals = [r["per_mse"][s] for s in SITE_NAMES] + [r["agg_mse"]]
        ax.bar(x + (i - (len(names) - 1) / 2) * w, vals, w, label=LABELS[n],
               color=cmap(i), edgecolor="black" if n == "PBFL_OP" else "none",
               linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Site {s}" for s in SITE_NAMES] + ["Aggregate"])
    ax.set_ylabel("MSE (programs$^2$/month$^2$)")
    ax.legend(ncol=4, fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_mse_bar.png"), dpi=300)
    plt.close(fig)


def fig_privacy(runs, seed=42):
    path = os.path.join(RESULTS_DIR, f"privacy_sweep_seed{seed}.json")
    if not os.path.exists(path):
        return
    with open(path) as f:
        sweep = json.load(f)
    keys = ["0.5", "1.0", "default", "1.5", "4.0"]
    eps = [0.5, 1.0, sweep["default"]["epsilon"], 1.5, 4.0]
    mse = [sweep[k]["agg_mse"] for k in keys]
    kap = [sweep[k]["agg_kap"] for k in keys]
    nopriv = runs.get("PBFL_OP_NoPriv", {}).get(seed)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4))
    a1.plot(eps, mse, "o-", color="tab:green")
    if nopriv:
        a1.axhline(nopriv["agg_mse"], ls="--", color="gray",
                   label=f"No privacy ({nopriv['agg_mse']:.3f})")
        a1.legend(frameon=False, fontsize=8)
    a1.set_ylabel("Aggregate MSE (programs$^2$/month$^2$)")
    a2.plot(eps, kap, "s-", color="tab:blue")
    a2.set_ylabel("Cohen's $\\kappa$ (protocol)")
    a2.set_ylim(-0.05, 1.0)
    for ax in (a1, a2):
        ax.axvline(eps[2], ls=":", color="black", lw=1)
        ax.set_xlabel("Privacy budget $\\varepsilon$")
        ax.set_xticks([0.5, 1.0, 1.5, 4.0])
    a1.text(eps[2], a1.get_ylim()[1], f" $\\varepsilon$={eps[2]:.3f}",
            va="top", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_privacy_utility.png"), dpi=300)
    plt.close(fig)


def fig_wasserstein():
    path = os.path.join(RESULTS_DIR, "heterogeneity.json")
    if not os.path.exists(path):
        return
    with open(path) as f:
        h = json.load(f)
    W = np.array(h["W1"])
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    im = ax.imshow(W, cmap="viridis")
    ax.set_xticks(range(len(SITE_NAMES)))
    ax.set_yticks(range(len(SITE_NAMES)))
    ax.set_xticklabels([f"Site {s}" for s in SITE_NAMES], rotation=45)
    ax.set_yticklabels([f"Site {s}" for s in SITE_NAMES])
    for i in range(len(SITE_NAMES)):
        for j in range(len(SITE_NAMES)):
            ax.text(j, i, f"{W[i, j]:.2f}", ha="center", va="center",
                    color="white" if W[i, j] < W.max() / 2 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, label="$W_1$ (programs/month)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig7_wasserstein_heatmap.png"), dpi=300)
    plt.close(fig)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    runs = load_runs()
    fig_mse(runs)
    fig_privacy(runs)
    fig_wasserstein()
    print(f"figures written to {FIG_DIR}")


if __name__ == "__main__":
    main()
