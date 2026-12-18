"""Shared configuration, synthetic cohort, model, evaluation and DP utilities."""

import copy
import json
import math
import os
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score, mean_squared_error

warnings.filterwarnings("ignore")
torch.set_num_threads(max(1, os.cpu_count() or 1))

# Hyperparameters
T = 52
IN_CH = 5
HIDDEN = 256
D = 128
R = 50
K_INNER = 5
K_PERS = 20
ETA_SRV = 0.01
ETA_LOC = 0.05
ETA_PERS = 0.01
ALPHA_INN = 0.05
LAM = 0.1
MU = 0.1
SIGMA0 = 1.0
Q_S = 0.025
Q_C = 0.90
ALPHA_RDP = 10
ALPHA_TIGHT = 50
DELTA = 1e-5
W_RHO = 1.0
W_MASTERY = 0.3
W_PROTOCOL = 0.5
GRAD_CLIP = 5.0
DATA_SEED = 42
SPLIT_SEED = 42
TEST_FRAC = 0.2

SITES = {
    "A": dict(n=180, mu_rho=3.2, sig_rho=1.4, dtt=0.85, age_mu=4.0,
              abc_mu=60, abc_sig=8, css_mu=7.2, bimodal=False),
    "B": dict(n=140, mu_rho=2.1, sig_rho=1.8, dtt=0.15, age_mu=8.5,
              abc_mu=78, abc_sig=9, css_mu=4.1, bimodal=False),
    "C": dict(n=220, mu_rho=2.6, sig_rho=1.5, dtt=0.52, age_mu=7.0,
              abc_mu=70, abc_sig=12, css_mu=5.5, bimodal=True),
    "D": dict(n=95, mu_rho=1.5, sig_rho=1.2, dtt=0.35, age_mu=14.5,
              abc_mu=82, abc_sig=10, css_mu=3.8, bimodal=False),
    "E": dict(n=75, mu_rho=2.4, sig_rho=2.1, dtt=0.60, age_mu=6.0,
              abc_mu=65, abc_sig=11, css_mu=6.0, bimodal=False),
}
SITE_NAMES = list(SITES.keys())
WEIGHTS = [SITES[s]["n"] for s in SITE_NAMES]
TOTAL_W = sum(WEIGHTS)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


# Synthetic cohort

def generate_site_data(cfg, rng):
    n = cfg["n"]
    t = np.arange(T, dtype=np.float32)
    abc = rng.normal(cfg["abc_mu"], cfg["abc_sig"], n).clip(20, 160)
    css = rng.normal(cfg["css_mu"], 1.2, n).clip(1, 10)
    age = rng.normal(cfg["age_mu"], 1.5, n).clip(2, 18)
    pi = rng.binomial(1, cfg["dtt"], n).astype(np.float32)
    if cfg["bimodal"]:
        mask = rng.binomial(1, 0.6, n).astype(bool)
        rho = np.where(mask, rng.normal(3.0, 1.1, n), rng.normal(1.8, 2.0, n))
    else:
        rho = rng.normal(cfg["mu_rho"], cfg["sig_rho"], n)
    rho = np.clip(rho, 0.1, 10.0).astype(np.float32)
    mastery = (1 / (1 + np.exp(-(rho - 2.0)))).astype(np.float32)
    g_score = 0.4 * css / 10 - 0.3 * (abc - 60) / 80 + 0.3 * pi
    g_true = (g_score > 0.3).astype(np.float32)
    trajs = []
    for i in range(n):
        L = rho[i] * T / 4
        k = 0.15 + 0.05 * css[i] / 10
        t0 = T * (0.3 + 0.1 * (1 - pi[i]))
        sig = L / (1 + np.exp(-k * (t - t0)))
        noise = rng.normal(0, 0.15, T).astype(np.float32)
        trajs.append(np.clip(sig + noise, 0, L).astype(np.float32))
    trajs = np.stack(trajs)
    trajs_norm = trajs / (trajs.max(axis=1, keepdims=True) + 1e-8)
    X = np.zeros((n, IN_CH, T), dtype=np.float32)
    X[:, 0, :] = ((abc - 20) / 140).astype(np.float32)[:, None]
    X[:, 1, :] = ((css - 1) / 9).astype(np.float32)[:, None]
    X[:, 2, :] = pi[:, None]
    X[:, 3, :] = ((age - 2) / 16).astype(np.float32)[:, None]
    X[:, 4, :] = trajs_norm
    return dict(X=X, rho=rho, mastery=mastery, g_true=g_true)


def train_test_split(d, test_frac=TEST_FRAC, seed=SPLIT_SEED):
    n = d["X"].shape[0]
    idx = np.random.default_rng(seed).permutation(n)
    n_t = max(1, int(n * test_frac))
    tr, te = idx[n_t:], idx[:n_t]
    return ({k: v[tr] for k, v in d.items()},
            {k: v[te] for k, v in d.items()})


def load_cohort(data_seed=DATA_SEED):
    """Generate the five-site cohort and return (train, test) dictionaries."""
    rng = np.random.default_rng(data_seed)
    raw = {s: generate_site_data(cfg, rng) for s, cfg in SITES.items()}
    sites_train, sites_test = {}, {}
    for s in SITE_NAMES:
        sites_train[s], sites_test[s] = train_test_split(raw[s])
    return sites_train, sites_test


def make_tensors(d):
    return (torch.tensor(d["X"]),
            torch.tensor(d["rho"]).unsqueeze(1),
            torch.tensor(d["mastery"]).unsqueeze(1),
            torch.tensor(d["g_true"]).unsqueeze(1))


def poisson_loader(d, q_s, rng):
    n = d["X"].shape[0]
    idx = np.where(rng.random(n) < q_s)[0]
    if len(idx) == 0:
        idx = rng.integers(0, n, size=1)
    return make_tensors({k: v[idx] for k, v in d.items()})


def seed_all(seed):
    torch.manual_seed(seed)
    return np.random.default_rng(seed)


# Model

class CausalConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, ks, dil):
        super().__init__()
        self.pad = (ks - 1) * dil
        self.conv = nn.Conv1d(in_ch, out_ch, ks, dilation=dil, padding=0)

    def forward(self, x):
        return self.conv(F.pad(x, (self.pad, 0)))


class TCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, ks=3, dil=1, drop=0.1):
        super().__init__()
        self.c1 = CausalConv1d(in_ch, out_ch, ks, dil)
        self.c2 = CausalConv1d(out_ch, out_ch, ks, dil)
        self.n1 = nn.BatchNorm1d(out_ch)
        self.n2 = nn.BatchNorm1d(out_ch)
        self.dp = nn.Dropout(drop)
        self.res = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        h = self.dp(F.relu(self.n1(self.c1(x))))
        h = self.dp(F.relu(self.n2(self.c2(h))))
        return F.relu(h + self.res(x))


class PBFLOPNET(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            TCNBlock(IN_CH, HIDDEN, 3, 1),
            TCNBlock(HIDDEN, HIDDEN, 3, 2),
            TCNBlock(HIDDEN, D, 3, 4),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.rho_head = nn.Sequential(nn.Linear(D, 32), nn.ReLU(), nn.Linear(32, 1))
        self.mastery_head = nn.Sequential(nn.Linear(D, 32), nn.ReLU(), nn.Linear(32, 1))
        self.protocol_head = nn.Sequential(nn.Linear(D, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        h = self.pool(self.encoder(x)).squeeze(-1)
        return (F.softplus(self.rho_head(h)),
                self.mastery_head(h),
                self.protocol_head(h))


def loss_fn(rp, mp, pp, ry, my, py, rho_weight=1.0):
    return (W_RHO * rho_weight * F.mse_loss(rp, ry)
            + W_MASTERY * F.binary_cross_entropy_with_logits(mp, my)
            + W_PROTOCOL * F.binary_cross_entropy_with_logits(pp, py))


# Federated helpers

def site_delta(global_model, local_model):
    g, l = global_model.state_dict(), local_model.state_dict()
    return {n: g[n] - l[n] for n in g}


def server_update(global_model, weighted_deltas, eta=None):
    """w <- w - eta_server * sum_i n_i * delta_i / sum_i n_i.

    ``eta`` defaults to ETA_SRV (0.01, the value used for every method in the
    main tables). Passing eta=1.0 gives the standard FedAvg server step.
    """
    eta_srv = ETA_SRV if eta is None else eta
    with torch.no_grad():
        sd = global_model.state_dict()
        for name in sd:
            if not sd[name].is_floating_point():
                continue
            agg = sum(d[name].float() * w for d, w in weighted_deltas) / TOTAL_W
            sd[name] -= eta_srv * agg
        global_model.load_state_dict(sd)


def local_sgd(model, data, steps, lr, rng, clip=True):
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    for _ in range(steps):
        X, y0, y1, y2 = poisson_loader(data, Q_S, rng)
        opt.zero_grad()
        rp, mp, pp = model(X)
        loss_fn(rp, mp, pp, y0, y1, y2).backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
    return model


def personalize(pers_model, global_model, data, rng):
    """Phase 2: proximal fine-tuning; the proximal term covers encoder and pooling layers only."""
    pm = copy.deepcopy(pers_model)
    pm.train()
    opt = torch.optim.SGD(pm.parameters(), lr=ETA_PERS)
    anchor = {n: p.data.clone() for n, p in global_model.named_parameters()}
    for _ in range(K_PERS):
        X, y0, y1, y2 = poisson_loader(data, min(1.0, Q_S * 4), rng)
        opt.zero_grad()
        rp, mp, pp = pm(X)
        task = loss_fn(rp, mp, pp, y0, y1, y2)
        prox = sum((p - anchor[n]).norm() ** 2
                   for n, p in pm.named_parameters()
                   if n.startswith("encoder.") or n.startswith("pool.")) * (LAM / 2)
        (task + prox).backward()
        torch.nn.utils.clip_grad_norm_(pm.parameters(), GRAD_CLIP)
        opt.step()
    return pm


# Differential privacy

def dp_clip_noise(delta_dict, C, sigma):
    flat = torch.cat([v.flatten() for v in delta_dict.values()])
    cf = min(1.0, C / (flat.norm().item() + 1e-8))
    flat = flat * cf + torch.randn_like(flat) * sigma * C
    out, offset = {}, 0
    for name, v in delta_dict.items():
        k = v.numel()
        out[name] = flat[offset:offset + k].reshape(v.shape)
        offset += k
    return out


def delta_norm(delta_dict):
    return torch.cat([v.flatten() for v in delta_dict.values()]).norm().item()


def quantile_clip(norms):
    finite = [v for v in norms if np.isfinite(v) and v > 0]
    return float(np.quantile(finite, Q_C)) if finite else 1.0


def epsilon_rdp(sigma, rounds=R, q_s=Q_S, alpha=ALPHA_RDP, delta=DELTA):
    return rounds * q_s ** 2 * alpha / (2 * sigma ** 2) + np.log(1.0 / delta) / (alpha - 1)


def _log_comb(n, k):
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def sgm_rdp(q, sigma, alpha):
    """Exact RDP of order ``alpha`` (integer >= 2) of one Poisson-subsampled
    Gaussian step with sampling rate ``q`` and noise multiplier ``sigma``
    (Mironov, Talwar and Zhang, 2019, integer-order formula)."""
    terms = [_log_comb(alpha, k) + (alpha - k) * math.log(1.0 - q) + k * math.log(q)
             + (k * k - k) / (2.0 * sigma ** 2) for k in range(alpha + 1)]
    m = max(terms)
    return (m + math.log(sum(math.exp(t - m) for t in terms))) / (alpha - 1)


def epsilon_sgm_exact(sigma, steps=R, q_s=Q_S, delta=DELTA, max_alpha=256):
    """(epsilon, best alpha) for ``steps`` compositions of the subsampled Gaussian
    step. Assumes record-level adjacency, per-record clipping and one
    subsampled-Gaussian application per step. Tighter than epsilon_rdp(), which
    uses the closed-form q^2 * alpha / (2 sigma^2) approximation."""
    best = (float("inf"), None)
    for a in range(2, max_alpha + 1):
        e = steps * sgm_rdp(q_s, sigma, a) + math.log(1.0 / delta) / (a - 1)
        if e < best[0]:
            best = (e, a)
    return best


def epsilon_site_level(sigma, rounds=R, delta=DELTA):
    """(epsilon, best alpha) when the unit of protection is a whole site: the
    clipped site update has sensitivity C, every site takes part in every round,
    and there is no subsampling amplification (plain Gaussian mechanism)."""
    best = (float("inf"), None)
    for a10 in range(11, 4000):
        a = a10 / 10.0
        e = rounds * a / (2.0 * sigma ** 2) + math.log(1.0 / delta) / (a - 1)
        if e < best[0]:
            best = (e, a)
    return best


def sigma_for_eps(eps, rounds=R, q_s=Q_S, alpha=ALPHA_TIGHT, delta=DELTA):
    budget = eps - np.log(1.0 / delta) / (alpha - 1)
    if budget <= 0:
        raise ValueError(f"epsilon={eps} is infeasible at alpha={alpha}")
    return float(np.sqrt(rounds * q_s ** 2 * alpha / (2 * budget)))


def mia_advantage(eps):
    return (np.exp(eps) - 1) / (np.exp(eps) + 1)


# Evaluation

def _predict(model, data):
    model.eval()
    X, y0, _, y2 = make_tensors(data)
    with torch.no_grad():
        rp, _, pp = model(X)
    rho_t = y0.squeeze().numpy()
    rho_p = np.nan_to_num(rp.squeeze().numpy(), nan=float(rho_t.mean()))
    prot_p = (torch.sigmoid(pp).squeeze() > 0.5).numpy().astype(int)
    prot_t = y2.squeeze().numpy().astype(int)
    return rho_t, rho_p, prot_t, prot_p


def _kappa(t, p):
    try:
        k = float(cohen_kappa_score(t, p))
        return 0.0 if np.isnan(k) else k
    except Exception:
        return 0.0


def evaluate(site_models, sites_test):
    """Per-site and pooled MSE (acquisition rate) and Cohen's kappa (protocol)."""
    per_mse, per_kap = {}, {}
    all_rt, all_rp, all_pt, all_pp = [], [], [], []
    for s in SITE_NAMES:
        rt, rp, pt, pp = _predict(site_models[s], sites_test[s])
        per_mse[s] = round(float(mean_squared_error(rt, rp)), 4)
        per_kap[s] = round(_kappa(pt, pp), 4)
        all_rt += rt.tolist(); all_rp += rp.tolist()
        all_pt += pt.tolist(); all_pp += pp.tolist()
    return dict(agg_mse=round(float(mean_squared_error(all_rt, all_rp)), 4),
                agg_kap=round(_kappa(all_pt, all_pp), 4),
                per_mse=per_mse, per_kap=per_kap)


def save_result(name, seed, result):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"{name}_seed{seed}.json")
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    return path


def report(name, seed, result):
    print(f"{name} (seed={seed}): MSE={result['agg_mse']:.4f} kappa={result['agg_kap']:.4f}")
    print(f"  per-site MSE:   {result['per_mse']}")
    print(f"  per-site kappa: {result['per_kap']}")
    print(f"  saved: {save_result(name, seed, result)}")


def seed_arg():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args().seed
