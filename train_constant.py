"""Constant predictor: pooled training-set mean for the acquisition rate and the
pooled majority class for the protocol label. It uses no federated training and
gives the floor that any learned method has to beat (kappa is 0 by construction)."""

import numpy as np
import torch
import torch.nn as nn

from common import SITE_NAMES, evaluate, load_cohort, report, seed_arg


class ConstantModel(nn.Module):
    def __init__(self, rho, protocol_logit):
        super().__init__()
        self.rho, self.logit = float(rho), float(protocol_logit)

    def forward(self, x):
        n = x.shape[0]
        return (torch.full((n, 1), self.rho), torch.zeros(n, 1),
                torch.full((n, 1), self.logit))


def train(seed=42):
    sites_train, sites_test = load_cohort()
    rho = np.concatenate([sites_train[s]["rho"] for s in SITE_NAMES]).mean()
    g = np.concatenate([sites_train[s]["g_true"] for s in SITE_NAMES]).mean()
    model = ConstantModel(rho, 1.0 if g >= 0.5 else -1.0)
    return evaluate({s: model for s in SITE_NAMES}, sites_test)


if __name__ == "__main__":
    seed = seed_arg()
    report("Constant", seed, train(seed))
