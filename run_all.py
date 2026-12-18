"""Train every method for each seed, run the privacy sweep, and build the tables."""

import argparse
import time

import make_tables
import run_noise_sanity
import run_privacy_sweep
import train_centralized
import train_constant
import train_untrained
import train_fedavg
import train_fedavg_pidtt
import train_fedprox
import train_local_only
import train_pbflop
import train_pbflop_nopriv
import train_per_fedavg
import train_pfedme
from common import report

METHODS = [
    ("Untrained", train_untrained.train),
    ("Constant", train_constant.train),
    ("Centralized", train_centralized.train),
    ("Local_Only", train_local_only.train),
    ("FedAvg", train_fedavg.train),
    ("FedProx", train_fedprox.train),
    ("FedAvg_eta1", lambda seed: train_fedavg.train(seed, server_lr=1.0)),
    ("FedProx_eta1", lambda seed: train_fedprox.train(seed, server_lr=1.0)),
    ("pFedMe", train_pfedme.train),
    ("Per_FedAvg", train_per_fedavg.train),
    ("FedAvg_piDTT", train_fedavg_pidtt.train),
    ("PBFL_OP_NoPriv", train_pbflop_nopriv.train),
    ("PBFL_OP", train_pbflop.train),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123])
    p.add_argument("--methods", nargs="+", default=[m for m, _ in METHODS])
    p.add_argument("--skip-sweep", action="store_true")
    p.add_argument("--skip-sanity", action="store_true")
    args = p.parse_args()

    for seed in args.seeds:
        for name, fn in METHODS:
            if name not in args.methods:
                continue
            t0 = time.time()
            report(name, seed, fn(seed))
            print(f"  time: {time.time() - t0:.0f} s", flush=True)

    if not args.skip_sweep:
        run_privacy_sweep.main(seed=42)

    if not args.skip_sanity:
        run_noise_sanity.main(seeds=args.seeds)

    make_tables.main()


if __name__ == "__main__":
    main()
