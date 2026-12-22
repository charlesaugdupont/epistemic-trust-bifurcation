"""Joint gain-by-loss audience-incentive experiment.

The simulation engine accepts independent audience exponents for the gain
(gamma) and loss (gamma_loss). This script explores them jointly with common
seeds across exponent pairs, and adds ex-ante group shares and trust-calibration
measures to the usual simulation summaries.

Small, self-contained smoke experiment:
    python epistemic_inequality_experiments.py --network hk --N 300 --reps 2 \
        --T 300 --burn 150 --gain-exponents 0,0.5,1 --loss-exponents 0,0.5,1

Paper-scale run on the Twitter network (requires network data from the README):
    python epistemic_inequality_experiments.py --network twitter --reps 10

Writes runs.csv (replicate-level), summary.csv (means, SDs, t-based 95%
confidence half-widths) and run_manifest.json. Replicate rows are checkpointed
atomically. An interrupted local run can be continued with --resume, provided
the saved settings match. This is computational comparative statics, not
empirical validation of human behaviour.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config as C
import engine as E
from epistemic_theory import (
    population_shares,
    threshold_from_degree,
    trust_diagnostics,
)
from sweep import summarize


def _parse_exponents(value):
    try:
        values = tuple(float(x.strip()) for x in value.split(",") if x.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "exponents must be comma-separated numbers"
        ) from exc
    if not values or any(not np.isfinite(x) or x < 0 for x in values):
        raise argparse.ArgumentTypeError(
            "provide finite, non-negative exponents"
        )
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("exponents must be unique")
    return values


def _degree_tercile_check_rates(degree, n_checks, n_received):
    cuts = np.quantile(degree, [1 / 3, 2 / 3])
    groups = (
        degree <= cuts[0],
        (degree > cuts[0]) & (degree <= cuts[1]),
        degree > cuts[1],
    )
    result = {}
    for i, mask in enumerate(groups, start=1):
        den = float(np.sum(n_received[mask]))
        result[f"check_rate_degree_tercile_{i}"] = (
            float(np.sum(n_checks[mask]) / den) if den > 0 else np.nan
        )
    return result


def _one_run(args, gamma_gain, gamma_loss, rep):
    seed = int(args.seed0 + rep)  # shared initial seed across exponent pairs
    kw = C.kwargs(
        args.network,
        N=args.N,
        m=args.m,
        p_tri=args.p_tri,
        T=args.T,
        burn=args.burn,
        phi=args.phi,
        cost=args.cost,
        rp=args.gain,
        rm=args.loss,
        tpr=args.tpr,
        fpr=args.fpr,
        gamma=gamma_gain,
        gamma_loss=gamma_loss,
        kscale="mean",
        seed=seed,
    )
    R = E.run(**kw)
    row = summarize(R)

    # This independent calculation should reproduce the engine's threshold.
    theta_formula = threshold_from_degree(
        R["deg"],
        cost=float(np.asarray(R["cost_vec"])[0]),
        gain=float(args.gain),
        loss=float(args.loss),
        gain_exponent=gamma_gain,
        loss_exponent=gamma_loss,
        normalize=True,
        mean_degree=float(R["deg"].mean()),
    )
    theta_engine = R["theta"][:, 0]
    row["theta_formula_max_abs_error"] = float(
        np.max(np.abs(np.asarray(theta_formula) - theta_engine))
    )

    true_quality = float(args.tpr - args.fpr)
    initial_trust = R["J0"][:, 0]
    row.update(population_shares(theta_engine, true_quality, initial_trust))
    row.update(trust_diagnostics(R["J"][:, 0], true_quality))
    row.update(
        _degree_tercile_check_rates(
            R["deg"], R["n_checks"][:, 0], R["n_recv"]
        )
    )
    total_received = float(R["n_recv"].sum())
    row["received_item_check_rate"] = (
        float(R["n_checks"][:, 0].sum() / total_received)
        if total_received > 0
        else np.nan
    )
    row.update(
        network=args.network,
        gamma_gain=float(gamma_gain),
        gamma_loss=float(gamma_loss),
        rep=int(rep),
        seed=seed,
        initial_trust_mean=float(np.mean(initial_trust)),
        degree_mean=float(R["deg"].mean()),
        degree_cv=float(R["deg"].std() / R["deg"].mean()),
    )
    return row


def _aggregate_runs(frame):
    keys = ["network", "gamma_gain", "gamma_loss"]
    excluded = set(keys + ["rep", "seed"])
    metrics = [
        c
        for c in frame.select_dtypes(include=[np.number]).columns
        if c not in excluded
    ]
    rows = []
    for key, group in frame.groupby(keys, sort=True):
        row = dict(zip(keys, key))
        row["n_reps"] = int(len(group))
        for metric in metrics:
            x = group[metric].dropna().to_numpy(dtype=float)
            n = len(x)
            row[f"{metric}_mean"] = float(x.mean()) if n else np.nan
            row[f"{metric}_sd"] = (
                float(x.std(ddof=1)) if n > 1 else np.nan
            )
            if n > 1:
                half_width = float(
                    student_t.ppf(0.975, n - 1)
                    * x.std(ddof=1)
                    / np.sqrt(n)
                )
            else:
                half_width = np.nan
            row[f"{metric}_ci95_halfwidth"] = half_width
        rows.append(row)
    return pd.DataFrame(rows)


def _run_settings(args):
    """Parameters that define replicate identity and must match when resuming."""
    return {
        "network": args.network,
        "N": int(args.N),
        "m": int(args.m),
        "p_tri": float(args.p_tri),
        "T": int(args.T),
        "burn": int(args.burn),
        "phi": float(args.phi),
        "cost": float(args.cost),
        "gain": float(args.gain),
        "loss": float(args.loss),
        "tpr": float(args.tpr),
        "fpr": float(args.fpr),
        "gain_exponents": [float(x) for x in args.gain_exponents],
        "loss_exponents": [float(x) for x in args.loss_exponents],
        "reps": int(args.reps),
        "seed0": int(args.seed0),
    }


def _atomic_csv(frame, path):
    """Write a CSV atomically so an interruption cannot leave a partial file."""
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False)
    os.replace(temp, path)


def run_experiment(args):
    if args.T <= 0 or not 0 <= args.burn < args.T:
        raise ValueError("require T > 0 and 0 <= burn < T")
    if args.reps < 1:
        raise ValueError("reps must be at least one")
    if args.checkpoint_every < 1:
        raise ValueError("checkpoint-every must be at least one")
    if args.cost < 0 or args.gain <= 0 or args.loss <= 0:
        raise ValueError("cost must be non-negative and gain/loss positive")
    if not 0 <= args.fpr <= 1 or not 0 <= args.tpr <= 1:
        raise ValueError("TPR and FPR must lie in [0, 1]")

    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "runs.csv"
    grouped_path = out_dir / "summary.csv"
    manifest_path = out_dir / "run_manifest.json"
    settings = _run_settings(args)

    if args.resume:
        if not manifest_path.is_file():
            raise ValueError("--resume requested but run_manifest.json is missing")
        saved_settings = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
        if saved_settings != settings:
            raise ValueError(
                "resume settings do not match run_manifest.json; "
                "use a new output directory"
            )
        if raw_path.is_file():
            existing = pd.read_csv(raw_path)
            required = {
                "network", "gamma_gain", "gamma_loss", "rep", "seed"
            }
            if not required.issubset(existing.columns):
                raise ValueError(
                    "existing runs.csv lacks replicate identity columns"
                )
            rows = existing.to_dict("records")
        else:
            rows = []
    else:
        rows = []
        # A fresh run must not leave stale results from an earlier invocation
        # in the output directory if this run is interrupted before checkpoint 1.
        for stale_path in (raw_path, grouped_path):
            if stale_path.exists():
                stale_path.unlink()
        manifest_path.write_text(
            json.dumps(settings, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    done_keys = {
        (
            str(row["network"]),
            float(row["gamma_gain"]),
            float(row["gamma_loss"]),
            int(row["rep"]),
        )
        for row in rows
    }
    if len(done_keys) != len(rows):
        raise ValueError("runs.csv contains duplicate replicate identities")
    n_total = (
        len(args.gain_exponents)
        * len(args.loss_exponents)
        * args.reps
    )
    done = len(done_keys)
    new_since_checkpoint = 0

    # Checkpoint after each replicate by default. A resumed run skips all
    # completed (gain exponent, loss exponent, replicate) identities.
    for gg in args.gain_exponents:
        for gl in args.loss_exponents:
            for rep in range(args.reps):
                key = (
                    str(args.network), float(gg), float(gl), int(rep)
                )
                if key in done_keys:
                    continue
                rows.append(_one_run(args, gg, gl, rep))
                done_keys.add(key)
                done += 1
                new_since_checkpoint += 1
                print(
                    f"[{done}/{n_total}] gamma_gain={gg:g}, "
                    f"gamma_loss={gl:g}, rep={rep + 1}",
                    flush=True,
                )
                if new_since_checkpoint >= args.checkpoint_every:
                    _atomic_csv(pd.DataFrame(rows), raw_path)
                    new_since_checkpoint = 0

    if new_since_checkpoint:
        _atomic_csv(pd.DataFrame(rows), raw_path)
    raw = pd.DataFrame(rows)
    grouped = _aggregate_runs(raw)
    _atomic_csv(grouped, grouped_path)
    print(f"Wrote {raw_path}")
    print(f"Wrote {grouped_path}")
    return raw, grouped


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--network",
        default="hk",
        help="hk or configured data network such as twitter",
    )
    p.add_argument(
        "--N", type=int, default=1000,
        help="node count for a generated HK network",
    )
    p.add_argument(
        "--m", type=int, default=3,
        help="edges per new node for a generated HK network",
    )
    p.add_argument(
        "--p-tri", dest="p_tri", type=float, default=0.5,
        help="HK triad-formation probability",
    )
    p.add_argument("--T", type=int, default=2000, help="items per simulation")
    p.add_argument("--burn", type=int, default=1000, help="burn-in items")
    p.add_argument("--reps", type=int, default=10, help="replicates per exponent pair")
    p.add_argument("--phi", type=float, default=0.3, help="share of fake items")
    p.add_argument("--cost", type=float, default=0.05, help="verification cost")
    p.add_argument("--gain", type=float, default=1.0, help="gain from sharing genuine information")
    p.add_argument("--loss", type=float, default=2.0, help="penalty for sharing fake information")
    p.add_argument("--tpr", type=float, default=0.80, help="checker true-positive rate")
    p.add_argument("--fpr", type=float, default=0.10, help="checker false-positive rate")
    p.add_argument(
        "--gain-exponents",
        type=_parse_exponents,
        default=(0.0, 0.5, 1.0, 1.5),
    )
    p.add_argument(
        "--loss-exponents",
        type=_parse_exponents,
        default=(0.0, 0.5, 1.0, 1.5),
    )
    p.add_argument(
        "--seed0", type=int, default=170000,
        help="first seed; shared across exponent pairs",
    )
    p.add_argument(
        "--out",
        default=str(HERE.parent / "data" / "epistemic_inequality"),
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="resume from runs.csv when run_manifest.json settings match",
    )
    p.add_argument(
        "--checkpoint-every",
        type=int,
        default=1,
        help="replicates between atomic runs.csv checkpoints",
    )
    return p


def main():
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
