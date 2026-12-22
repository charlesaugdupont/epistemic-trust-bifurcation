"""Reproduce the deterministic ex-ante group-share sensitivity CSV.

This reads the undirected edge list produced by prepare_twitter_network.py
and evaluates the analytical checking threshold for every node and gain/loss
audience-exponent pair. It does not run the diffusion model.

From the repository root:
    python model/ex_ante_sensitivity.py \\
        --edges data/networks/twitter_simsom/derived/edges.csv \\
        --out data/ex_ante_exponent_sensitivity.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from epistemic_theory import ex_ante_sensitivity


def _parse_exponents(value):
    try:
        values = tuple(float(part.strip()) for part in value.split(",") if part.strip())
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


def degree_sequence_from_edges(edge_path):
    """Recover node degrees from a simple undirected edge-list CSV."""
    edge_path = Path(edge_path)
    if not edge_path.is_file():
        raise FileNotFoundError(edge_path)
    frame = pd.read_csv(edge_path, dtype=str)
    required = {"id_1", "id_2"}
    if not required.issubset(frame.columns):
        raise ValueError(f"edge list must contain columns {sorted(required)}")
    if frame.empty:
        raise ValueError("edge list contains no edges")
    if frame[["id_1", "id_2"]].isna().any().any():
        raise ValueError("edge list contains missing endpoint IDs")
    if (frame["id_1"] == frame["id_2"]).any():
        raise ValueError("edge list contains self-loops")
    if frame.duplicated(["id_1", "id_2"]).any():
        raise ValueError("edge list contains duplicate directed rows")
    endpoints = pd.concat(
        [frame["id_1"], frame["id_2"]], ignore_index=True
    )
    degree = endpoints.value_counts(sort=False).to_numpy(dtype=np.int64)
    return np.sort(degree), int(len(frame))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--edges",
        type=Path,
        default=(
            HERE.parent / "data" / "networks" / "twitter_simsom"
            / "derived" / "edges.csv"
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=HERE.parent / "data" / "ex_ante_exponent_sensitivity.csv",
    )
    parser.add_argument("--gain-exponents", type=_parse_exponents,
                        default=(0.0, 0.5, 1.0, 1.5))
    parser.add_argument("--loss-exponents", type=_parse_exponents,
                        default=(0.0, 0.5, 1.0, 1.5))
    parser.add_argument("--cost", type=float, default=0.05)
    parser.add_argument("--gain", type=float, default=1.0)
    parser.add_argument("--loss", type=float, default=2.0)
    parser.add_argument("--tpr", type=float, default=0.80)
    parser.add_argument("--fpr", type=float, default=0.10)
    parser.add_argument("--initial-trust", type=float, default=1.0 / 3.0)
    parser.add_argument("--expected-nodes", type=int, default=14128,
                        help="Expected number of nodes; set to 0 to disable.")
    parser.add_argument("--expected-edges", type=int, default=1783370,
                        help="Expected number of edges; set to 0 to disable.")
    return parser


def main():
    args = build_parser().parse_args()
    degree, n_edges = degree_sequence_from_edges(args.edges)
    if args.expected_nodes and degree.size != args.expected_nodes:
        raise SystemExit(
            f"Expected {args.expected_nodes} nodes, found {degree.size}"
        )
    if args.expected_edges and n_edges != args.expected_edges:
        raise SystemExit(
            f"Expected {args.expected_edges} edges, found {n_edges}"
        )

    rows = ex_ante_sensitivity(
        degree,
        gain_exponents=args.gain_exponents,
        loss_exponents=args.loss_exponents,
        cost=args.cost,
        gain=args.gain,
        loss=args.loss,
        true_quality=args.tpr - args.fpr,
        initial_trust=args.initial_trust,
    )
    result = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)

    print(f"nodes={degree.size}")
    print(f"edges={n_edges}")
    print(f"mean_degree={degree.mean():.8f}")
    print(f"wrote={args.out.resolve()}")
    print(result[[
        "gamma_gain", "gamma_loss",
        "priced_out_and_initially_inactive_share",
        "viable_but_initially_inactive_share",
        "initially_eligible_and_viable_share",
    ]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
