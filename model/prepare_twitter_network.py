"""Reconstruct the paper's Twitter mutual-follow largest component.

The pinned source archive is osome-iu/SimSoM at commit
86fd92e042893de80b0f841d8a5afbe60d9672ba, whose data/data.zip has SHA-256
2a0e289b3c3e314c6b419d9b5fa57730268596dcfce1ca0e2cdc020563ecd24a.

Use the raw measures.tab and anonymized-friends.json files. Do NOT use the
prebuilt follower_network.gml: that graph has already been filtered to a
10,000-node k-core and randomly edge-sampled for SimSoM's own experiments.
This model instead retains reciprocal follows and the largest connected
component, yielding 14,128 nodes and 1,783,370 undirected edges.

Example from the repository root:
    mkdir -p data/simsom
    unzip /path/to/data.zip -d data/simsom
    python model/prepare_twitter_network.py --source-dir data/simsom/data/raw

The generated CSV is written to data/networks/twitter_simsom/derived/edges.csv,
which is the path expected by config.py.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DEFAULT_SOURCE = REPO_ROOT / "data" / "simsom" / "data" / "raw"
DEFAULT_OUTPUT = (
    REPO_ROOT / "data" / "networks" / "twitter_simsom" / "derived" / "edges.csv"
)


def reciprocal_largest_component(measure_ids, adjacency):
    """Return (LCC nodes, LCC edges, diagnostics) from raw adjacency data.

    Only IDs appearing in both the user table and adjacency keys are retained.
    An undirected edge is retained only when both directed follows are present.
    Self-loops are discarded. The largest connected component is then selected.
    """
    user_ids = sorted(
        {str(value) for value in measure_ids if value is not None and str(value)}
        & {str(key) for key in adjacency.keys()}
    )
    eligible = set(user_ids)

    directed_edges = set()
    for u in user_ids:
        for raw_v in adjacency.get(u, []):
            v = str(raw_v)
            if v in eligible and v != u:
                directed_edges.add((u, v))

    mutual_edges = [
        (u, v) for u, v in directed_edges
        if u < v and (v, u) in directed_edges
    ]
    mutual_edges.sort()
    if not mutual_edges:
        raise ValueError("No reciprocal edges remain after restricting to user IDs")

    node_index = {node: i for i, node in enumerate(user_ids)}
    src = np.fromiter(
        (node_index[u] for u, _ in mutual_edges),
        dtype=np.int64,
        count=len(mutual_edges),
    )
    dst = np.fromiter(
        (node_index[v] for _, v in mutual_edges),
        dtype=np.int64,
        count=len(mutual_edges),
    )

    rows = np.concatenate((src, dst))
    cols = np.concatenate((dst, src))
    graph = coo_matrix(
        (np.ones(len(rows), dtype=np.uint8), (rows, cols)),
        shape=(len(user_ids), len(user_ids)),
    ).tocsr()
    n_components, labels = connected_components(
        graph, directed=False, return_labels=True
    )
    component_sizes = np.bincount(labels, minlength=n_components)
    lcc_label = int(np.argmax(component_sizes))
    lcc_mask = labels == lcc_label
    lcc_nodes = [
        user_ids[i] for i in np.flatnonzero(lcc_mask)
    ]

    keep_edge = lcc_mask[src] & lcc_mask[dst]
    lcc_edges = [
        (user_ids[int(i)], user_ids[int(j)])
        for i, j in zip(src[keep_edge], dst[keep_edge])
    ]
    lcc_edges.sort()

    diagnostics = {
        "eligible_nodes": len(user_ids),
        "restricted_directed_arcs": len(directed_edges),
        "mutual_edges_all_components": len(mutual_edges),
        "mutual_components": int(n_components),
        "largest_component_nodes": len(lcc_nodes),
        "largest_component_edges": len(lcc_edges),
    }
    return lcc_nodes, lcc_edges, diagnostics


def load_and_reconstruct(source_dir):
    """Read the two raw source files and reconstruct the reciprocal LCC."""
    source_dir = Path(source_dir)
    measures_path = source_dir / "measures.tab"
    adjacency_path = source_dir / "anonymized-friends.json"
    if not measures_path.is_file():
        raise FileNotFoundError(f"Missing user table: {measures_path}")
    if not adjacency_path.is_file():
        raise FileNotFoundError(f"Missing adjacency list: {adjacency_path}")

    with measures_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if not reader.fieldnames or "ID" not in reader.fieldnames:
            raise ValueError("measures.tab must contain an 'ID' column")
        rows = list(reader)
    measure_ids = [row["ID"] for row in rows if row.get("ID")]

    with adjacency_path.open("r", encoding="utf-8") as fh:
        adjacency = json.load(fh)
    if not isinstance(adjacency, dict):
        raise ValueError("anonymized-friends.json must contain a JSON object")

    lcc_nodes, lcc_edges, diagnostics = reciprocal_largest_component(
        measure_ids, adjacency
    )
    diagnostics.update(
        measure_rows=len(rows),
        measure_unique_ids=len(set(measure_ids)),
        adjacency_keys=len(adjacency),
        raw_adjacency_arcs=sum(len(v) for v in adjacency.values()),
    )
    return lcc_nodes, lcc_edges, diagnostics


def write_edge_csv(edges, output_path):
    """Write a deterministic undirected edge list with the engine's CSV schema."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id_1", "id_2"])
        writer.writerows(edges)
    return output_path


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--expected-nodes",
        type=int,
        default=14128,
        help="Expected LCC node count; set to 0 to disable this check.",
    )
    parser.add_argument(
        "--expected-edges",
        type=int,
        default=1783370,
        help="Expected LCC edge count; set to 0 to disable this check.",
    )
    return parser


def main():
    args = build_parser().parse_args()
    nodes, edges, diagnostics = load_and_reconstruct(args.source_dir)
    print(f"Source: {args.source_dir.resolve()}")
    for key, value in diagnostics.items():
        print(f"{key}={value}")

    if args.expected_nodes and len(nodes) != args.expected_nodes:
        raise SystemExit(
            f"Expected {args.expected_nodes} LCC nodes, found {len(nodes)}"
        )
    if args.expected_edges and len(edges) != args.expected_edges:
        raise SystemExit(
            f"Expected {args.expected_edges} LCC edges, found {len(edges)}"
        )

    output = write_edge_csv(edges, args.output)
    print(f"wrote={output.resolve()}")
    print(f"output_nodes={len(nodes)}")
    print(f"output_edges={len(edges)}")


if __name__ == "__main__":
    main()
