"""Build the gene relation graph: STRING's evidence channels plus an ESM-2 similarity kNN.

Usage: uv run scripts/build_graph.py --genes GENES.txt --string-links LINKS.gz --string-info INFO.gz
           [--esm ESM2_pert_features.pt --knn 10] [--min-score 700] -o models/graph/string.npz
           [--targets pert_counts.csv]

`GENES.txt` is the model's gene axis (a trained run's `genes.txt`, or the support set's
`gene_names.csv`). Prints edges per relation and how many of a round's targets have any edge.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from vcc26.features import esm_features
from vcc26.graph import concat, knn_edges, string_edges


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--genes", type=Path, required=True)
    parser.add_argument("--string-links", type=Path, required=True)
    parser.add_argument("--string-info", type=Path, required=True)
    parser.add_argument("--min-score", type=int, default=700)
    parser.add_argument("--esm", type=Path, default=None)
    parser.add_argument("--knn", type=int, default=10)
    parser.add_argument("--targets", type=Path, default=None, help="a pert_counts.csv")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()

    if args.genes.suffix == ".csv":  # gene_names.csv, with its header
        genes = pd.read_csv(args.genes).iloc[:, 0].astype(str).tolist()
    else:  # a run's genes.txt, one symbol per line
        genes = args.genes.read_text().split()
    parts = [string_edges(args.string_links, args.string_info, genes, min_score=args.min_score)]
    if args.esm:
        names, esm = esm_features(args.esm)
        index = {g: i for i, g in enumerate(names)}
        vectors = np.full((len(genes), esm.shape[1]), np.nan, dtype=np.float32)
        for i, g in enumerate(genes):
            if g in index:
                vectors[i] = esm[index[g]]
        parts.append(knn_edges(genes, vectors, args.knn, "similar_protein"))
    graph = concat(parts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    graph.save(args.output)
    connected = np.zeros(len(genes), dtype=bool)
    connected[graph.src] = True
    print(
        f"{args.output}: {len(genes)} genes, {len(graph)} edges, "
        f"{int(connected.sum())} connected genes"
    )
    for name, n in graph.counts().items():
        print(f"  {name:16s} {n:9d} edges")
    if args.targets:
        wanted = pd.read_csv(args.targets)["target_gene"]
        gene_index = {g: i for i, g in enumerate(genes)}
        hit = sum(connected[gene_index[t]] for t in wanted if t in gene_index)
        print(f"{args.targets}: {hit}/{len(wanted)} targets have edges")


if __name__ == "__main__":
    main()
