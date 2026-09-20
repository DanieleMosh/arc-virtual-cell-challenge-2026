"""Typed relations between the model's genes, for a relational GNN.

A `Graph` is an edge list over the gene axis: `src`, `dst` index genes, `rel` indexes
`relations`, `weight` carries per-edge evidence (a STRING channel score, a cosine similarity,
later a signed effect). Relations are kept separate so a model can attend to each one on its
own, and so a trial can drop any of them (`select`). Undirected sources store both directions.
"""

import gzip
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STRING_CHANNELS = ("experimental", "database", "coexpression", "textmining")
STRING_MIN_SCORE = 700  # STRING's "high confidence"


@dataclass(frozen=True)
class Graph:
    genes: list[str]
    relations: list[str]
    src: np.ndarray  # [edges] int64
    dst: np.ndarray  # [edges] int64
    rel: np.ndarray  # [edges] int64, index into relations
    weight: np.ndarray  # [edges] float32

    def __len__(self) -> int:
        return len(self.src)

    def counts(self) -> dict[str, int]:
        return {r: int((self.rel == i).sum()) for i, r in enumerate(self.relations)}

    def select(self, relations: list[str]) -> "Graph":
        """Only these relations, in this order (a trial's ablation)."""
        missing = [r for r in relations if r not in self.relations]
        if missing:
            raise ValueError(f"unknown relations {missing}; have {self.relations}")
        index = {r: i for i, r in enumerate(relations)}
        old = np.array([index.get(r, -1) for r in self.relations])
        keep = old[self.rel] >= 0
        return Graph(
            self.genes,
            list(relations),
            self.src[keep],
            self.dst[keep],
            old[self.rel[keep]],
            self.weight[keep],
        )

    def save(self, path: Path | str) -> None:
        np.savez_compressed(
            path,
            genes=np.array(self.genes),
            relations=np.array(self.relations),
            src=self.src,
            dst=self.dst,
            rel=self.rel,
            weight=self.weight,
        )

    @classmethod
    def load(cls, path: Path | str) -> "Graph":
        z = np.load(path, allow_pickle=False)
        return cls(
            [str(g) for g in z["genes"]],
            [str(r) for r in z["relations"]],
            z["src"].astype(np.int64),
            z["dst"].astype(np.int64),
            z["rel"].astype(np.int64),
            z["weight"].astype(np.float32),
        )


def concat(parts: list[Graph]) -> Graph:
    """Graphs on one gene axis, relations concatenated (names must not repeat)."""
    genes = parts[0].genes
    if any(p.genes != genes for p in parts):
        raise ValueError("graphs must share one gene axis")
    relations = [r for p in parts for r in p.relations]
    if len(set(relations)) != len(relations):
        raise ValueError(f"repeated relation names in {relations}")
    offsets = np.cumsum([0] + [len(p.relations) for p in parts[:-1]])
    return Graph(
        genes,
        relations,
        np.concatenate([p.src for p in parts]),
        np.concatenate([p.dst for p in parts]),
        np.concatenate([p.rel + o for p, o in zip(parts, offsets, strict=True)]),
        np.concatenate([p.weight for p in parts]),
    )


def edges(genes: list[str], relations: list[str], rows: list[tuple]) -> Graph:
    """A Graph from (src, dst, rel, weight) rows, self-loops dropped, sorted by relation."""
    a = np.array(rows, dtype=np.float64).reshape(-1, 4)
    a = a[a[:, 0] != a[:, 1]]
    a = a[np.lexsort((a[:, 1], a[:, 0], a[:, 2]))]
    return Graph(
        genes,
        list(relations),
        a[:, 0].astype(np.int64),
        a[:, 1].astype(np.int64),
        a[:, 2].astype(np.int64),
        a[:, 3].astype(np.float32),
    )


def string_edges(
    links: Path | str,
    info: Path | str,
    genes: list[str],
    channels: tuple[str, ...] = STRING_CHANNELS,
    min_score: int = STRING_MIN_SCORE,
) -> Graph:
    """STRING's evidence channels as relations, on the gene axis.

    `links` is `<taxon>.protein.links.detailed.v<ver>.txt.gz` (space-separated: protein1
    protein2 and one score column per channel, both directions listed), `info` the matching
    `protein.info` file (tab-separated, `#string_protein_id preferred_name ...`) mapping
    proteins to gene symbols. An edge per channel with score >= `min_score`, weight = score/1000.
    """
    symbol = {}
    with gzip.open(info, "rt") as f:
        header = f.readline().lstrip("#").split("\t")
        name = header.index("preferred_name")
        for line in f:
            parts = line.rstrip("\n").split("\t")
            symbol[parts[0]] = parts[name]
    index = {g: i for i, g in enumerate(genes)}
    rows = []
    with gzip.open(links, "rt") as f:
        header = f.readline().split()
        columns = [header.index(c) for c in channels]
        for line in f:
            parts = line.split()
            a = index.get(symbol.get(parts[0], ""), -1)
            b = index.get(symbol.get(parts[1], ""), -1)
            if a < 0 or b < 0:
                continue
            for r, c in enumerate(columns):
                score = int(parts[c])
                if score >= min_score:
                    rows.append((a, b, r, score / 1000))
    return edges(genes, list(channels), rows)


def knn_edges(genes: list[str], vectors: np.ndarray, k: int, name: str) -> Graph:
    """Each gene's `k` nearest others by cosine similarity of `vectors` [genes, d].

    A gene whose vector is NaN or zero gets no edges and is nobody's neighbour.
    """
    ok = np.isfinite(vectors).all(1) & (np.linalg.norm(vectors, axis=1) > 0)
    v = np.where(ok[:, None], vectors, 0.0)
    v = v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-8)
    rows = []
    for start in range(0, len(genes), 2048):  # blockwise: the full similarity matrix is G x G
        block = v[start : start + 2048] @ v.T
        block[~ok[start : start + 2048]] = -np.inf
        block[:, ~ok] = -np.inf
        for i in range(block.shape[0]):
            block[i, start + i] = -np.inf  # not itself
        nearest = np.argpartition(-block, kth=min(k, block.shape[1] - 1), axis=1)[:, :k]
        for i, row in enumerate(nearest):
            for j in row:
                if np.isfinite(block[i, j]):
                    rows.append((start + i, j, 0, float(block[i, j])))
    return edges(genes, [name], rows)
