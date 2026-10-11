"""Pseudobulk the KOLF2.1J iPSC genome-scale CRISPRi atlas (Nourreddine et al. 2026) from Figshare.

Usage: uv run scripts/build_kolf_bulk.py --genes gene_names.csv -o data/kolf/KOLF_ipsc_bulk_01.h5ad
           [--workers 6] [--chunk-mb 320] [--min-interval 0.5] [--max-chunks N]

The atlas knocks down 11,687 expressed genes in KOLF2.1J iPSCs (2.66M QC-filtered single-guide
cells, 146,747 non-targeting controls, a median of 218 cells per target) and ships as one
189 GB h5ad (figshare.plus 27261219, CC BY 4.0): a CSC matrix of float32 counts with int64
indices, uncompressed. Nothing is downloaded to disk. Figshare throttles by request count, not
bytes, so the work is arranged to need few requests: the two sparse arrays' chunk indexes are
walked once (about 2,400 index-node reads, cached next to the output), then worker processes
fetch each column chunk's bytes in two range requests — the file lays consecutive HDF5 chunks
out contiguously apart from the index nodes between them — and sum its counts per target on
the model's genes. Every request, in every process, waits its turn at one shared rate limiter
that slows down on 429. Progress is checkpointed, so an interrupted run resumes, and every
chunk is checked against the file's own per-gene totals (`var.total_counts`, computed before
its last 2% cell filter, so sums land at ~98%). The result has the layout of Replogle's
published `*_raw_bulk_01.h5ad` — mean UMI per cell per target, `num_cells_filtered`,
`gene_name` — and `build_pseudobulk.py --replogle` reads it like one.
"""

import argparse
import io
import multiprocessing as mp
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd

URL = "https://ndownloader.figshare.com/files/64650261"
CONTROL = "NTC"
BLOCK = 32 * 2**20  # read-ahead for the header and the obs/var columns
INDEX_BLOCK = 256 * 2**10  # for walking the chunk indexes: nodes are a few KB apart from data

# One request budget for every process (see the module docstring).
_LIMIT: dict = {}


def set_limiter(lock, next_at, interval) -> None:
    _LIMIT.update(lock=lock, next_at=next_at, interval=interval)


def throttle(hit_429: bool = False) -> None:
    if not _LIMIT:
        return
    with _LIMIT["lock"]:
        if hit_429:
            _LIMIT["interval"].value = min(_LIMIT["interval"].value * 1.5, 10.0)
        now = time.time()
        wait = max(0.0, _LIMIT["next_at"].value - now)
        _LIMIT["next_at"].value = max(now, _LIMIT["next_at"].value) + _LIMIT["interval"].value
    time.sleep(wait)


def fetch(start: int, n: int, tries: int = 10) -> bytes:
    """`n` bytes of the remote file from `start`, by one HTTP range request (retried)."""
    req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{start + n - 1}"})
    hit_429 = False
    for attempt in range(tries):
        throttle(hit_429)
        hit_429 = False
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                buf = r.read()
            if len(buf) != n:
                raise OSError(f"short read: {len(buf)} of {n} bytes")
            return buf
        except Exception as e:  # noqa: BLE001 — transient HTTP failures; retried with backoff
            if attempt == tries - 1:
                raise
            wait = 5.0 * (attempt + 1)
            if isinstance(e, urllib.error.HTTPError) and e.code == 429:
                hit_429 = True
                wait = float(e.headers.get("Retry-After") or 20 * (attempt + 1))
            print(f"range {start}+{n}: retry {attempt + 1} in {wait:.0f}s after {e}", flush=True)
            time.sleep(wait)
    raise AssertionError("unreachable")


class RangeFile(io.RawIOBase):
    """A read-only, seekable view of the remote file for h5py: block-cached range requests.

    Reads smaller than a block come from an LRU cache of aligned blocks (the B-tree's root and
    inner nodes stay resident while its leaves stream past); larger reads are fetched whole.
    """

    def __init__(self, size: int, block: int, slots: int = 64):
        self.size, self.block, self.slots, self.pos = size, block, slots, 0
        self.cache: OrderedDict[int, bytes] = OrderedDict()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def _block(self, i: int) -> bytes:
        if i in self.cache:
            self.cache.move_to_end(i)
            return self.cache[i]
        start = i * self.block
        data = fetch(start, min(self.block, self.size - start))
        self.cache[i] = data
        if len(self.cache) > self.slots:
            self.cache.popitem(last=False)
        return data

    def readinto(self, b) -> int:
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        if n >= self.block:
            b[:n] = fetch(self.pos, n)
        else:
            first, last = self.pos // self.block, (self.pos + n - 1) // self.block
            raw = b"".join(self._block(i) for i in range(first, last + 1))
            off = self.pos - first * self.block
            b[:n] = raw[off : off + n]
        self.pos += n
        return n


def remote_size() -> int:
    throttle()
    req = urllib.request.Request(URL, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return int(r.headers["Content-Range"].split("/")[1])


def categorical(group: h5py.Group) -> tuple[np.ndarray, np.ndarray]:
    cats = np.array(
        [c.decode() if isinstance(c, bytes) else str(c) for c in group["categories"][:]]
    )
    return cats, group["codes"][:]


def chunk_map(dset: h5py.Dataset) -> tuple[np.ndarray, np.ndarray]:
    """Byte offset and stored size of every HDF5 chunk of a 1-D dataset, by one index walk."""
    cs = dset.chunks[0]
    n = -(-dset.shape[0] // cs)
    offsets, sizes = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)

    def visit(info) -> None:
        i = info.chunk_offset[0] // cs
        offsets[i], sizes[i] = info.byte_offset, info.size

    dset.id.chunk_iter(visit)
    if (sizes == 0).any():
        raise RuntimeError(f"{dset.name}: {int((sizes == 0).sum())} chunks unallocated")
    return offsets, sizes


def plan(indptr: np.ndarray, mapped: np.ndarray, target_nnz: int) -> list[tuple[int, int]]:
    """Column ranges [j0, j1) of about `target_nnz` entries, trimmed of unmapped edge columns."""
    chunks, start, acc = [], 0, 0
    nnz = np.diff(indptr)
    for j in range(len(nnz)):
        acc += int(nnz[j])
        if acc >= target_nnz or j == len(nnz) - 1:
            lo, hi = start, j + 1
            while lo < hi and not mapped[lo]:
                lo += 1
            while hi > lo and not mapped[hi - 1]:
                hi -= 1
            if lo < hi:
                chunks.append((lo, hi))
            start, acc = j + 1, 0
    return chunks


# Set in the parent before the pool forks: the chunk maps and the column pointer.
_LAYOUT: dict = {}


def _init(lock, next_at, interval) -> None:
    set_limiter(lock, next_at, interval)


def read_slice(name: str, a: int, b: int) -> np.ndarray:
    """Elements [a, b) of the 1-D array `name`, as raw bytes of its HDF5 chunks.

    The span from the first chunk to the last is fetched in one request when it is mostly
    chunk bytes (it is: index nodes of a few KB sit between runs of ~27 MB); otherwise each
    chunk is fetched apart.
    """
    offsets, sizes, cs, dtype = (_LAYOUT[name][k] for k in ("offsets", "sizes", "chunk", "dtype"))
    first, last = a // cs, (b - 1) // cs
    off, size = offsets[first : last + 1], sizes[first : last + 1]
    lo, hi = int(off[0]), int(off[-1] + size[-1])
    if size.sum() >= 0.9 * (hi - lo):
        span = fetch(lo, hi - lo)
        raw = b"".join(
            span[o - lo : o - lo + s] for o, s in zip(off.tolist(), size.tolist(), strict=True)
        )
    else:
        raw = b"".join(fetch(o, s) for o, s in zip(off.tolist(), size.tolist(), strict=True))
    if len(raw) != (last - first + 1) * cs * np.dtype(dtype).itemsize:
        raise OSError(f"{name}: chunks {first}-{last} gave {len(raw)} bytes")
    return np.frombuffer(raw, dtype=dtype)[a - first * cs : b - first * cs]


def chunk_sums(args: tuple) -> tuple[int, np.ndarray, np.ndarray, float]:
    """(chunk id, per-target sums [targets x cols], per-column totals, seconds) of one chunk."""
    cid, j0, j1, codes, n_targets = args
    t0 = time.time()
    try:
        ptr = _LAYOUT["indptr"][j0 : j1 + 1]
        a, b = int(ptr[0]), int(ptr[-1])
        rows = read_slice("indices", a, b)
        data = read_slice("data", a, b).astype(np.float64)
    except Exception as e:  # noqa: BLE001 — keep the parent's error picklable and informative
        raise RuntimeError(f"chunk {cid} (cols {j0}-{j1}): {type(e).__name__}: {e}") from None
    cols = np.repeat(np.arange(j1 - j0), np.diff(ptr))
    flat = codes[rows].astype(np.int64) * (j1 - j0) + cols
    sums = np.bincount(flat, weights=data, minlength=n_targets * (j1 - j0))
    totals = np.bincount(cols, weights=data, minlength=j1 - j0)
    return cid, sums.reshape(n_targets, j1 - j0), totals, time.time() - t0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--genes", type=Path, required=True, help="the model's gene_names.csv")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--chunk-mb", type=int, default=320, help="indices + data bytes per chunk")
    parser.add_argument("--max-chunks", type=int, default=0, help="stop after N chunks (a test)")
    parser.add_argument("--checkpoint-every", type=int, default=40)
    parser.add_argument(
        "--min-interval", type=float, default=0.5, help="seconds between HTTP requests, all workers"
    )
    args = parser.parse_args()

    genes = pd.read_csv(args.genes, header=None)[0].astype(str).tolist()
    index = {g: i for i, g in enumerate(genes)}

    ctx = mp.get_context("fork")
    lock, next_at = ctx.Lock(), ctx.Value("d", 0.0)
    interval = ctx.Value("d", args.min_interval)
    set_limiter(lock, next_at, interval)
    size = remote_size()
    f = h5py.File(RangeFile(size, BLOCK), "r")
    symbols = np.array(
        [s.decode() if isinstance(s, bytes) else str(s) for s in f["var"]["_index"][:]]
    )
    var_totals = f["var"]["total_counts"][:].astype(np.float64)
    indptr = f["X"]["indptr"][:]
    n_cells, n_var = (int(v) for v in f["X"].attrs["shape"])
    targets, codes = categorical(f["obs"]["gene_target"])
    f.close()

    layout_path = args.output.with_suffix(".layout.npz")
    if layout_path.exists():
        saved = np.load(layout_path, allow_pickle=False)
        layout = {k: saved[k] for k in saved.files}
    else:
        print("walking the chunk indexes of X/data and X/indices", flush=True)
        t0 = time.time()
        f = h5py.File(RangeFile(size, INDEX_BLOCK, slots=256), "r")
        layout = {}
        for name in ("data", "indices"):
            dset = f["X"][name]
            layout[f"{name}_offsets"], layout[f"{name}_sizes"] = chunk_map(dset)
            layout[f"{name}_chunk"] = np.array(dset.chunks[0])
            layout[f"{name}_dtype"] = np.array(str(dset.dtype))
        f.close()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(layout_path, **layout)
        print(f"chunk indexes walked in {time.time() - t0:.0f}s", flush=True)
    for name in ("data", "indices"):
        _LAYOUT[name] = {
            "offsets": layout[f"{name}_offsets"],
            "sizes": layout[f"{name}_sizes"],
            "chunk": int(layout[f"{name}_chunk"]),
            "dtype": str(layout[f"{name}_dtype"]),
        }
    _LAYOUT["indptr"] = indptr

    columns = np.array([index.get(s, -1) for s in symbols])
    mapped = columns >= 0
    measured = np.zeros(len(genes), dtype=bool)
    measured[columns[mapped]] = True
    cells = np.bincount(codes, minlength=len(targets)).astype(np.int64)
    chunks = plan(indptr, mapped, args.chunk_mb * 2**20 // 12)
    if args.max_chunks:
        chunks = chunks[: args.max_chunks]
    total_bytes = sum(int(indptr[j1] - indptr[j0]) for j0, j1 in chunks) * 12
    print(
        f"{n_cells} cells x {n_var} genes; {len(targets)} targets "
        f"({int(cells[targets == CONTROL][0])} control cells); {int(mapped.sum())} genes on the "
        f"model axis -> {len(chunks)} chunks, {total_bytes / 1e9:.1f} GB to stream",
        flush=True,
    )

    state = args.output.with_suffix(".partial.npz")
    sums = np.zeros((len(targets), len(genes)))
    done: set[int] = set()
    if state.exists():
        saved = np.load(state, allow_pickle=False)
        sums, done = saved["sums"], set(saved["done"].tolist())
        print(f"resuming: {len(done)} chunks done", flush=True)

    pending = [(cid, j0, j1) for cid, (j0, j1) in enumerate(chunks) if cid not in done]
    jobs = [(cid, j0, j1, codes, len(targets)) for cid, j0, j1 in pending]
    t0, streamed, since_save = time.time(), 0, 0
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=ctx,
        initializer=_init,
        initargs=(lock, next_at, interval),
    ) as pool:
        for cid, part, totals, seconds in pool.map(chunk_sums, jobs, chunksize=1):
            j0, j1 = chunks[cid]
            # var.total_counts predates the file's last cell filter: every column sums to about
            # 98% of it, never more. Rare genes can lose a larger share by chance (LINC02198:
            # 22 of 26), so the lower bound also allows a few standard deviations of counts.
            expected = var_totals[j0:j1]
            slack = np.maximum(0.1 * expected, 5.0 * np.sqrt(expected) + 2.0)
            bad = (totals > expected + 0.5) | (totals < expected - slack)
            if bad.any():
                worst = int(np.flatnonzero(bad)[0])
                raise RuntimeError(
                    f"chunk {cid}: column {j0 + worst} ({symbols[j0 + worst]}) sums to "
                    f"{totals[worst]:.0f}, the file says {expected[worst]:.0f}"
                )
            local = columns[j0:j1]
            keep = local >= 0
            np.add.at(sums.T, local[keep], part[:, keep].T)
            done.add(cid)
            streamed += int(indptr[j1] - indptr[j0]) * 12
            since_save += 1
            if since_save >= args.checkpoint_every or len(done) == len(chunks):
                np.savez(state, sums=sums, done=np.array(sorted(done)))
                since_save = 0
            rate = streamed / max(time.time() - t0, 1e-9) / 1e6
            print(
                f"chunk {cid} cols {j0}-{j1} ok ({seconds:.0f}s); {len(done)}/{len(chunks)}, "
                f"{streamed / 1e9:.1f} GB at {rate:.1f} MB/s; request interval "
                f"{interval.value:.2f}s",
                flush=True,
            )

    if args.max_chunks:
        print("test run; not writing the pseudobulk")
        return
    symbol = ["non-targeting" if t == CONTROL else t for t in targets]
    obs = pd.DataFrame(
        {"num_cells_filtered": cells.astype(np.float64)},
        index=[f"{i}_{s}_P1P2_NA" for i, s in enumerate(symbol)],
    )
    var = pd.DataFrame({"gene_name": np.array(genes)[measured]}, index=np.array(genes)[measured])
    mean = (sums / np.maximum(cells, 1)[:, None])[:, measured].astype(np.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ad.AnnData(X=mean, obs=obs, var=var).write_h5ad(args.output)
    state.unlink(missing_ok=True)
    n_genes, n_cells = int(measured.sum()), int(cells.sum())
    print(f"{args.output}: {len(targets)} targets x {n_genes} genes, {n_cells} cells")


if __name__ == "__main__":
    main()
