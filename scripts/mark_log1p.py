"""Add the `uns/log1p` marker to h5ad files whose X is already log1p-transformed.

cell-load refuses to mix files with and without the marker. In Arc's support set only the
H1 file carries it; the Replogle files are log1p too (non-integer X, max ~7) but unmarked.

Usage: uv run scripts/mark_log1p.py FILE.h5 [FILE.h5 ...]
"""

import sys

import h5py


def mark(path: str) -> None:
    with h5py.File(path, "r+") as f:
        uns = f.require_group("uns")
        if "log1p" in uns:
            return
        group = uns.create_group("log1p")
        group.attrs["encoding-type"] = "dict"
        group.attrs["encoding-version"] = "0.1.0"


if __name__ == "__main__":
    for path in sys.argv[1:]:
        mark(path)
        print(f"{path}: marked log1p")
