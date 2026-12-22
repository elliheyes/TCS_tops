"""Step 2: compute the building block data for the tops over a range of fibre polytopes.

Command-line equivalent of notebooks/generating_blocks.ipynb. For each fibre
index i in [start, end) it reads <data-dir>/Tops/tops_{i}.pkl, runs
blocks.all_block_data and writes

    <output-dir>/Building Blocks/block_data_fiber_index_{i}.pkl
    <output-dir>/Unique N Lattices/unique_N_lattices_{i}.json

Example, from the repository root:

    python scripts/generate_blocks.py --start 0 --end 25

By default the output overwrites the files in data/, as the notebook does.
Pass --output-dir to write somewhere else.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from blocks import all_block_data  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", type=int, default=0, help="first fibre index (default 0)")
    parser.add_argument("--end", type=int, default=25, help="last fibre index, exclusive (default 25)")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data",
                        help="directory containing Tops/ (default: data/)")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="directory to write the outputs into (default: --data-dir)")
    parser.add_argument("--workers", type=int, default=None,
                        help="worker processes (default: all CPUs)")
    args = parser.parse_args(argv)
    output_dir = args.output_dir or args.data_dir

    blocks_dir = output_dir / "Building Blocks"
    lattices_dir = output_dir / "Unique N Lattices"
    blocks_dir.mkdir(parents=True, exist_ok=True)
    lattices_dir.mkdir(parents=True, exist_ok=True)

    # same loop body as notebooks/generating_blocks.ipynb
    for i in range(args.start, args.end):
        print("Fiber index:", i, flush=True)

        with open(args.data_dir / "Tops" / f"tops_{i}.pkl", "rb") as f:
            tops_df = pickle.load(f)

        tops_data_df = all_block_data(tops_df, workers=args.workers)

        with open(blocks_dir / f"block_data_fiber_index_{i}.pkl", "wb") as f:
            pickle.dump(tops_data_df, f)

        N_lattices_unique = []
        for N in tops_data_df["N lattices"]:
            if not any(np.array_equal(N, N_unique) for N_unique in N_lattices_unique):
                N_lattices_unique.append(N)
        N_lattices_unique_serializable = [np.array(M, dtype=int).tolist() for M in N_lattices_unique]

        with open(lattices_dir / f"unique_N_lattices_{i}.json", "w") as f:
            json.dump(N_lattices_unique_serializable, f, indent=2)

        print("# of tops processed:", len(tops_data_df))
        print("", flush=True)


if __name__ == "__main__":
    main()
