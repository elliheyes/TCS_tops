"""Step 4: merge the building block data with the lattice embeddings.

Command-line equivalent of notebooks/generating_combined_data.ipynb. For each
fibre index i in [start, end) it runs blocks.combine_data on the files in
<data-dir>/Building Blocks, <data-dir>/Unique N Lattices and
<data-dir>/Unique Lattice Embeddings and writes
<output-dir>/All Data/data_fiber_index_{i}.pkl.

Example, from the repository root:

    python scripts/generate_combined_data.py --start 0 --end 25

By default the output overwrites the files in data/, as the notebook does.
Pass --output-dir to write somewhere else.
"""
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from blocks import combine_data  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", type=int, default=0, help="first fibre index (default 0)")
    parser.add_argument("--end", type=int, default=25, help="last fibre index, exclusive (default 25)")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data",
                        help="directory containing the inputs (default: data/)")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="directory to write All Data/ into (default: --data-dir)")
    args = parser.parse_args(argv)
    output_dir = args.output_dir or args.data_dir

    block_dir = args.data_dir / "Building Blocks"
    embedding_dir = args.data_dir / "Unique Lattice Embeddings"
    lattice_dir = args.data_dir / "Unique N Lattices"
    out_dir = output_dir / "All Data"
    out_dir.mkdir(parents=True, exist_ok=True)

    # same loop body as notebooks/generating_combined_data.ipynb
    for i in range(args.start, args.end):
        print("Fiber index:", i, flush=True)
        data_df = combine_data(i, block_dir, lattice_dir, embedding_dir)
        data_df.to_pickle(out_dir / f"data_fiber_index_{i}.pkl")
        print("# of tops processed:", len(data_df))
        print("", flush=True)


if __name__ == "__main__":
    main()
