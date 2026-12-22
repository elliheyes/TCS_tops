"""Step 1: classify the projecting tops over a range of fibre polytopes.

Command-line equivalent of notebooks/generating_tops.ipynb, for batch runs
(for example on a cluster). For each fibre index i in [start, end) it reads
the fibre polytope from <data-dir>/fibre_polys.pkl, runs
tops.all_unique_tops_over and writes <output-dir>/Tops/tops_{i}.pkl.

Example, from the repository root:

    python scripts/generate_tops.py --start 0 --end 25

By default the output overwrites the files in data/, as the notebook does.
Pass --output-dir to write somewhere else.
"""
import argparse
import pickle
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd  # noqa: E402

from tops import all_unique_tops_over  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", type=int, default=0, help="first fibre index (default 0)")
    parser.add_argument("--end", type=int, default=25, help="last fibre index, exclusive (default 25)")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data",
                        help="directory containing fibre_polys.pkl (default: data/)")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="directory to write Tops/ into (default: --data-dir)")
    parser.add_argument("--workers", type=int, default=None,
                        help="worker processes for the sub-top scan (default: all CPUs)")
    args = parser.parse_args(argv)
    output_dir = args.output_dir or args.data_dir

    with open(args.data_dir / "fibre_polys.pkl", "rb") as f:
        fibre_polys = pickle.load(f)

    tops_dir = output_dir / "Tops"
    tops_dir.mkdir(parents=True, exist_ok=True)

    # same loop body as notebooks/generating_tops.ipynb
    for i in range(args.start, args.end):
        print("Fiber index: ", i, flush=True)

        fiber_index = fibre_polys["fiber index"][i]
        fiber = fibre_polys["fiber polyhedron"][i]

        tops_list = all_unique_tops_over(fiber, inner_workers=args.workers)
        print("# tops found: ", len(tops_list))
        print("", flush=True)

        fiber_indices = [fiber_index for j in range(len(tops_list))]
        fibers_list = [fiber for j in range(len(tops_list))]

        df = pd.DataFrame({
            "fiber index": fiber_indices,
            "fiber polyhedron": fibers_list,
            "top polyhedron": tops_list
        })
        df.to_pickle(tops_dir / f"tops_{i}.pkl")


if __name__ == "__main__":
    main()
