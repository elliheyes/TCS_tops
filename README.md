# Twisted connected sum G2 manifolds from projecting tops

> **Classification of projecting tops with applications for $G_2$ manifolds**<br>
> Andreas P. Braun, Elli Heyes, Magdalena Larfors<br>
> [arXiv:XXXX.XXXXX](https://arxiv.org/abs/XXXX.XXXXX) <!-- TODO: add the arXiv identifier once it is assigned -->

This repository classifies four-dimensional projecting tops and computes the topological and lattice data of the K3-fibred building blocks they define. It then searches for pairs of building blocks that can be glued into compact $G_2$ manifolds by the twisted connected sum (TCS) construction.

## Contents

- [Motivation](#motivation)
- [Overview](#overview)
- [Features](#features)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Running the pipeline](#running-the-pipeline)
- [Data](#data)
- [Citation](#citation)

## Motivation

The TCS construction builds a compact $G_2$ manifold from a pair of asymptotically cylindrical Calabi–Yau threefolds. Each comes from a K3-fibred *building block* $Z$, and the pair must be matched through the K3 lattice. Projecting tops can be used to construct such building blocks. This project classifies the projecting tops over the toric semi-Fano threefolds and finds over 500 million perpendicular matching pairs.

## Overview

The code follows the paper in four steps:

1. **Classify projecting tops** (Section 3.2, Algorithm 1). Start from the 899 three-dimensional reflexive polytopes $\Delta_F^\circ$ in the Kreuzer–Skarke list that have no lattice points interior to facets. These are the polytopes of toric semi-Fano threefolds $Y$. Over each one, find every inequivalent projecting top $\Diamond^\circ$.
2. **Compute building block data** (Section 3.1). For each dual pair $(\Diamond, \Diamond^\circ)$, compute the Hodge numbers $h^{1,1}$ and $h^{1,2}$ of the building block $Z$ (Theorem 3.8). Also compute the Gram matrix of the polarising lattice $N$ (Theorem 3.9) and $\mathrm{rk}\,K = h^{1,1} - \mathrm{rk}\,N - 1$ (Proposition 2.8).
3. **Embed $N$ in the K3 lattice** (Appendix B). For each distinct $N$, compute one primitive embedding $N \hookrightarrow \Lambda = E_8(-1)^{\oplus 2} \oplus U^{\oplus 3}$ and the orthogonal complement $T = N^\perp$. Both are written in a single fixed basis of $\Lambda$.
4. **Find matching pairs** (Sections 4 and 5). Keep the building blocks with $N = \mathrm{Pic}(Y)$, which are $(N, \mathrm{Amp})$-generic (Proposition 4.12). Search them for perpendicular, orthogonal and candidate skew matchings, and compute the Betti numbers $b_2$ and $b_3$ of the resulting $G_2$ manifolds.

Over all 899 fibre polytopes the paper reports:

| | Count |
|---|---:|
| Inequivalent projecting tops | 207,765 |
| Building blocks with $N = \mathrm{Pic}(Y)$ | 119,705 |
| Pairs of such building blocks (self-pairs included) | 7,164,703,365 |
| Perpendicular matching pairs | 580,058,984 |
| Distinct $(b_2, b_3)$ from perpendicular pairs | 3,155 |

This repository ships the data for the first 25 fibre polytopes only (see [Data](#data)), so running it reproduces smaller numbers. 

## Features

- **Top classification:** maximal tops and corresponding inequivalent sub-tops.
- **Building block invariants:** $h^{1,1}$ and $h^{1,2}$, the Gram matrix of $N$, and the toric and full Picard lattices of the K3 fibre.
- **K3 lattice embeddings:** primitive embeddings $N \hookrightarrow \Lambda$.
- **Matching checks:** the rank criterion for perpendicular gluing, the orthogonal and perpendicular classification of two embeddings, necessary conditions for skew matching.  
- **Topology:** Betti numbers $b_2$ and $b_3$ of the TCS manifold.

## Repository structure

```
TCS_tops/
├── src/                         the Python modules, installed as top-level modules
│   ├── tops.py                  polytopes and the top classification (Section 3.2)
│   ├── lattices.py              N, the Picard lattices and the K3 lattice (Theorem 3.9)
│   ├── blocks.py                Hodge numbers and per-top data (Theorem 3.8)
│   ├── topology.py              Betti numbers of the G2 manifold
│   ├── matching.py              orthogonal, perpendicular and skew matching checks
│   └── julia/
│       ├── embeddings.jl        primitive embeddings with OSCAR (Appendix B)
│       ├── Project.toml         Julia environment (OSCAR 1.5.1, JSON3 1.14.3)
│       └── Manifest.toml
├── notebooks/                   the pipeline, one notebook per step
├── examples/Example Top.ipynb   a worked example 
├── scripts/                     command-line versions of the four generating notebooks
├── data/                        fibre polytopes, and generated data for fibres 0–24
├── results/matching/            matching results for fibres 0–24
├── tests/                       pytest suite
├── docs/                        documentation
├── environment.yml              conda environment (Python 3.12, SageMath 10.7)
└── pyproject.toml               package metadata
```

## Installation

The Python code needs [SageMath](https://www.sagemath.org), which cannot be installed with pip. Install it with conda from conda-forge, then install this repository into the same environment:

```bash
git clone https://github.com/elliheyes/TCS_tops.git
cd TCS_tops
conda env create -f environment.yml    # Python 3.12, SageMath 10.7, numpy, pandas, matplotlib, ipykernel
conda activate tcs-tops
pip install -e .
python -m ipykernel install --user --name tcs-tops --display-name "tcs-tops (Sage)"
```

Install into the conda environment itself, not into a virtualenv layered over it: Sage locates GAP from the interpreter's prefix, and the top classification fails in such a virtualenv.

The embedding step (step 3) also needs [Julia](https://julialang.org) 1.12 with OSCAR. For the command-line script:

```bash
julia --project=src/julia -e 'using Pkg; Pkg.instantiate()'
```

For the Julia notebook, add the same packages and IJulia to the default Julia environment (details in [docs/installation.md](docs/installation.md)).

### Requirements

| Software | Tested version | Needed for |
|---|---|---|
| Python | 3.12.12 | everything |
| SageMath (conda-forge `sage`) | 10.7 | steps 1, 2 and 4, and to read the `.pkl` data files |
| NumPy / pandas | 2.3.4 / 2.3.3 | everything (NumPy 2 is required to unpickle the data) |
| pplpy | 0.8.9 (installed with Sage) | the Kähler cone linear programs in `matching.py` |
| matplotlib | 3.10.7 | the plots in `finding_matching_pairs.ipynb` |
| Julia | 1.12 | step 3 |
| OSCAR / JSON3 | 1.5.1 / 1.14.3 | step 3 |

## Running the pipeline

Each step can be run as a notebook in `notebooks/` or as a script in `scripts/`. The scripts loop over fibre indices exactly as the notebooks do, and are convenient for batch jobs. Run them from the repository root:

| Step | Notebook | Script | Writes |
|---|---|---|---|
| 1 | `generating_tops.ipynb` | `python scripts/generate_tops.py` | `data/Tops/` |
| 2 | `generating_blocks.ipynb` | `python scripts/generate_blocks.py` | `data/Building Blocks/`, `data/Unique N Lattices/` |
| 3 | `generating_embeddings.ipynb` (Julia) | `julia --project=src/julia scripts/generate_embeddings.jl` | `data/Unique Lattice Embeddings/` |
| 4 | `generating_combined_data.ipynb` | `python scripts/generate_combined_data.py` | `data/All Data/` |
| 5 | `finding_matching_pairs.ipynb` | — | `results/matching/`, figures in `notebooks/` |

## Data

`data/` contains the full list of 899 fibre polytopes which contain no interior points to facets. For the first 25 of them (fibre indices 0–24) it also contains all the data the pipeline produces: 1,545 tops, of which 1,332 have $N = \mathrm{Pic}(Y)$. This subset is small enough to run the whole pipeline on a laptop, and the notebooks are set up to use it. `results/matching/` holds the output of the matching notebook for the same subset.

The complete dataset for all 899 fibre polytopes, including the full lists of matching pairs, is on [HuggingFace](https://huggingface.co/TCSG2tops).

The main file is `data/All Data/data_fiber_index_{i}.pkl`: one row per building block, with the polytopes, the Gram matrix of $N$, the embedding matrices $B_N$ and $B_T$, $\mathrm{rk}\,K$, $h^{1,1}$ and $h^{1,2}$. The pickles contain Sage objects, so run `import sage.all` (or `from sage.all import *`) before you load them. [docs/data.md](docs/data.md) describes every file and column.

## Citation

If you use this code or data, please cite the paper:

```bibtex
@article{BraunHeyesLarfors,
  author        = {Braun, Andreas P. and Heyes, Elli and Larfors, Magdalena},
  title         = {Classification of projecting tops with applications for {$G_2$} manifolds},
  year          = {XXXX},
  eprint        = {XXXX.XXXXX},
  archivePrefix = {arXiv}
}
```

GitHub's "Cite this repository" button reads [CITATION.cff](CITATION.cff).
