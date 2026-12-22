# TCS_tops

Code and data for the paper

> **Classification of projecting tops with applications for $G_2$ manifolds**<br>
> Andreas P. Braun, Elli Heyes, Magdalena Larfors<br>
> [arXiv:XXXX.XXXXX](https://arxiv.org/abs/XXXX.XXXXX)

This repository classifies four-dimensional projecting tops and computes the topological and lattice data of the K3-fibred building blocks they define. It then searches for pairs of building blocks that can be glued into compact $G_2$ manifolds by the twisted connected sum (TCS) construction.

## Overview

The code follows the paper in four steps:

1. **Classify projecting tops** (Section 3.2, Algorithm 1). Start from the 899 three-dimensional reflexive polytopes $\Delta_F^\circ$ in the Kreuzer–Skarke list that have no lattice points interior to facets. These are the polytopes of toric semi-Fano threefolds $Y$. Over each one, find every inequivalent projecting top $\Diamond^\circ$.
2. **Compute building block data** (Section 3.1). For each dual pair $(\Diamond, \Diamond^\circ)$, compute the Hodge numbers $h^{1,1}$ and $h^{1,2}$ of the building block $Z$ (Theorem 3.8). Also compute the Gram matrix of the polarising lattice $N$ (Theorem 3.9) and $\mathrm{rk}\,K = h^{1,1} - \mathrm{rk}\,N - 1$ (Proposition 2.8).
3. **Embed $N$ in the K3 lattice** (Appendix B). For each distinct $N$, compute one primitive embedding $N \hookrightarrow \Lambda = E_8(-1)^{\oplus 2} \oplus U^{\oplus 3}$ and the orthogonal complement $T = N^\perp$. Both are written in a single fixed basis of $\Lambda$.
4. **Find matching pairs** (Sections 4 and 5). Keep the building blocks with $N = \mathrm{Pic}(Y)$, which are $(N, \mathrm{Amp})$-generic (Proposition 4.12). Search them for perpendicular, orthogonal and candidate skew matchings, and compute the Betti numbers $b_2$ and $b_3$ of the resulting $G_2$ manifolds.

Over all 899 fibre polytopes this gives:

| | Count |
|---|---:|
| Inequivalent projecting tops | 207,765 |
| Building blocks with $N = \mathrm{Pic}(Y)$ | 119,705 |
| Pairs of such building blocks (self-pairs included) | 7,164,703,365 |
| Perpendicular matching pairs | 580,058,984 |
| Distinct $(b_2, b_3)$ from perpendicular pairs | 3,155 |

Table 1 of the paper breaks these numbers down further.

## Data

### What is in this repository

`Data/` contains the full list of 899 fibre polytopes. For the first 25 of them (fibre indices 0–24) it also contains all the data the pipeline produces: 1,545 tops, of which 1,332 have $N = \mathrm{Pic}(Y)$. This subset is small enough to run the whole pipeline on a laptop, and the notebooks are set up to use it.

The complete dataset for all 899 fibre polytopes, including the full lists of matching pairs, is on [HuggingFace](TODO).

| Path | Contents | Produced by |
|---|---|---|
| `Data/fibre_polys.pkl` | The 899 fibre polytopes $\Delta_F^\circ$ as Sage `Polyhedron` objects, with their `fiber index` (0–898) | input |
| `Data/Tops/tops_{i}.pkl` | The inequivalent projecting tops $\Diamond^\circ$ over fibre `i`, as Sage `Polyhedron` objects | `generating_tops.ipynb` |
| `Data/Building Blocks/block_data_fiber_index_{i}.pkl` | Building block data for the tops over fibre `i` | `generating_blocks.ipynb` |
| `Data/Unique N Lattices/unique_N_lattices_{i}.json` | The distinct Gram matrices of $N$ that occur over fibre `i` | `generating_blocks.ipynb` |
| `Data/Unique Lattice Embeddings/unique_N_lattice_embeddings_{i}.json` | One primitive embedding of each of those lattices: basis rows of $N$ (`BN_rows`) and of $T$ (`BT_rows`) in $\Lambda$ | `generating_embeddings.ipynb` |
| `Data/All Data/data_fiber_index_{i}.pkl` | The combined table described below. **Start here.** | `generating_combined_data.ipynb` |
| `Data/Matching/perpendicular_existence_pairs.pkl` | Pairs with $\mathrm{rk}\,N_+ + \mathrm{rk}\,N_- \le 11$, for which perpendicular embeddings exist (equation (31)) | `finding_matching_pairs.ipynb` |
| `Data/Matching/perpendicular_embedding_pairs.pkl` | Pairs whose recorded embeddings are perpendicular | `finding_matching_pairs.ipynb` |
| `Data/Matching/candidate_matches_1000_pairs.pkl` | Results of the skew-matching checks on 1,000 randomly sampled pairs | `finding_matching_pairs.ipynb` |

A building block is identified by the pair (`fiber index`, `top index`), where `top index` is its row number in that fibre's file. Each of the two pair files has four `int16` columns: `fiber index plus`, `top index plus`, `fiber index minus` and `top index minus`. Self-pairs are included, and each unordered pair appears once.

### The combined table

Each `Data/All Data/data_fiber_index_{i}.pkl` is a pandas DataFrame with one row per building block. In the notation of Section 5 of the paper, a row holds $\{\Diamond^\circ, \Diamond, \Delta_F^\circ, \Delta_F, I_N, \mathrm{rk}\,K, h^{1,1}, h^{1,2}, B_N, B_T\}$.

| Column | Meaning |
|---|---|
| `fiber index`, `top index` | Identify the building block (see above) |
| `top vertices in 4d` | Vertices of the top $\Diamond^\circ$ in the toric lattice $\mathbf{N}$. The fibre is at height 0 and the top at heights $\ge 0$ |
| `dual top vertices in 4d` | Vertices of the dual top $\Diamond$ in the toric lattice $\mathbf{M}$, at heights $\le 0$ |
| `fiber vertices in 3d`, `fiber vertices in 4d` | Vertices of the fibre polytope $\Delta_F^\circ$, without and with the height coordinate 0 |
| `dual fiber vertices in 3d`, `dual fiber vertices in 4d` | Vertices of the dual fibre polytope $\Delta_F$ |
| `top # vertices`, `top # lattice points`, and the same for `dual top`, `fiber`, `dual fiber` | Number of vertices and of lattice points of each of the four polytopes |
| `N lattice` | Gram matrix $I_N$ of the polarising lattice $N$ (Theorem 3.9) |
| `picard toric lattice` | Gram matrix of the image of $\mathrm{Pic}(Y)$ in the K3 fibre, where $Y$ is the toric semi-Fano threefold of $\Delta_F^\circ$. A block has $N = \mathrm{Pic}(Y)$ exactly when this equals `N lattice` |
| `picard lattice` | Gram matrix of the lattice spanned by every irreducible component of the toric divisors restricted to the K3 fibre |
| `unique N lattice index` | 1-based position of `N lattice` in `unique_N_lattices_{i}.json`. Blocks over the same fibre with the same $N$ share one embedding |
| `N lattice embedding` | $B_N$: a $\mathrm{rk}\,N \times 22$ Sage matrix whose rows are a basis of $N \subset \Lambda$ |
| `T lattice embedding` | $B_T$: a $(22 - \mathrm{rk}\,N) \times 22$ Sage matrix whose rows are a basis of $T = N^\perp \subset \Lambda$ |
| `rank N`, `rank K` | $\mathrm{rk}\,N$ and $\mathrm{rk}\,K$ |
| `h11`, `h12` | $h^{1,1}(Z)$ and $h^{1,2}(Z)$ |

The embedding matrices have integer entries, stored over $\mathbb{Q}$. Their 22 columns refer to the fixed basis of $\Lambda$ whose Gram matrix is `lattices.K3_GRAM`: two copies of $E_8(-1)$, then three copies of $U = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}$. Every block uses this same basis, so intersections such as $N_+ \cap T_-$ can be computed directly from the matrices.

The pickles contain Sage objects, so SageMath must be installed to read them.

## Repository contents

### Modules

| File | Contents | In the paper |
|---|---|---|
| `tops.py` | Polytope routines: dual tops and fibres, the projecting test, F-minimal and F-maximal tops, the scan over sub-tops, fibre automorphisms and equivalence of tops, and lattice-point counts on faces and normal cones. `all_unique_tops_over` runs all of Algorithm 1 for one fibre polytope | Section 3.2, Proposition 3.15, Theorem 3.17, Definition 3.18 |
| `blocks.py` | Hodge numbers of the building block (`h11_building_block`, `h12_building_block`), the data for each top (`build_block_data`, `all_block_data`), and merging with the embeddings (`combine_data`) | Theorem 3.8, Proposition 2.8 |
| `lattices.py` | Gram matrices of $N$ (`N_lattice`) and of the toric and full Picard lattices of the K3 fibre, the K3 Gram matrix `K3_GRAM`, and sublattice intersections and signatures | Theorem 3.9, Corollary 3.10 |
| `embeddings.jl` | Julia/OSCAR code that computes a primitive embedding $N \hookrightarrow \Lambda$ and moves it into the fixed copy of $\Lambda$ (`transport_embedding_to_standard_k3`). It handles both the $E_8(-1)^{\oplus 2}$ and the $D_{16}^+(-1)$ case | Appendix B |
| `topology.py` | Betti numbers $b_2$ and $b_3$ of the TCS manifold (`compute_betti_numbers`) | Equations (10) and (52) |
| `matching.py` | Classification of a pair of embeddings as orthogonal, perpendicular or neither; the exact search for $(-2)$-classes; restricted Kähler cones and the Kähler cone condition, solved as an exact linear program; and the staged necessary conditions for skew matching (`candidate_match`) | Definition 4.8, Propositions 4.9, 4.15 and 4.16, Appendix C |

### Notebooks

| Notebook | Purpose |
|---|---|
| `Example Top.ipynb` | Works through the example of Appendix A by hand: the dual top and fibre, the ambient toric variety and the hypersurface equation, $h^{1,1} = 8$, $h^{1,2} = 13$, and the Gram matrix of $N$ from equation (57), with the basis in a different order. This is the best place to start reading the code |
| `generating_tops.ipynb` | Step 1: classifies the tops over a range of fibre indices |
| `generating_blocks.ipynb` | Step 2: computes the building block data |
| `generating_embeddings.ipynb` | Step 3 (Julia kernel): computes the primitive embeddings |
| `generating_combined_data.ipynb` | Merges the output of steps 2 and 3 into `Data/All Data/` |
| `finding_matching_pairs.ipynb` | Step 4: the perpendicular existence check, the orthogonal and perpendicular classification of the recorded embeddings, the extra checks for orthogonal non-perpendicular pairs, the skew-matching checks on a random sample, and the Betti number plots |

## Installation

The Python code needs SageMath; it was developed with SageMath 10.6 and Python 3.12. Sage provides NumPy, pandas and pplpy, and the plots also need matplotlib. One way to install everything is from conda-forge:

```bash
conda create -n sage -c conda-forge sage python=3.12 matplotlib ipykernel
conda activate sage
python -m ipykernel install --user --name sage --display-name sage
```

The modules are plain Python files that run `from sage.all import *`. Run the notebooks with a Python kernel in which Sage can be imported, such as the `sage` kernel registered above. Start Jupyter from the repository root so that `import tops`, `import matching` and so on find the modules.

The embedding step needs Julia (developed with Julia 1.12 and OSCAR 1.5) with the OSCAR and JSON3 packages, plus IJulia to run the notebook:

```julia
using Pkg
Pkg.add(["Oscar", "JSON3", "IJulia"])
```

## Quick start

Run this from the repository root, in Python with Sage installed:

```python
import numpy as np
import pandas as pd
from sage.all import *

from topology import compute_betti_numbers
from matching import classify_orthogonal_embeddings, candidate_match

# load every building block in the repository
blocks = pd.concat(
    [pd.read_pickle(f"Data/All Data/data_fiber_index_{i}.pkl") for i in range(25)],
    ignore_index=True,
)

# keep the blocks with N = Pic(Y), which the matching results apply to
generic = blocks[[np.array_equal(N, P) for N, P in zip(blocks["N lattice"], blocks["picard toric lattice"])]]
print(len(blocks), len(generic))  # 1545 1332

plus, minus = generic.iloc[0], generic.iloc[5]

# Betti numbers of the G2 manifold from perpendicular gluing (equation (52))
compute_betti_numbers(plus, minus, perpendicular=True)  # {'b2': 5, 'b3': 82}

# how the two recorded embeddings sit relative to each other
def embedding(block):
    return {"N": matrix(QQ, block["N lattice embedding"]), "T": matrix(QQ, block["T lattice embedding"])}

classify_orthogonal_embeddings(embedding(plus), embedding(minus))  # ('orthogonal_nonperpendicular', 1)

# necessary conditions for a matching with the recorded embeddings (Propositions 4.15 and 4.16)
candidate_match(plus, minus, timeout=60)["status"]  # 'fail'
```

Perpendicular gluing is always possible when $\mathrm{rk}\,N_+ + \mathrm{rk}\,N_- \le 11$. With `perpendicular=False`, `compute_betti_numbers` applies equation (10) to the recorded embeddings instead. It does not check that those embeddings give a matching.

## Reproducing the paper

Run the notebooks in this order:

```
Data/fibre_polys.pkl
 └─ generating_tops.ipynb                 → Data/Tops/
     └─ generating_blocks.ipynb           → Data/Building Blocks/, Data/Unique N Lattices/
         └─ generating_embeddings.ipynb   → Data/Unique Lattice Embeddings/
             └─ generating_combined_data.ipynb  → Data/All Data/
                 └─ finding_matching_pairs.ipynb  → Data/Matching/ and figures
```

Each generating notebook loops over a range of fibre indices, which is set to 0–24 for the data shipped here. To rebuild the full dataset, extend the range to 0–898: `range(0, 899)` in the Python notebooks and `0:898` in the Julia notebook. `finding_matching_pairs.ipynb` loads `range(25)` files and needs the same change.

Some practical points:

- Top classification and building block computation run in parallel over CPU cores with `ProcessPoolExecutor`; `workers=None` uses all of them. The larger fibre polytopes are expensive, and the full classification in the paper was run on a computing cluster.
- `finding_matching_pairs.ipynb` samples 1,000 pairs for the skew-matching checks (`SAMPLE_MATCH_PAIRS`), whereas the paper used 10,000. Each $(-2)$-class search, Kähler cone construction and linear program is limited to `KAHLER_TIMEOUT_SECONDS` (60 s). A calculation that times out is reported as unresolved, not as a failure.
- On the shipped subset the notebooks reproduce the numbers printed in them, for example 887,778 pairs in total and 45,623 pairs with perpendicular recorded embeddings. They do not reproduce the numbers in the paper, which come from the full dataset.

## Scope and limitations

The paper discusses these in detail. In brief:

- **One resolution per top.** Hodge numbers and $N$ are computed combinatorially. Where an explicit ambient toric fourfold is needed (for the Kähler cones), the normal fan of $\Diamond$ is refined using all lattice points of $\Diamond^\circ$ as rays, which gives one resolution. Other triangulations may give further building blocks.
- **One embedding per lattice.** Each $N$ has a single recorded primitive embedding, the first one OSCAR returns. The orthogonal, perpendicular and skew checks depend on the relative position of $N_\pm$ in $\Lambda$, so they are only tested for this one configuration, and the search is not exhaustive.
- **Genericity.** Proposition 4.12 proves $(N, \mathrm{Amp})$-genericity only when $N = \mathrm{Pic}(Y)$, so the matching searches use only those 119,705 building blocks. Extending them to all tops relies on Conjecture 4.13.
- **Skew matching.** `candidate_match` tests necessary conditions only (Propositions 4.15 and 4.16). Passing them does not prove that a matching exists: that also needs $(\Gamma_\pm, \mathrm{Amp})$-genericity, which the paper does not establish.

## Citation

If you use this code or data, please cite:

```bibtex
@article{BraunHeyesLarfors,
  author        = {Braun, Andreas P. and Heyes, Elli and Larfors, Magdalena},
  title         = {Classification of projecting tops with applications for {$G_2$} manifolds},
  year          = {2026},
  eprint        = {XXXX.XXXXX},
  archivePrefix = {arXiv}
}
```

## Acknowledgements

The fibre polytopes come from the Kreuzer–Skarke classification of three-dimensional reflexive polytopes. The primitive embeddings are computed with OSCAR's `primitive_embeddings`, written by Müller and Brandhorst.
