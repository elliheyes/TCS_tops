import os
import json
import pickle
import numpy as np
import pandas as pd
from sage.all import *
from collections import defaultdict
from itertools import combinations as iter_combinations
from itertools import product as iter_product

from Kahler import kahler_condition
from lattices import N_lattice
from tops import vb_1d_faces_and_dual


def load_embeddings(fiber_indices, unique_n_dir, embeddings_dir):
    """
    **Description:**
    Loads the lattice embedding data from JSON files and constructs a list of embeddings along with a lookup dictionary.

    **Arguments:**
    - fiber_indices: A list of integers representing the indices of the fibers data to load.
    - unique_n_dir: The directory path where the unique N lattice JSON files are stored.
    - embeddings_dir: The directory path where the lattice embedding JSON files are stored.

    **Returns:**
    - embeddings: A list of dictionaries, where each dictionary contains information about a lattice embedding
    - unique_lookup: A dictionary mapping (file_index, gram) tuples to embedding indices
    """
    embeddings = []
    unique_lookup = {}

    for k in fiber_indices:
        with open(f"{unique_n_dir}/Nlattices_unique_{k}.json") as f:
            unique_grams = json.load(f)
        with open(f"{embeddings_dir}/N_lattice_embeddings_{k}.json") as f:
            records = json.load(f)

        for rec in records:
            local = int(rec["local_index"])
            gram = unique_grams[local - 1]
            emb_idx = len(embeddings) + 1

            emb = {
                "embedding_index": emb_idx,
                "fiber_index": k,
                "local_index": local,
                "ok": bool(rec.get("ok")),
                "gram": gram,
            }
            if emb["ok"]:
                emb["N"] = matrix(QQ, [[QQ(x["num"]) / QQ(x["den"]) for x in row] for row in rec["BN_rows"]])
                emb["T"] = matrix(QQ, [[QQ(x["num"]) / QQ(x["den"]) for x in row] for row in rec["BT_rows"]])

            embeddings.append(emb)
            unique_lookup[(k, tuple(tuple(int(x) for x in row) for row in gram))] = emb_idx

    return embeddings, unique_lookup


# define the standard K3 lattice: Λ_K3 = E8(-1)^2 ⊕ U^3
negE8 = matrix(
    QQ,
    [
        [-2, 1, 0, 0, 0, 0, 0, 0],
        [1, -2, 1, 0, 0, 0, 0, 0],
        [0, 1, -2, 1, 0, 0, 0, 1],
        [0, 0, 1, -2, 1, 0, 0, 0],
        [0, 0, 0, 1, -2, 1, 0, 0],
        [0, 0, 0, 0, 1, -2, 1, 0],
        [0, 0, 0, 0, 0, 1, -2, 0],
        [0, 0, 1, 0, 0, 0, 0, -2],
    ],
)
U = matrix(QQ, [[0, 1], [1, 0]])
K3_GRAM = block_diagonal_matrix([negE8, negE8, U, U, U])


def basis_intersection(A, B):
    """"
    **Description:**
    Computes the intersection of two matrices A and B given by their basis matrices.

    **Arguments:**
    - A: SageMath matrix over the rational numbers.
    - B: SageMath matrix over the rational numbers.

    **Returns:**
    - A SageMath matrix for the basis matrix of the intersection of A and B.
    """
    V = VectorSpace(QQ, 22)
    SA = V.subspace([vector(QQ, A.row(i)) for i in range(A.nrows())])
    SB = V.subspace([vector(QQ, B.row(i)) for i in range(B.nrows())])
    basis = SA.intersection(SB).basis()
    return matrix(QQ, [list(v) for v in basis]) if basis else matrix(QQ, 0, 22)


def rows_in_row_basis(A, X):
    """
    **Description:**
    Given a matrix A and another matrix X whose which is a subspace of the row space of A,
    finds the coefficients expressing the rows of X as linear combinations of the rows of A.

    **Arguments:**
    - A: SageMath matrix over the rational numbers, whose rows form a basis for a vector space.
    - X: SageMath matrix over the rational numbers, whose rows are to be expressed in terms of the rows of A.

    **Returns:**
    - A SageMath matrix C, where the rows of C give the coefficients for expressing the rows of X in terms of the rows of A.
    """
    if X.nrows() == 0:
        return matrix(QQ, 0, A.nrows())

    piv = list(A.pivots())[: A.nrows()]
    Ap = matrix(QQ, [[A[i, j] for j in piv] for i in range(A.nrows())])
    Xp = matrix(QQ, [[X[i, j] for j in piv] for i in range(X.nrows())])
    C = Xp * Ap.inverse()
    assert C * A == X
    return C


def signature_from_basis(B, tol=1e-8):
    """
    **Description:**
    Computes the signature of a sublattice of K3 defined by the basis matrix.

    **Arguments:**
    - B: SageMath matrix over the rational numbers, representing the basis matrix of a sublattice of K3. 
    - tol: A small positive number used to determine if an eigenvalue is considered zero.

    **Returns:**
    - A tuple (n_pos, n_zero, n_neg) where:
        - n_pos: The number of positive eigenvalues of the Gram matrix of the sublattice.
        - n_zero: The number of eigenvalues that are considered zero.
        - n_neg: The number of negative eigenvalues of the Gram matrix of the sublattice.
    """
    if B.nrows() == 0:
        return (0, 0, 0)

    G = B * K3_GRAM * B.transpose()
    A = np.array([[float(G[i, j]) for j in range(G.ncols())] for i in range(G.nrows())])
    ev = np.linalg.eigvalsh(A)
    return (
        int(np.sum(ev > tol)),
        int(np.sum(abs(ev) <= tol)),
        int(np.sum(ev < -tol)),
    )


def check_embedding_pair(e1, e2):
    """
    **Description:**
    Checks whether a pair of tops satisfy the lattice matching conditions. 

    **Arguments:**
    - e1: A dictionary containing information about the the primitive embeddings of N and T.
    - e2: A dictionary containing information about the the primitive embeddings of N and T.

    **Returns:**
    - A dictionary containing information about the embedding pair and the results of the checks, 
    or None if the pair does not satisfy the conditions.
    """
    if not e1["ok"] or not e2["ok"]:
        return None

    N1, T1, N2, T2 = e1["N"], e1["T"], e2["N"], e2["T"]

    N1N2 = basis_intersection(N1, N2)
    T1T2 = basis_intersection(T1, T2)
    N1T2 = basis_intersection(N1, T2)
    N2T1 = basis_intersection(N2, T1)

    s_N1N2 = signature_from_basis(N1N2)
    s_T1T2 = signature_from_basis(T1T2)
    s_N1T2 = signature_from_basis(N1T2)
    s_N2T1 = signature_from_basis(N2T1)

    conditions = {
        "neg_def_N1N2": s_N1N2[0] == 0 and s_N1N2[1] == 0,
        "one_pos_T1T2": s_T1T2[0] == 1 and s_T1T2[1] == 0,
        "one_pos_N1T2": s_N1T2[0] == 1 and s_N1T2[1] == 0,
        "one_pos_N2T1": s_N2T1[0] == 1 and s_N2T1[1] == 0,
    }
    if not all(conditions.values()):
        return None

    C1 = rows_in_row_basis(N1, N1T2)
    C2 = rows_in_row_basis(N2, N2T1)

    return {
        "embedding_i": e1["embedding_index"],
        "embedding_j": e2["embedding_index"],
        "rank_N1N2": N1N2.nrows(),
        "rank_T1T2": T1T2.nrows(),
        "rank_N1T2": N1T2.nrows(),
        "rank_N2T1": N2T1.nrows(),
        "C1": C1.transpose(),
        "C2": C2.transpose(),
    }


def find_good_embedding_pairs(embeddings, report_every=25):
    """
    **Description:**
    Iterates through all pairs of N and T embeddings and checks which pairs satisfy the 
    lattice matching conditions.

    **Arguments:**
    - embeddings: A list of dictionaries, where each dictionary contains information about a 
    primitive embeddings of N and T.
    - report_every: An integer specifying how often to print progress updates.

    **Returns:**
    - A list of dictionaries, where each dictionary contains information about a pair of embeddings 
    that satisfy the lattice matching conditions.
    """
    good_embedding_pairs = []

    for a, e1 in enumerate(embeddings):
        for b in range(a, len(embeddings)):
            result = check_embedding_pair(e1, embeddings[b])
            if result is not None:
                good_embedding_pairs.append(result)

        if report_every and a % report_every == 0:
            print(a,"/",len(embeddings), end="\r")

    return good_embedding_pairs


def load_tops_dataframe(fiber_indices, tops_dir):
    """
    **Description:**
    Loads the tops data from pickle files and concatenates them into a single pandas DataFrame.

    **Arguments:**
    - fiber_indices: A list of integers representing the indices of the fibers data to load.
    - tops_dir: The directory path where the tops data pickle files are stored.

    **Returns:**
    - A pandas DataFrame containing the concatenated tops data. 
    """
    tops_dfs = []

    for k in fiber_indices:
        with open(f"{tops_dir}/tops_data_fiber_index_{k}.pkl", "rb") as f:
            df = pickle.load(f).copy()
        df["fiber_index_file"] = k
        df["local_top_index"] = range(len(df))
        tops_dfs.append(df)

    return pd.concat(tops_dfs, ignore_index=True)


def build_top_data(tops_df, unique_lookup):
    """
    **Description:**
    Builds the top data from the tops data and creates a mapping from embeddings to tops.

    **Arguments:**
    - tops_df: A pandas DataFrame containing the tops data.
    - unique_lookup: A dictionary mapping fiber indices and basis changes to embedding indices.

    **Returns:**
    - top_data: A list of dictionaries containing information about each top.
    - embedding_to_tops: A dictionary mapping embedding indices to lists of top indices.
    """
    top_data = []
    embedding_to_tops = defaultdict(list)

    for idx in range(len(tops_df)):
        print("Processing top", idx, "of", len(tops_df), end="\r")

        row = tops_df.iloc[idx]
        top = Polyhedron(row["tops"])
        dual_top = Polyhedron(row["dual tops"])
        fiber_3d = Polyhedron([v[:3] for v in row["fibers"]])
        dual_fiber_3d = Polyhedron([v[:3] for v in row["dual fibers"]])
        dual_fiber_4d = Polyhedron([list(v[:3]) + [0] for v in row["dual fibers"]])

        vb_1d_faces, _ = vb_1d_faces_and_dual(top, dual_top, fiber_3d, dual_fiber_4d)
        N_lat, N_basis = N_lattice(fiber_3d, dual_fiber_3d, vb_1d_faces, return_basis=True)

        G = [[int(N_lat[i, j]) for j in range(N_lat.ncols())] for i in range(N_lat.nrows())]
        fiber_index = int(row["fiber_index_file"])
        embedding_index = unique_lookup.get((fiber_index, tuple(tuple(int(x) for x in row) for row in G)))
        embedding_to_tops[embedding_index].append(idx)

        top_data.append(
            {
                "top_index": idx,
                "fiber_index": fiber_index,
                "local_top_index": int(row["local_top_index"]),
                "fiber_3d": fiber_3d,
                "dual_fiber_3d": dual_fiber_3d,
                "N_basis": N_basis,
                "embedding_index": embedding_index,
            }
        )

    return top_data, embedding_to_tops


def cached_kahler(top_data, kahler_cache, top_idx, pair_key, basis_change):
    """
    **Description:**
    Checks the Kahler condition for a given top index and pair key, using a cache to avoid redundant computations.

    **Arguments:**
    - top_data: A list of dictionaries containing information about each top.
    - kahler_cache: A dictionary used to cache the results of Kahler condition checks.
    - top_idx: The index of the top to check.
    - pair_key: A tuple representing the pair of embeddings being checked.
    - basis_change: A matrix representing the change of basis for the Kahler condition

    **Returns:**
    - A boolean indicating whether the Kahler condition is satisfied for the given top and pair key.
    """

    key = (top_idx, pair_key)
    if key not in kahler_cache:
        d = top_data[top_idx]
        kahler_cache[key] = kahler_condition(
            d["fiber_3d"],
            d["dual_fiber_3d"],
            d["N_basis"],
            basis_change,
        )
    return kahler_cache[key]


def find_matching_top_pairs(
    good_embedding_pairs,
    embedding_to_tops,
    top_data,
    output_path=None,
    report_every=50,
):
    kahler_cache = {}
    matching_pairs = []
    kahler_good_embedding_pairs = 0

    # loop over unique embedding pairs that already passed the lattice matching conditions
    for pidx, pair_data in enumerate(good_embedding_pairs):
        # extract the embedding indices for the pair of embeddings being checked
        ei = pair_data["embedding_i"]
        ej = pair_data["embedding_j"]

        # get all tops whose N-lattice embedding corresponds to embedding ei or ej
        tops_i = embedding_to_tops.get(ei, [])
        tops_j = embedding_to_tops.get(ej, [])
        pair_key = (ei, ej)

        # get list of top pairs for the pair of unique embeddings
        top_pairs = iter_combinations(tops_i, 2) if ei == ej else iter_product(tops_i, tops_j)

        candidate_count = 0
        match_count_for_embedding_pair = 0
        for ti, tj in top_pairs:
            candidate_count += 1

            # check the Kähler condition for the tops
            ok1 = cached_kahler(
                top_data,
                kahler_cache,
                ti,
                pair_key,
                pair_data["C1"],
            )
            ok2 = cached_kahler(
                top_data,
                kahler_cache,
                tj,
                pair_key,
                pair_data["C2"],
            )

            if ok1 and ok2:
                match_count_for_embedding_pair += 1
                matching_pairs.append(
                    {
                        "top_i_fiber": top_data[ti]["fiber_index"],
                        "top_i_local": top_data[ti]["local_top_index"],
                        "top_j_fiber": top_data[tj]["fiber_index"],
                        "top_j_local": top_data[tj]["local_top_index"],
                    }
                )

        if match_count_for_embedding_pair > 0:
            kahler_good_embedding_pairs += 1

        if report_every and pidx % report_every == 0:
            processed = pidx + 1
            pct_kahler_good = 100 * kahler_good_embedding_pairs / processed if processed else 0.0

            print(
                pidx,
                "/",
                len(good_embedding_pairs),
                "embedding pairs with Kahler match:",
                f"{kahler_good_embedding_pairs}/{processed} ({pct_kahler_good:.2f}%)",
                "top matches:",
                len(matching_pairs),
            )

    if output_path is not None:
        with open(output_path, "w") as f:
            json.dump(matching_pairs, f, indent=2)

    return matching_pairs


