from sage.all import *
from lattices import intersection_lattice_basis

def compute_betti_numbers(top_data_1, top_data_2, perpendicular=False):
    """
    **Description:**
    Computes the Betti numbers of the TCS 7-manifold
    
    **Arguments:**
    - top_data_1: Dictionary containing data for the first building block
    - top_data_2: Dictionary containing data for the second building block
    - perpendicular: Boolean indicating if the lattices can be embedded perpendicularly

    **Returns:**
    - Dictionary containing the computed Betti numbers
    """ 
    h12_1 = top_data_1["h12"]
    h12_2 = top_data_2["h12"]

    rank_K1 = top_data_1["rank K"]
    rank_K2 = top_data_2["rank K"]

    rank_N1 = top_data_1["rank N"]
    rank_N2 = top_data_2["rank N"]

    if perpendicular:
        rank_N1N2 = 0
        rank_N1T2 = rank_N1
        rank_N2T1 = rank_N2
    else:
        N1 = matrix(QQ, [[QQ(x) for x in row] for row in top_data_1["N lattice embedding"]])
        T1 = matrix(QQ, [[QQ(x) for x in row] for row in top_data_1["T lattice embedding"]])
        N2 = matrix(QQ, [[QQ(x) for x in row] for row in top_data_2["N lattice embedding"]])
        T2 = matrix(QQ, [[QQ(x) for x in row] for row in top_data_2["T lattice embedding"]])

        N1N2 = intersection_lattice_basis(N1, N2)
        N1T2 = intersection_lattice_basis(N1, T2)
        N2T1 = intersection_lattice_basis(N2, T1)

        rank_N1N2 = N1N2.nrows()
        rank_N1T2 = N1T2.nrows()
        rank_N2T1 = N2T1.nrows()

    b2 = rank_N1N2 + rank_K1 + rank_K2
    b3 = rank_N1N2 + rank_N1T2 + rank_N2T1 - rank_N1 - rank_N2 + 2*h12_1 + 2*h12_2 + rank_K1 + rank_K2 + 23

    return {"b2": b2, "b3": b3}
