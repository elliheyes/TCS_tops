from sage.all import *
from Kahler import kahler_condition
from tops import vb_1d_faces_and_dual
from lattices import N_lattice, rows_in_row_basis, intersection_lattice_basis, signature_from_basis


def check_pair(top_data_1, top_data_2):
    """
    **Description:**
    Checks whether a pair of tops satisfy the matching conditions

    **Arguments:**
    - top_data_1: A dictionary containing information about the the first top.
    - top_data_2: A dictionary containing information about the the second top.

    **Returns:**
    - True if the pair satisfy all the matching conditions, or False otherwise
    """

    N1 = matrix(QQ, [[QQ(x) for x in row] for row in top_data_1["N_embedding_basis_in_K3"]])
    T1 = matrix(QQ, [[QQ(x) for x in row] for row in top_data_1["T_embedding_basis_in_K3"]])
    N2 = matrix(QQ, [[QQ(x) for x in row] for row in top_data_2["N_embedding_basis_in_K3"]])
    T2 = matrix(QQ, [[QQ(x) for x in row] for row in top_data_2["T_embedding_basis_in_K3"]])

    N1N2 = intersection_lattice_basis(N1, N2)
    T1T2 = intersection_lattice_basis(T1, T2)
    N1T2 = intersection_lattice_basis(N1, T2)
    N2T1 = intersection_lattice_basis(N2, T1)

    s_N1N2 = signature_from_basis(N1N2)
    s_T1T2 = signature_from_basis(T1T2)
    s_N1T2 = signature_from_basis(N1T2)
    s_N2T1 = signature_from_basis(N2T1)

    lattice_conditions = {
        "neg_def_N1N2": s_N1N2[0] == 0 and s_N1N2[1] == 0,
        "one_pos_T1T2": s_T1T2[0] == 1 and s_T1T2[1] == 0,
        "one_pos_N1T2": s_N1T2[0] == 1 and s_N1T2[1] == 0,
        "one_pos_N2T1": s_N2T1[0] == 1 and s_N2T1[1] == 0,
    }
    if not all(lattice_conditions.values()):
        return False

    C_N1_N1T2 = rows_in_row_basis(N1, N1T2).transpose()
    C_N2_N2T1 = rows_in_row_basis(N2, N2T1).transpose()

    top_1 = Polyhedron(vertices=top_data_1["top_vertices_4d"])
    dual_top_1 = Polyhedron(vertices=top_data_1["dual_top_vertices_4d"])
    fiber_3d_1 = Polyhedron(vertices=top_data_1["fiber_vertices_3d"])
    dual_fiber_3d_1 = Polyhedron(vertices=top_data_1["dual_fiber_vertices_3d"])
    dual_fiber_4d_1 = Polyhedron(vertices=[item+[0] for item in top_data_1["dual_fiber_vertices_3d"]])

    vb_1d_faces_1, _ = vb_1d_faces_and_dual(top_1, dual_top_1, fiber_3d_1, dual_fiber_4d_1)
    _, N_basis_1 = N_lattice(fiber_3d_1, dual_fiber_3d_1, vb_1d_faces_1, return_basis=True)

    kahler1 = kahler_condition(
        top_1,
        dual_top_1,
        N_basis_1,
        C_N1_N1T2
    )
    if not kahler1:
        return False

    top_2 = Polyhedron(vertices=top_data_2["top_vertices_4d"])
    dual_top_2 = Polyhedron(vertices=top_data_2["dual_top_vertices_4d"])
    fiber_3d_2 = Polyhedron(vertices=top_data_2["fiber_vertices_3d"])
    dual_fiber_3d_2 = Polyhedron(vertices=top_data_2["dual_fiber_vertices_3d"])
    dual_fiber_4d_2 = Polyhedron(vertices=[item+[0] for item in top_data_2["dual_fiber_vertices_3d"]])

    vb_1d_faces_2, _ = vb_1d_faces_and_dual(top_2, dual_top_2, fiber_3d_2, dual_fiber_4d_2)
    _, N_basis_2 = N_lattice(fiber_3d_2, dual_fiber_3d_2, vb_1d_faces_2, return_basis=True)

    kahler2 = kahler_condition(
        top_2,
        dual_top_2,
        N_basis_2,
        C_N2_N2T1
    )
    
    return bool(kahler2)

    
