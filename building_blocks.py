import pickle
import numpy as np
import pandas as pd
from sage.all import *
from tops import lstar, normal_cone_lstar, dual_top_and_fiber, vb_1d_faces_and_dual
from lattices import pic_tor_lattice, pic_lattice, N_lattice, compute_rankN, compute_rankK


def h11_building_block(top, dual_top):
    """ 
    **Description:**
    Computes h^{1,1} of the building block.
    
    **Arguments:**
    - top: SageMath polyhedron object for the top
    - dual_top: SageMath polyhedron object for the dual top
    
    **Returns:**
    - Integer value for h11 Hodge number of the building block.
    """ 
    h = -4

    h += len(dual_top.faces(3))

    for theta in dual_top.faces(2):
        h += normal_cone_lstar(theta, dual_top, top)

    for theta in dual_top.faces(1):
        h += (lstar(theta) + 1) * normal_cone_lstar(theta, dual_top, top)

    return h

def h12_building_block(top, dual_top, dual_fiber):
    """ 
    **Description:**
    Computes h^{1,2} of the building block.
    
    **Arguments:**
    - top: SageMath polyhedron object for the top
    - dual_top: SageMath polyhedron object for the dual top
    - dual_fiber: SageMath polyhedron object for the dual fiber
    
    **Returns:**
    - Integer value for h12 Hodge number of the building block.
    """ 
    h = len(dual_top.integral_points()) - len(dual_fiber.integral_points())

    for theta in dual_top.faces(2):
        h += lstar(theta) * normal_cone_lstar(theta, dual_top, top)

    for theta in dual_top.faces(3):
        h -= lstar(theta)

    return h


def build_block_data(top, fiber):
    """
    **Description:**
    Computes the data associated to the building block from the given top and fiber.

    **Arguments:**
    - top: SageMath polyhedron object for the top
    - fiber: SageMath polyhedron object for the fiber

    **Returns:**
    Dictionary with the following keys and values:
        - Top polyhedron vertices list 
        - Dual top polyhedron vertices list
        - Fiber polyhedron vertices list
        - Dual fiber polyhedron vertices list
        - Intersection form matrix of the Picard toric lattice
        - Intersection form matrix of the full Picard lattice
        - Intersection form matrix of the N lattice
        - Integer h11 of the building block
        - Integer h12 of the building block
        - Integer rank of the K lattice
    """
    # build the ambient polytope 
    poly = Polyhedron([[0,0,0,-1]]+[[int(j) for j in vert] for vert in top.vertices()])
    
    # compute the dual top and dual fiber polyhedrons
    dual_top, dual_fiber = dual_top_and_fiber(top)

    # get the list of vertically embedded 1d faces of the fiber and the dual 1d faces in the dual fiber
    vb_1d_faces, dual_non_vb_1d_faces = vb_1d_faces_and_dual(top, dual_top, fiber, dual_fiber)

    # compute the picard toric lattice and the full picard lattice
    pic_tor_lat = np.array(pic_tor_lattice(fiber, dual_fiber))
    pic_lat = np.array(pic_lattice(fiber, dual_fiber))

    # compute the N lattice
    N_lat = np.array(N_lattice(fiber, dual_fiber, vb_1d_faces))
    rank_N = compute_rankN(fiber, dual_fiber, vb_1d_faces, dual_non_vb_1d_faces)

    # compute the hodge numbers of the building blocks
    h11 = h11_building_block(top, dual_top)
    h12 = h12_building_block(poly, dual_top, dual_fiber)

    # compute the rank of the K lattice
    rank_K = compute_rankK(h11, rank_N)

    # compute the vertex matrices
    fiber_vertices = [[int(j) for j in vert] for vert in fiber.vertices()]
    dual_fiber_vertices = [[int(j) for j in vert] for vert in dual_fiber.vertices()]
    top_vertices = [[int(j) for j in vert] for vert in top.vertices()]
    dual_top_vertices = [[int(j) for j in vert] for vert in dual_top.vertices()]

    return {
        "top vertices": top_vertices,
        "dual top vertices": dual_top_vertices,
        "fiber vertices": fiber_vertices,
        "dual fiber vertices": dual_fiber_vertices,
        "picard toric lattice": pic_tor_lat,
        "picard lattice": pic_lat,
        "N lattice": N_lat,
        "h11": int(h11),
        "h12": int(h12),
        "rank K": int(rank_K)
    }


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
        df["fiber_index"] = k
        df["top_index"] = range(len(df))
        tops_dfs.append(df)

    return pd.concat(tops_dfs, ignore_index=True)
