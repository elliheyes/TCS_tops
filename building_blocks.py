import json
import pickle
import numpy as np
import pandas as pd
from sage.all import *
from functools import partial
from concurrent.futures import ProcessPoolExecutor
from lattices import pic_tor_lattice, pic_lattice, N_lattice
from tops import lstar, normal_cone_lstar, dual_top_and_fiber, vb_1d_faces_and_dual


def h11_building_block(top, dual_top):
    """ 
    **Description:**
    Computes h^{1,1} of the building block
    
    **Arguments:**
    - top: SageMath polyhedron object for the top
    - dual_top: SageMath polyhedron object for the dual top
    
    **Returns:**
    - Integer h11 value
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
    Computes h^{1,2} of the building block
    
    **Arguments:**
    - top: SageMath polyhedron object for the top
    - dual_top: SageMath polyhedron object for the dual top
    - dual_fiber: SageMath polyhedron object for the dual fiber
    
    **Returns:**
    - Integer h12 value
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
    Computes the data associated to the building block 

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
    poly = Polyhedron([[0,0,0,-1]]+[[int(j) for j in vert] for vert in top.vertices()])
    dual_top, dual_fiber = dual_top_and_fiber(top)

    vb_1d_faces, _ = vb_1d_faces_and_dual(top, dual_top, fiber, dual_fiber)

    pic_tor_lat = np.array(pic_tor_lattice(fiber, dual_fiber))
    pic_lat = np.array(pic_lattice(fiber, dual_fiber))

    N_lat = np.array(N_lattice(fiber, dual_fiber, vb_1d_faces))
    rank_N = len(N_lat)

    h11 = h11_building_block(top, dual_top)
    h12 = h12_building_block(poly, dual_top, dual_fiber)

    rank_K = h11 - rank_N - 1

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
        "rank N": int(rank_N),
        "rank K": int(rank_K)
    }


def all_block_data(tops_df, workers=None):
    """
    **Description:**
    Computes the building block data for all tops in the provided DataFrame.  

    **Arguments:**
    - tops_df: A pandas DataFrame containing the tops data
    - workers: number of worker processes for parallel processing (default: None, which uses all available CPUs)

    **Returns:**
    Pandas DataFrame with the following columns:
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
    fiber = tops_df["fiber polyhedron"][0]
    
    tops, fibers = [], []
    dual_tops, dual_fibers = [], []
    pic_lattices, pic_tor_lattices = [], []
    N_lattices = []
    h11s, h12s = [], []
    rank_Ks = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        worker = partial(build_block_data, fiber=fiber)
        for result in ex.map(worker, list(tops_df["top polyhedron"]), chunksize=100):
            tops.append(result["top vertices"])
            dual_tops.append(result["dual top vertices"])
            fibers.append(result["fiber vertices"])
            dual_fibers.append(result["dual fiber vertices"])
            pic_tor_lattices.append(result["picard toric lattice"])
            pic_lattices.append(result["picard lattice"])
            N_lattices.append(result["N lattice"])
            h11s.append(result["h11"])
            h12s.append(result["h12"])
            rank_Ks.append(result["rank K"])

    tops_data_df = pd.DataFrame({
        "tops": tops,
        "dual tops": dual_tops,
        "fibers": fibers,
        "dual fibers": dual_fibers,
        "h11s": h11s,
        "h12s": h12s,
        "picard toric lattices": pic_tor_lattices,
        "picard lattices": pic_lattices,
        "N lattices": N_lattices,
        "rank Ks": rank_Ks
    })

    return tops_data_df


def combine_data(fiber_index, block_dir, lattice_dir, embedding_dir):
    """
    **Description:**
    Loads the building block data and primitive embeddings data and concatenates them into a single pandas DataFrame.

    **Arguments:**
    - fiber_index: An integer representing the index of the fiber data to load
    - block_dir: A pathlib.Path object representing the directory containing the building block data
    - lattice_dir: A pathlib.Path object representing the directory containing the unique N lattices data
    - embedding_dir: A pathlib.Path object representing the directory containing the unique N lattice embeddings data

    **Returns:**
    - A pandas DataFrame containing the concatenated data
    """

    blocks = pd.read_pickle(block_dir / f"block_data_fiber_index_{fiber_index}.pkl")
    with (lattice_dir / f"unique_N_lattices_{fiber_index}.json").open() as f:
        unique_lattices = json.load(f)
    with (embedding_dir / f"unique_N_lattice_embeddings_{fiber_index}.json").open() as f:
        embeddings = json.load(f)

    local_indices = {tuple(tuple(ZZ(x) for x in row) for row in N): j for j, N in enumerate(unique_lattices, start=1)}
    by_local_index = {}
    for record in embeddings:
        j = record["local_index"]
        by_local_index[j] = record

    # Decode each embedding once, since several tops can share an N lattice.
    decoded = {}
    for j, N in enumerate(unique_lattices, start=1):
        record = by_local_index[j]  
        rank_N = len(N)
        entries_N = [QQ(ZZ(x["num"])) / ZZ(x["den"]) for row in record["BN_rows"] for x in row]
        entries_T = [QQ(ZZ(x["num"])) / ZZ(x["den"]) for row in record["BT_rows"] for x in row]
        decoded[j] = (matrix(QQ,rank_N, 22, entries_N),matrix(QQ, 22-rank_N, 22, entries_T))

    records = []
    for top_index, (_, row) in enumerate(blocks.iterrows()):
        key = tuple(tuple(ZZ(x) for x in row) for row in row["N lattices"])
        j = local_indices[key]

        N_embedding, T_embedding = decoded[j]

        top4 = row["tops"]
        dual_top4 = row["dual tops"]

        fiber3 = row["fibers"]
        fiber4 = [vert + [0] for vert in fiber3]
        dual_fiber4 = row["dual fibers"]
        dual_fiber3 = [vert[:-1] for vert in dual_fiber4]

        fiber4_poly = Polyhedron(fiber4)
        dual_fiber4_poly = Polyhedron(dual_fiber4)

        top4_poly = Polyhedron(top4)
        dual_top4_poly = Polyhedron(dual_top4)

        top_Nv = len(top4_poly.vertices())
        dual_top_Nv = len(dual_top4_poly.vertices())
        fiber_Nv = len(fiber4_poly.vertices())
        dual_fiber_Nv = len(dual_fiber4_poly.vertices())

        top_Np = len(top4_poly.integral_points())
        dual_top_Np = len(dual_top4_poly.integral_points())
        fiber_Np = len(fiber4_poly.integral_points())
        dual_fiber_Np = len(dual_fiber4_poly.integral_points())

        records.append({
            "fiber index": fiber_index,
            "top index": top_index,
            "top vertices in 4d": top4,
            "dual top vertices in 4d": dual_top4,
            "fiber vertices in 4d": fiber4,
            "fiber vertices in 3d": fiber3,
            "dual fiber vertices in 4d": dual_fiber4,
            "dual fiber vertices in 3d": dual_fiber3,
            "top # vertices": top_Nv,
            "dual top # vertices": dual_top_Nv,
            "fiber # vertices": fiber_Nv,
            "dual fiber # vertices": dual_fiber_Nv,
            "top # lattice points": top_Np,
            "dual top # lattice points": dual_top_Np,
            "fiber # lattice points": fiber_Np,
            "dual fiber # lattice points": dual_fiber_Np,
            "picard toric lattice": row["picard toric lattices"],
            "picard lattice": row["picard lattices"],
            "N lattice": row["N lattices"],
            "unique N lattice index": j,
            "N lattice embedding": N_embedding,
            "T lattice embedding": T_embedding,
            "rank K": row["rank Ks"],
            "rank N": len(key),
            "h11": row["h11s"],
            "h12": row["h12s"],
        })
    return pd.DataFrame.from_records(records)
