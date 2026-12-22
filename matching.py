import numpy as np
import pandas as pd
import multiprocessing as mp

from sage.all import *
from math import isqrt
from itertools import product
from tops import vb_1d_faces_and_dual
from ppl import MIP_Problem, Variable, Linear_Expression
from lattices import K3_GRAM, N_lattice, intersection_lattice_basis, signature_from_basis, \
    rows_in_row_basis


class KahlerGeometryError(ValueError):
    """The Kahler cone geometry or the lattice divisor basis is inconsistent."""


def classify_orthogonal_embeddings(plus, minus):
    """
    **Description:**
    Classifies the orthogonal embeddings of two lattices in the K3 lattice

    **Arguments:**
    - plus: dictionary containing information about the the first top
    - minus: dictionary containing information about the the second top

    **Returns:**
    String indicating the type of orthogonal embedding
    """
    V1 = plus['N'].row_space()
    V2 = minus['N'].row_space()
    W1 = plus['T'].row_space()
    W2 = minus['T'].row_space()
    A1, A2 = V1.intersection(W2), V2.intersection(W1)
    R = V1.intersection(V2)
    r = int(R.dimension())
    orthogonal = (R.intersection(A1).dimension() == 0 and R.intersection(A2).dimension() == 0 
                  and R + A1 == V1 and R + A2 == V2)
    if not orthogonal:
        return 'non_orthogonal', r
    if r == 0:
        return 'orthogonal_perpendicular', r
    return 'orthogonal_nonperpendicular', r


def _run_with_timeout(calculate, timeout, stage):
    """
    **Description:**
    Runs a Sage calculation in a forked process

    **Arguments:**
    - calculate: function to run in a forked process
    - timeout: seconds allowed for calculation; None disables it
    - stage: string describing the calculation stage for error reporting

    **Returns:**
    - Dictionary with status details and any result from the calculation
    """
    def outcome():
        try:
            result = calculate()
            result.setdefault("stage", stage)
            return result
        except Exception as exc:
            return {"status": "error", "stage": stage,
                    "detail": f"{type(exc).__name__}: {exc}"}

    if timeout is None:
        return outcome()
    if timeout <= 0:
        return {"status": "error", "stage": stage, "detail": "ValueError: timeout must be positive or None"}

    def worker(connection):
        try:
            connection.send(outcome())
        finally:
            connection.close()

    ctx = mp.get_context("fork")
    parent, child = ctx.Pipe(duplex=False)
    process = ctx.Process(target=worker, args=(child,))
    try:
        process.start()
        child.close()
        if not parent.poll(timeout):
            return {"status": "timeout", "stage": stage,"detail": f"{stage} exceeded {timeout}s"}
        try:
            return parent.recv()
        except EOFError:
            return {"status": "error", "stage": stage, "detail": "Worker exited without a result"}
    except Exception as exc:
        return {"status": "error", "stage": stage, "detail": f"{type(exc).__name__}: {exc}"}
    finally:
        child.close()
        if process.pid is not None:
            process.join(timeout=0.1)
            if process.is_alive():
                process.terminate()
                process.join()
        parent.close()


def minus_two_class_condition(N_plus, N_minus, *, timeout=60):    
    """
    **Description:**
    Checks that the intersection of the N lattices has no (-2) class, 
    which would obstruct both Kahler conditions

    For H=-Gram(R)>0, a vector of norm 2 satisfies
        x_i^2 <= 2*(H.inverse())[i,i].
    These exact bounds give a finite exhaustive search. LLL only changes the
    integral basis; its unimodularity is checked. No floating-point minimum
    or arbitrary coefficient cutoff is used to declare the lattice root-free.

    **Arguments:**
    - N_plus: matrix of the N lattice embedding for the first building block
    - N_minus: matrix of the N lattice embedding for the second building block
    - timeout: seconds allowed for calculation; None disables it

    **Returns:**
    - Dictionary with status details 
    """
    def calculate():
        A, B = matrix(ZZ, N_plus), matrix(ZZ, N_minus)
        LA, LB = A.row_module(ZZ), B.row_module(ZZ)
       
        basis = LA.intersection(LB).basis_matrix()
        rank = int(basis.nrows())
        if rank == 0:
            return {'status': 'pass', 'detail': 'Zero intersection has no (-2) class'}
        
        H = matrix(ZZ, -(basis * K3_GRAM * basis.transpose()))
        if not all(H[:k, :k].det() > 0 for k in range(1, rank + 1)):
            raise KahlerGeometryError('The (-2) class check requires negative-definite R')
        
        change = matrix(ZZ, H.__pari__().qflllgram())
        basis = change.transpose() * basis
        if abs(change.det()) != 1:
            raise ArithmeticError('Root-search basis change is not unimodular')
        
        H = change.transpose() * H * change
        inverse = H.inverse()
        bounds = [isqrt(int((2 * inverse[i, i]).floor())) for i in range(rank)]
        for coefficients in product(*(range(-bound, bound + 1) for bound in bounds)):
            x = vector(ZZ, coefficients)
            if x * H * x == 2:
                root = x * basis
                if root not in LA or root not in LB or root * K3_GRAM * root != -2:
                    raise ArithmeticError('The (-2) class witness failed verification')
                
                return {'status': 'obstructed', 'detail': 'R contains a (-2) class: both Kahler conditions fail'}
        
        return {'status': 'pass', 'detail': 'R has no (-2) class (exhaustive exact search)'}
    
    return _run_with_timeout(calculate, timeout, '(-2) class check')


def divisor_image_in_N_basis(ray, basis_info):
    """
    **Description:**
    Computes the image of the toric divisor ray restricted to the K3 fiber 
    expressed in the N basis

    **Arguments:**
    - ray: toric divisor ray 
    - basis_info: dictionary describing the N lattice basis 

    **Returns:**
    - Image vector of the toric divisor expressed in the N basis
    """
    B = matrix(QQ, basis_info["toric_divisors_lin_rel"])
    L = matrix(QQ, basis_info["linear_relations"])
    v = vector(QQ, B.ncols())
    key = tuple(ZZ(x) for x in ray)
    for j, item in enumerate(basis_info["rel_pts_mult"]):
        if tuple(ZZ(x) for x in list(item[1]) + [0]) == key:
            v[j] += 1
    if not v:
        return vector(QQ, B.nrows())
    return vector(QQ, rows_in_row_basis(B.stack(L), matrix(QQ, [v]))[0][:B.nrows()])


def build_restriction_matrix(ambient, basis_info):
    """
    **Description:**
    Builds the restriction matrix from the ambient toric divisor classes 
    to N basis coordinates

    **Arguments:**
    - ambient: toric variety 
    - basis_info: dictionary describing the N lattice basis

    **Returns:**
    - matrix for the restriction matrix
    """
    divisors = [ambient.toric_divisor_group().gen(j) for j in range(ambient.fan().nrays())]
    D = matrix(QQ, [list(d.divisor_class()) for d in divisors]).transpose()
    images = matrix(QQ, [divisor_image_in_N_basis(ray, basis_info) for ray in ambient.fan().rays()]).transpose()
    try:
        R = D.transpose().solve_right(images.transpose()).transpose()
    except ValueError as exc:
        raise KahlerGeometryError("Divisor restrictions do not descend to divisor classes") from exc
    if R * D != images:
        raise KahlerGeometryError("Restriction matrix fails R*D = divisor images")
    return R


def family_kahler_cone(top, dual_top, *, timeout=60):
    """
    **Description:**
    Computes the ample cone of the building block family, represented by ambient nef rays

    **Arguments:**
    - top: 4d top polytope
    - dual_top: 4d dual top polytope
    - timeout: seconds allowed for calculation; None disables it

    **Returns:**
    - Dictionary with status details, ambient toric variety and generators of the family ample cone
    """
    def calculate():
        fan = NormalFan(dual_top)
        existing = {tuple(ray) for ray in fan.rays()}
        new_rays = sorted(tuple(p) for p in top.integral_points() if any(p) and tuple(p) not in existing)
        fan = fan.subdivide(new_rays=new_rays, make_simplicial=True)
        if not fan.is_complete() or not fan.is_simplicial():
            raise KahlerGeometryError("Ambient toric fourfold fan is not complete and simplicial")
        ambient = ToricVariety(fan)
        nef = ambient.Kaehler_cone()  
        rho = len(fan.rays()) - 4
        if nef.dim() != rho or nef.lattice_dim() != rho:
            raise KahlerGeometryError("The resolved fan has no full-dimensional ample cone")
        return {"status": "ok", "detail": "Family ample cone in ambient toric variety",
                "ambient": ambient, "generators": matrix(QQ, list(nef.rays())).transpose()}
    return _run_with_timeout(calculate, timeout, "family cone")


def restricted_kahler_cone(block, *, timeout=60):
    """
    **Description:**
    Computes the restriced Kahler cone of the building block family in the N basis

    **Arguments:**
    - block: Dictionary containing the building block data
    - timeout: seconds allowed for calculation; None disables it

    **Returns:**
    - Dictionary with status details and generators of the restricted Kahler cone in N basis
    """
    def calculate():
        top = Polyhedron(vertices=block["top vertices in 4d"])
        dual = Polyhedron(vertices=block["dual top vertices in 4d"])
        fibre = Polyhedron(vertices=block["fiber vertices in 3d"])
        dual_fibre = Polyhedron(vertices=block["dual fiber vertices in 3d"])
        dual_fibre4 = Polyhedron(vertices=[list(v) + [0] for v in block["dual fiber vertices in 3d"]])
        N = matrix(QQ, block["N lattice embedding"])
        
        faces, _ = vb_1d_faces_and_dual(top, dual, fibre, dual_fibre4)
        gram, basis = N_lattice(fibre, dual_fibre, faces, return_basis=True)
        n = gram.nrows()
        if gram != matrix(QQ, block["N lattice"]):
            raise KahlerGeometryError("Reconstructed divisor basis disagrees with saved N")
        
        family = family_kahler_cone(top, dual, timeout=None)
        if family["status"] != "ok":
            return family
        Q = family["generators"]
        R = build_restriction_matrix(family["ambient"], basis)
        if R.nrows() != n or (R * Q).rank() != n:
            raise KahlerGeometryError("The common ample cone is not open in all of N_R")
        
        return {"status": "ok", "detail": "Common family ample cone in N coordinates",
                "Q": Q, "R": R, "rays_N": (R * Q).transpose(), "gram": gram, "N": N}
    
    return _run_with_timeout(calculate, timeout, "cone construction")


def kahler_condition(cone, own, other, *, timeout=60):
    """
    **Description:**
    Checks the intersection of the Kahler cone of the building block family with the 
    intersection lattice W = N_own ∩ T_other 

    **Arguments:**
    - cone: Dictionary containing the restricted Kahler cone data
    - own: Dictionary containing the N and T matrices of the building block
    - other: Dictionary containing the N and T matrices of the other building block
    - timeout: seconds allowed for calculation; None disables it

    **Returns:**
    - Dictionary with status details and witness of the intersection if it exists
    """
    if cone["status"] != "ok":
        return cone
    
    def calculate():
        N, T = matrix(QQ, own["N"]), matrix(QQ, own["T"])
        M, U = matrix(QQ, other["N"]), matrix(QQ, other["T"])

        W = N.row_space().intersection(U.row_space())
        C = rows_in_row_basis(N, W.basis_matrix()).transpose()
        
        Q, R = cone["Q"], cone["R"]
        m, d = int(Q.ncols()), int(C.ncols())
        problem = MIP_Problem(m + d)  
        for j in range(m):
            problem.add_constraint(Variable(j) >= 1)
        
        for row in (R * Q).augment(-C).rows():
            denominator = ZZ(lcm(x.denominator() for x in row))
            expression = Linear_Expression(0)
            for j, x in enumerate(row):
                if x:
                    expression += int(denominator * x) * Variable(j)
            problem.add_constraint(expression == 0)
       
        problem.set_objective_function(Linear_Expression(0))
        answer = problem.solve()["status"]
        
        if answer == "unfeasible":
            return {"status": "infeasible", "detail": "Exact infeasibility for the chosen common family cone"}
        
        if answer != "optimized":
            raise RuntimeError(f"Unexpected PPL status: {answer}")
        
        point = problem.optimizing_point()
        values = vector(QQ, [QQ(point.coefficient(Variable(j))) / QQ(point.divisor()) for j in range(m + d)])
        coefficients, y = values[:m], values[m:]
        ambient = Q * coefficients
        k = R * ambient
        k3 = k * N
        square = k * cone["gram"] * k
        if (not all(x >= 1 for x in coefficients) or k != C * y or square <= 0
                or k3 not in W or k3 * K3_GRAM * M.transpose() != 0 or k3 * K3_GRAM * k3 != square):
            raise KahlerGeometryError("Witness failed verification")
        
        return {"status": "pass", "detail": "Exact ambient ample lift in W",
                "witness": {"nef_coefficients": coefficients, "ambient_class": ambient,
                            "N_class": k, "K3_class": k3, "W_coordinates": y, "square": square}}
    
    return _run_with_timeout(calculate, timeout, "intersection")


def condition_passes(result):
    """
    **Description:**
    Checks the result of a condition calculation and raises exceptions for errors or timeouts

    **Arguments:**
    - result: Dictionary containing the status and details of the condition check

    **Returns:**
    - True if the condition passes, False if it fails, or raises an exception for errors
    """
    status = result["status"]
    detail = f'{result.get("stage", "matching check")}: {result.get("detail", status)}'
    if status == "timeout":
        raise TimeoutError(detail)
    if status == "error":
        raise KahlerGeometryError(detail)
    if status not in ("pass", "obstructed", "infeasible"):
        raise RuntimeError(f"Unexpected matching-check status: {detail}")
    return status == "pass"


#  necessary matching conditions tested by candidate_match, grouped into stages in the order in which they are tested
CANDIDATE_MATCH_STAGES = {
    "1. sign(T), sign(W), sign(W±)": ("one_pos_T", "one_pos_W1", "one_pos_W2", "two_pos_W"),
    "2. R neg. def., r <= c <= min(n±)-1": ("neg_def_R", "rank_C"),
    "3. sign(Γ±)": ("one_pos_Gamma1", "one_pos_Gamma2"),
    "4. Γ neg. def., rank 2c-r, no (-2)-class": ("neg_def_Gamma", "Gamma_rank", "Gamma_minus_two"),
    "5. Kähler cones meet W±": ("kahler_1", "kahler_2"),
}

#  onditions that need a possibly slow root search, Kähler cone or linear program
EXPENSIVE_CONDITIONS = ("Gamma_minus_two", "kahler_1", "kahler_2")


def record_outcome(name, result, conditions, unresolved):
    """
    **Description:**
    Records the outcome of a timed condition check

    **Arguments:**
    - name:: name of the condition
    - result: status dictionary returned by the check
    - conditions: dictionary of condition outcomes, updated with True or False if the check is decided
    - unresolved: dictionary of undecided conditions, updated with the status, the calculation stage
      and the details on a timeout or error
    """
    status = result["status"]
    if status in ("pass", "obstructed", "infeasible"):
        conditions[name] = status == "pass"
    elif status in ("timeout", "error"):
        unresolved[name] = {"status": status, "stage": result.get("stage", name),
                            "detail": result.get("detail", status)}
    else:
        raise RuntimeError(f"Unexpected status {status!r} for condition {name}")


def candidate_match(top_data_1, top_data_2, *, timeout=60):
    """
    **Description:**
    Checks the necessary matching conditions for skew or orthogonal embeddings and records
    which of them fail.

    The inexpensive lattice conditions are evaluated for every pair. The (-2)-class search is only
    run if all of them hold, and the Kähler cone conditions only if, in addition, no (-2)-class was 
    found. 

    **Arguments:**
    - top_data_1: dictionary containing information about the first top
    - top_data_2: dictionary containing information about the second top
    - timeout: seconds allowed for calculation; None disables it

    **Returns:**
    - Dictionary with status details
    """
    N1 = matrix(QQ, [[QQ(x) for x in row] for row in top_data_1["N lattice embedding"]])
    T1 = matrix(QQ, [[QQ(x) for x in row] for row in top_data_1["T lattice embedding"]])
    N2 = matrix(QQ, [[QQ(x) for x in row] for row in top_data_2["N lattice embedding"]])
    T2 = matrix(QQ, [[QQ(x) for x in row] for row in top_data_2["T lattice embedding"]])

    R = intersection_lattice_basis(N1, N2)
    T = intersection_lattice_basis(T1, T2)
    W1 = intersection_lattice_basis(N1, T2)
    W2 = intersection_lattice_basis(N2, T1)
    W = N1.stack(N2).change_ring(ZZ).row_module(ZZ).basis_matrix()

    Gamma1 = (T.stack(W2) * K3_GRAM).change_ring(ZZ).right_kernel_matrix()
    Gamma2 = (T.stack(W1) * K3_GRAM).change_ring(ZZ).right_kernel_matrix()
    Gamma = intersection_lattice_basis(Gamma1, Gamma2)

    C = N1 * K3_GRAM * N2.transpose()

    n1 = int(N1.nrows())
    n2 = int(N2.nrows())
    c = int(C.rank())
    r = int(R.nrows())
    w1 = int(W1.nrows())
    w2 = int(W2.nrows())
    w = int(W.nrows())
    rank_Gamma = int(Gamma.nrows())

    # signature_from_basis returns (positive, zero, negative)
    s_R = signature_from_basis(R)
    s_T = signature_from_basis(T)
    s_W1 = signature_from_basis(W1)
    s_W2 = signature_from_basis(W2)
    s_W = signature_from_basis(W)
    s_Gamma1 = signature_from_basis(Gamma1)
    s_Gamma2 = signature_from_basis(Gamma2)
    s_Gamma = signature_from_basis(Gamma)

    conditions = {name: None for names in CANDIDATE_MATCH_STAGES.values() for name in names}
    conditions.update({
        # stage 1
        "one_pos_T": s_T == (1, 0, 21-w),
        "one_pos_W1": s_W1 == (1, 0, w1-1),
        "one_pos_W2": s_W2 == (1, 0, w2-1),
        "two_pos_W": s_W == (2, 0, w-2),
        # stage 2
        "neg_def_R": s_R == (0, 0, r),
        "rank_C": r <= c and c <= min(n1, n2)-1,
        # stage 3
        "one_pos_Gamma1": s_Gamma1 == (1, 0, n1 + c - r - 1),
        "one_pos_Gamma2": s_Gamma2 == (1, 0, n2 + c - r - 1),
        # stage 4, apart from the (-2)-class search
        "neg_def_Gamma": s_Gamma == (0, 0, rank_Gamma),
        "Gamma_rank": rank_Gamma == 2*c - r,
    })
    unresolved = {}

    lattice_conditions_hold = all(holds for name, holds in conditions.items() if name not in EXPENSIVE_CONDITIONS)
    if lattice_conditions_hold:
        record_outcome("Gamma_minus_two", minus_two_class_condition(Gamma1, Gamma2, timeout=timeout),
                        conditions, unresolved)

    if lattice_conditions_hold and conditions["Gamma_minus_two"] is not False:
        plus, minus = {"N": N1, "T": T1}, {"N": N2, "T": T2}
        for name, block, own, other in (("kahler_1", top_data_1, plus, minus), ("kahler_2", top_data_2, minus, plus)):
            cone = restricted_kahler_cone(block, timeout=timeout)
            record_outcome(name, kahler_condition(cone, own, other, timeout=timeout), conditions, unresolved)

    stage_of = {name: stage for stage, names in CANDIDATE_MATCH_STAGES.items() for name in names}
    failed = tuple(name for name, holds in conditions.items() if holds is False)
    if failed:
        status, failed_stage = "fail", stage_of[failed[0]]
    elif unresolved:
        status = "error" if any(info["status"] == "error" for info in unresolved.values()) else "timeout"
        failed_stage = stage_of[next(iter(unresolved))]
    else:
        status, failed_stage = "pass", None

    return {
        "status": status,
        "failed_stage": failed_stage,
        "failed_conditions": failed,
        "unresolved_conditions": tuple(unresolved),
        "unresolved": unresolved,
        "detail": "; ".join(f'{name}: {info["stage"]}: {info["detail"]}' for name, info in unresolved.items()),
        "n1": n1, "n2": n2, "r": r, "c": c, "w1": w1, "w2": w2, "w": w, "rank_Gamma": rank_Gamma,
        **conditions,
    }


PAIR_COLUMNS = ['fiber index plus', 'top index plus', 'fiber index minus', 'top index minus']

def save_block_pairs(group_pairs, members, blocks, path):
    """
    **Description:**
    Saves the fiber and top indices of every block pair represented by a table of pairs
    to a pickled DataFrame
    
    **Arguments:**
    - group_pairs: DataFrame with columns group_plus, group_minus and pair_count
    - members: mapping from each group to the list of its block indices in blocks
    - blocks: dictionary of building blocks
    - path: pickle file to write

    **Returns:**
    - Number of block pairs written
    """
    indices = {}

    def fiber_and_top(group):
        if group not in indices:
            rows = blocks.loc[members[group]]
            indices[group] = (rows['fiber index'].to_numpy(np.int16), rows['top index'].to_numpy(np.int16))
        return indices[group]

    total = int(group_pairs['pair_count'].sum())
    values = np.empty((len(PAIR_COLUMNS), total), dtype=np.int16)
    start = 0
    for a, b, count in group_pairs[['group_plus', 'group_minus', 'pair_count']].itertuples(index=False):
        (fiber_a, top_a), (fiber_b, top_b) = fiber_and_top(int(a)), fiber_and_top(int(b))
        if a == b:
            i, j = np.triu_indices(len(fiber_a))
        else:
            i = np.repeat(np.arange(len(fiber_a)), len(fiber_b))
            j = np.tile(np.arange(len(fiber_b)), len(fiber_a))
        assert len(i) == count
        values[:, start:start + count] = fiber_a[i], top_a[i], fiber_b[j], top_b[j]
        start += count

    pd.DataFrame(values.T, columns=PAIR_COLUMNS, copy=False).to_pickle(path)
    return None