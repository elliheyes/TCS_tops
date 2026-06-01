from sage.all import *
from lattices import divisor_image_in_N_basis, build_restriction_matrix


def kahler_intersection_polyhedron(KC_rays_N, intersection_basis_matrix):
    """ 
    **Description:**
    Returns a Sage Polyhedron whose interior points encode solutions to the system of 
    equations and inequalities described by the Kahler condition that the restricted 
    Kahler cone in the intersection lattice is non-empty.
    
    **Arguments:**
    - KC_rays_N: Kahler cone rays expressed in the basis of N
    - intersection_basis_matrix: basis matrix of N+ ∩ T- in N+

    **Returns:**
    - SageMath Polyhedron object
    """    
    s = matrix(QQ, KC_rays_N).transpose().ncols()
    l = intersection_basis_matrix.ncols()

    if matrix(QQ, KC_rays_N).transpose().nrows() != intersection_basis_matrix.nrows():
        raise ValueError("Kähler rays and intersection basis must live in the same N-space.")

    nvars = s + l + 1
    eps_pos = s + l

    ieqs = []

    # a_i - eps >= 0 in the strict/interior test.
    for i in range(s):
        row = [0]*nvars
        row[i] = 1
        row[eps_pos] = -1
        ieqs.append([0] + row)

    # eps >= 1, i.e. -1 + eps >= 0.
    row = [0]*nvars
    row[eps_pos] = 1
    ieqs.append([-1] + row)

    # Equalities A*a - C*y = 0
    eqns = []
    E = block_matrix(QQ, [[matrix(QQ, KC_rays_N).transpose(), -intersection_basis_matrix]])
    for row in E.rows():
        row = list(row)
        row = row + [0]
        eqns.append([0] + row)

    return Polyhedron(ieqs=ieqs, eqns=eqns, base_ring=QQ)


def kahler_condition(top, dual_top, N_basis, intersection_basis_matrix):
    """
    **Description:**
    Checks the Kahler condition that the restricted Kahler cone in the intersection lattice is non-empty.
    
    **Arguments:**
    - top: SageMath polyhedron object for the top
    - dual_top: SageMath polyhedron object for the dual top
    - N_basis: dictionary containing data about the N lattice 
    - intersection_basis_matrix: basis matrix of N+ ∩ T- in N+

    **Returns:**
    - 1 if the Kahler condition is satisfied, 0 otherwise.
    """

    # define the smooth ambient toric fourfold associated to the fiber by refining the normal fan
    NF_X = NormalFan(dual_top)
    NF_X_rays = [[int(i) for i in ray] for ray in NF_X.rays()]

    new_rays = []
    for point in top.integral_points():
        p = [int(i) for i in point]
        if not p in NF_X_rays and p != [0,0,0,0]:
            new_rays.append(tuple(p))

    X_res_NF = NF_X.subdivide(new_rays=new_rays)
    X = ToricVariety(X_res_NF)

    # define the Kähler cones of the smooth ambient toric fourfold
    KC_X = X.Kaehler_cone()

    # get the list of lattice points / rays <-> toric divisors <-> divisor classes of the smooth ambient toric fourfold
    rays_X = list(X.fan().rays())
    data_X = []
    for i, rho in enumerate(rays_X):
        D  = X.toric_divisor_group().gen(i) 
        Dc = D.divisor_class()             
        data_X.append((i, rho, D, Dc))

    # define the images of the smooth toric fourfold divisors in the N lattice basis
    divisor_images_N = {tuple(ZZ(c) for c in ray): divisor_image_in_N_basis(ray, N_basis) for ray in rays_X}

    # define the restriction matrix/map from ambient toric divisor classes to N-basis coordinates
    R_X_to_N = build_restriction_matrix(data_X, divisor_images_N)

    # restrict Kahler cone rays to N basis 
    KC_rays_X = [vector(QQ, r) for r in KC_X.rays()]
    KC_rays_N = [vector(QQ, R_X_to_N * vector(QQ, r)) for r in KC_rays_X]

    # get the polyhedron encoding the Kahler condition in the intersection lattice
    P = kahler_intersection_polyhedron(KC_rays_N, intersection_basis_matrix)

    if not P.is_empty():
        return True
    else:
        return False