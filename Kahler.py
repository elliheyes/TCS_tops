from sage.all import *
from lattices import rows_in_row_basis
from sage.numerical.mip import MIPSolverException


def divisor_image_in_N_basis(ray, basis_info):
    """
    **Description:**
    Computes the image of the toric divisor ray restricted to the K3 fiber expressed in the N basis

    **Arguments:**
    - ray: toric divisor ray 
    - basis_info: dictionary describing the N lattice basis 

    **Returns:**
    - Image vector of the toric divisor expressed in the N basis
    """
    rel_pts_mult = basis_info["rel_pts_mult"]
    B = matrix(QQ, basis_info["toric_divisors_lin_rel"])
    L = matrix(QQ, basis_info["linear_relations"])
    A = B.stack(L) 

    ray_key = tuple(ZZ(c) for c in ray)

    # build the vector v in ZZ^num_divs
    num_divs = len(rel_pts_mult)
    v = vector(QQ, [0]*num_divs)

    for j, item in enumerate(rel_pts_mult):
        point_key = tuple(ZZ(c) for c in list(item[1])+[0])

        if point_key == ray_key:
            # if p is a normal fiber point, this adds one divisor
            # if p is a vertically embedded edge point with multiplicity, this sums over all split components
            v[j] += 1

    # if ray is not a fiber point, its restriction to the generic K3 fiber is zero
    if v == 0:
        return vector(QQ, [0]*B.nrows())

    # v = c*B + a*L
    C = rows_in_row_basis(A, matrix(QQ, [v]))

    # first B.nrows() entries are coordinates in the N-basis.
    return vector(QQ, C[0][:B.nrows()])


def build_restriction_matrix(data, divisor_images_N):
    """
    **Description:**
    Builds the restriction matrix from the ambient toric divisor classes to N basis coordinates

    **Arguments:**
    - data: the list of ambient toric divisors = [(i, rho, D, Dc), ...]
    - divisor_images_N: dictionary whose keys are rays rho and whose values
          are the restriction of the corresponding toric divisor to the K3, expressed
          in the chosen N-basis

    **Returns:**
    - SageMath matrix object for the restriction matrix
    """
    # define the matrix of divisor classes 
    D = matrix(QQ, [vector(QQ, t[3]) for t in data]).transpose() # rankCl x numDivs

    # compute the matrix of toric divisors expressed in the chosen N basis 
    # columns are the divisor classes in the chosen basis of the ambient lattice
    image_cols = []
    for _, rho, _, _ in data:
        key = tuple(ZZ(a) for a in rho)
        image_cols.append(vector(QQ, divisor_images_N[key]))
    Images = matrix(QQ, image_cols).transpose()  # rankN x numDivs

    # solve for R where R*D = Images
    try:
        R_transpose = D.transpose().solve_right(Images.transpose())
    except ValueError:
        raise ValueError("Couldn't solve for the restriction matrix.")
    R = R_transpose.transpose()

    if R * D != Images:
        raise ValueError("Internal consistency check for the restriction matrix failed: R*D != Images.")
    
    return R


def kahler_condition_lp(KC_rays_N, basis_transformation_matrix):
    R = matrix(QQ, KC_rays_N)
    C = matrix(QQ, basis_transformation_matrix)

    n = R.ncols()
    l = C.ncols()

    if C.nrows() != n:
        raise ValueError("Kahler rays and intersection basis must live in the same N-space.")

    rays = [list(R.row(i)) for i in range(R.nrows()) if vector(QQ, R.row(i)) != 0]

    if not rays:
        return False

    K = Polyhedron(
        vertices=[[0] * n],
        rays=rays,
        base_ring=QQ,
    )

    p = MixedIntegerLinearProgram(maximization=False)

    y = p.new_variable(real=True, nonnegative=False)   # coordinates in the intersection lattice
    eps = p.new_variable(real=True, nonnegative=True)

    # eps >= 1
    p.add_constraint(eps[0], min=1)

    for h in K.Hrepresentation():
        A = vector(QQ, h.A())

        # h means: A*x >= 0, with x = C*y
        expr = sum((A * C)[j] * y[j] for j in range(l))

        if h.is_equation():
            p.add_constraint(expr, min=0, max=0)
        else:
            # strict inequality replaced by expr >= eps
            p.add_constraint(expr - eps[0], min=0)

    p.set_objective(0)

    try:
        p.solve()
        return True
    except MIPSolverException:
        return False
    

def restricted_kahler_cone(top, dual_top, N_basis):
    """
    **Description:**
    Computes the rays of building block threedold Kahler cone restricted to the K3 surface
    and written in terms of the N basis 
    
    **Arguments:**
    - top: SageMath polyhedron object for the top
    - dual_top: SageMath polyhedron object for the dual top
    - N_basis: dictionary containing data about the N lattice 

    **Returns:**
    - List of Kahler cone rays in N basis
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

    # restrict Kahler cone rays to N1 basis 
    KC_rays_X = [vector(QQ, r) for r in KC_X.rays()]
    KC_rays_N = [vector(QQ, R_X_to_N * vector(QQ, r)) for r in KC_rays_X]

    return KC_rays_N


def kahler_condition(top, dual_top, N_basis, basis_transformation_matrix):
    """
    **Description:**
    Checks the Kahler condition that the restricted Kahler cone in the intersection lattice is non-empty
    
    **Arguments:**
    - top: SageMath polyhedron object for the top
    - dual_top: SageMath polyhedron object for the dual top
    - N_basis: dictionary containing data about the N lattice 
    - basis_transformation_matrix: basis matrix of N+ ∩ T- in N+

    **Returns:**
    - 1 if the Kahler condition is satisfied, 0 otherwise
    """

    KC_rays_N = restricted_kahler_cone(top, dual_top, N_basis)

    return kahler_condition_lp(KC_rays_N, basis_transformation_matrix)