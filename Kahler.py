from sage.all import *

def vkey(v):
    return tuple(int(x) for x in v)

def label_to_point(lbl):
    # matches your N_lattice labeling scheme
    tag = lbl[0]
    if tag in ("vertex", "edge_int_non_vb"):
        return lbl[1]
    if tag == "edge_int_vb":
        return lbl[1]
    raise ValueError(f"Unknown label type: {lbl}")

def build_rho_index_map(rays):
    """Map ray vector -> index in rays list."""
    return {vkey(r): i for i, r in enumerate(rays)}

def solve_for_prime_divisor_coeffs(ray_class_vec, Dclass_cols):
    """
    Given:
      ray_class_vec: vector in Cl(Y1) coordinates (same space as KC_Y1 rays)
      Dclass_cols: list of class vectors Dc_i for prime toric divisors D_i

    Solve M * c = ray_class_vec where M has columns Dc_i.
    Returns a rational vector c of length (#prime divisors).
    """
    # M is (rankCl) x (nDiv), columns are Dc_i
    M = matrix(QQ, [list(col) for col in Dclass_cols]).transpose()  # cols-> columns -> make M
    # Now M has shape (rankCl) x (nDiv)
    b = vector(QQ, ray_class_vec)

    # Solve (possibly underdetermined): choose one solution with free vars = 0
    c = M.solve_right(b)
    return vector(QQ, c)

def restrict_prime_divisor_coeffs_to_rel_labels(coeffs_on_prime_divs, rays_Y, N_basis):
    """
    Build v_rel in QQ^(num_divs) indexed by N_basis["rel_pts_mult"].

    For label corresponding to point p:
      find which ambient fan ray equals p (or -p) and assign the coeff.
    For VB components ("edge_int_vb", p, k): assign same coeff for each k.
    """
    rel_labels = N_basis["rel_pts_mult"]
    rho_to_i = build_rho_index_map(rays_Y)

    v_rel = vector(QQ, len(rel_labels))

    for j, lbl in enumerate(rel_labels):
        p = label_to_point(lbl)
        kp = vkey(p)
        km = tuple(-x for x in kp)

        if kp in rho_to_i:
            i = rho_to_i[kp]
        elif km in rho_to_i:
            i = rho_to_i[km]
        else:
            # This can happen for some labels if your ambient fan doesn't include that point as a ray.
            # For VB components this is normal: they are components on S, not new rays in Y.
            # In that case we should *not* fail here: the coefficient comes from the parent ray divisor,
            # not from p itself. If you have this situation, you need a (p -> parent ray) map.
            raise KeyError(f"Point {p} is not a ray of Y1; need a parent-ray map for this label.")

        v_rel[j] = coeffs_on_prime_divs[i]

    return v_rel

def rel_vector_to_N_basis_coords(v_rel, N_basis):
    """
    Given v_rel in QQ^(num_divs) in the rel_pts_mult coordinate system,
    return a in QQ^r such that v_rel ≡ sum a_i * toric_divisors_lin_rel[i] mod linear_relations.
    """
    # lifted gens (each is length num_divs) — rows
    toric_divs = N_basis["toric_divisors_lin_rel"]
    B = matrix(QQ, toric_divs).transpose()   # num_divs x r

    # linear relations — N_basis["linear_relations"] is a list of 3 row-vectors (length num_divs)
    linrels = N_basis["linear_relations"]
    R = matrix(QQ, linrels).transpose()      # num_divs x 3

    # Solve [B | R] * [a; t] = v_rel
    A = B.augment(R)                         # num_divs x (r+3)
    sol = A.solve_right(vector(QQ, v_rel))   # (r+3)-vector over QQ

    r = B.ncols()
    a = sol[:r]                              # first r entries are the N-basis coefficients
    return vector(QQ, a)

def kahler_rays_to_N_coords(Y1, KC_rays, N_basis, Dclass_cols):
    """
    Main driver:
      - express each Kähler ray class as combination of prime divisor classes
      - restrict to rel_labels vector (including VB multiplicities)
      - express in N basis coords

    Returns list of vectors a1 (one per Kähler ray).
    """
    rays_Y = list(Y1.fan().rays())

    a_list = []
    for r in KC_rays:
        c = solve_for_prime_divisor_coeffs(r, Dclass_cols)              # coeffs on prime divisors D_i
        v_rel = restrict_prime_divisor_coeffs_to_rel_labels(c, rays_Y, N_basis)
        a = rel_vector_to_N_basis_coords(v_rel, N_basis)
        a_list.append(a)

    return a_list

def kahler_condition(fiber, dual_fiber, N_basis, basis_change):
    """
    **Description:**
    Checks the Kahler condition that the intersection of the restricted Kahler cone with the opposite T lattice is non-empty.
    **Arguments:**
    - fiber polyhedron
    - dual_fiber polyhedron
    - N_basis
    - basis change matrix.

    **Returns:**
    - 1 if the Kahler condition is satisfied, 0 otherwise.
    """

    # define the smooth ambient toric threefold associated to the fiber by refining the normal fan 
    NF_Y = NormalFan(dual_fiber)

    NF_Y_rays = [[int(i) for i in ray] for ray in NF_Y.rays()]
    new_rays = []
    for point in fiber.integral_points():
        p = [int(i) for i in point]
        if not p in NF_Y_rays and p != [0,0,0]:
            new_rays.append(tuple(p))

    Y_res_NF = NF_Y.subdivide(new_rays=new_rays)
    Y = ToricVariety(Y_res_NF)

    # get the anticanonical divisor of the smooth toric threefold
    antiK = -Y.K()

    # get the list of lattice points / rays <-> toric divisors <-> divisor classes of the smooth ambient toric threefold
    rays_Y = list(Y.fan().rays())
    TDiv_Y = Y.toric_divisor_group()       
    data_Y = []
    for i, rho in enumerate(rays_Y):
        D  = TDiv_Y.gen(i) # the i-th prime toric divisor
        Dc = D.divisor_class()             
        data_Y.append((i, rho, D, Dc))

    # define the Kähler cone of the smooth ambient toric threefold
    KC_Y = Y.Kaehler_cone().rays()

    # get the N coordinates of the Kahler cone rays 
    Dclass_cols = [vector(QQ, t[3]) for t in data_Y]  
    a_list = kahler_rays_to_N_coords(Y, KC_Y, N_basis, Dclass_cols)

    # get the change of basis matrices from N1 to N1T2
    C_N1_N1T2 = matrix(basis_change)

    # build MILP: find integer z such that all inequalities are >= 1 (interior)
    p = MixedIntegerLinearProgram(maximization=False)
    z = p.new_variable(integer=True)
                
    # minimize sum |z_i| to get a small solution
    t = p.new_variable(nonnegative=True)
    for i in range(C_N1_N1T2.ncols()):
        p.add_constraint(t[i] >=  z[i])
        p.add_constraint(t[i] >= -z[i])

    # for each inequality a·(M*z) + b > 0 convert to integer >= 1 by multiplying by lcm of denominators
    for a in a_list:
        expr = sum(a[j] * sum(C_N1_N1T2[j,k]*z[k] for k in range(C_N1_N1T2.ncols())) for j in range(C_N1_N1T2.nrows()))

        # clear denominators
        den = lcm([c.denominator() for c in list(a)])
        exprZ = den * expr

        # interior: expr >= 1
        p.add_constraint(exprZ >= 1)

    p.set_objective(sum(t[i] for i in range(C_N1_N1T2.ncols())))

    try:
        sol = p.solve()   
        return True
    except:
        return False