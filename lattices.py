import numpy as np
from sage.all import *
from itertools import combinations
from tops import dual_face_interior_pts, containing_faces, are_neighboors
 

def pic_tor_lattice(fiber, dual_fiber):
    """
    **Description:**
    Computes the Picard toric lattice of the K3 fiber
    
    **Arguments:**
    - fiber: SageMath polyhedron object for the fiber
    - dual_fiber: SageMath polyhedron object for the dual fiber

    **Returns:**
    - Intersection form matrix of the Picard toric lattice
    """
    pts = fiber.integral_points()
    pc = PointConfiguration(pts)
    pc0 =pc.face_interior(dim=0) # vertices
    pc1 =pc.face_interior(dim=1) # points interior to 1D faces
    pts0 = [pts[i] for i in pc0]
    pts1 = [pts[i] for i in pc1]
    rel_pts = [pt for pt in pts0] + [pt for pt in pts1]
    
    # initialise a matrix for the inner form of toric divisors
    inner_form_tor_no_lin_rel = [[0 for i in range(len(rel_pts))] for j in range(len(rel_pts))]

    # self-intersections of the vertices
    for i in range(len(pts0)):
        inner_form_tor_no_lin_rel[i][i]=2*len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i]])[0]))-2

    # self-intersections of the points interior to 1d faces
    for i in range(len(pts1)):
        inner_form_tor_no_lin_rel[i+len(pts0)][i+len(pts0)]=-2*(len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts1[i]])[0]))+1)    

    # intersections between vertices
    for i in range(len(pts0)):
        for j in range(i+1,len(pts0)):
            if are_neighboors(fiber,pts0[i],pts0[j]):
                inner_form_tor_no_lin_rel[i][j] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i],pts0[j]])[0]))+1
                inner_form_tor_no_lin_rel[j][i] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i],pts0[j]])[0]))+1  
            
    # intersections between vertices and points interior to 1d faces
    for i in range(len(pts0)):
        for j in range(len(pts1)):
            if are_neighboors(fiber,pts0[i],pts1[j]):
                inner_form_tor_no_lin_rel[i][len(pts0)+j] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i],pts1[j]])[0]))+1
                inner_form_tor_no_lin_rel[len(pts0)+j][i] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i],pts1[j]])[0]))+1
            
    # intersections between points interior to 1d faces
    for i in range(len(pts1)):
        for j in range(i+1,len(pts1)):
            if are_neighboors(fiber, pts1[i],pts1[j]):
                inner_form_tor_no_lin_rel[len(pts0)+i][len(pts0)+j] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts1[i],pts1[j]])[0]))+1
                inner_form_tor_no_lin_rel[len(pts0)+j][len(pts0)+i] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts1[i],pts1[j]])[0]))+1       
            
    # compute the linear relations 
    linear_relations = [[vector((1,0,0))*vector(divisor) for divisor in rel_pts],[vector((0,1,0))*vector(divisor) for divisor in rel_pts] ,[vector((0,0,1))*vector(divisor) for divisor in rel_pts] ]   

    # define the lattice of toric divisors modulo linear relations
    V = ZZ**len(rel_pts)
    linear_relations_lattice = V.submodule(span(linear_relations,ZZ))
    lattice_toric_divisors = V.quotient(linear_relations_lattice)       

    # lift the generators of V/linear_relations_lattice to V
    toric_divisors_lin_rel = [generator.lift() for generator in lattice_toric_divisors.gens()]

    # compute the inner form on these 
    inner_form_tor = matrix(toric_divisors_lin_rel)*matrix(inner_form_tor_no_lin_rel)*matrix(toric_divisors_lin_rel).transpose()
    
    return matrix(inner_form_tor)


def pic_lattice(fiber, dual_fiber):
    """
    **Description:**
    Computes the full Picard lattice of the K3 fiber
    
    **Arguments:**
    - fiber: SageMath polyhedron object for the fiber
    - dual_fiber: SageMath polyhedron object for the dual fiber
    
    **Returns:**
    - Intersection form matrix of the full Picard lattice
    """
    pts = fiber.integral_points()
    pc = PointConfiguration(pts)
    pc0 =pc.face_interior(dim=0)
    pc1 =pc.face_interior(dim=1)
    pts0 = [pts[i] for i in pc0]
    pts1 = [pts[i] for i in pc1]

    # to capture non-toric divisors, let each point in an edge appear as many times in rel_pts
    rel_pts_mult = [pt for pt in pts0]
    for i in range(len(pts1)):
        rel_pts_mult = rel_pts_mult + [pts1[i] for k in range(len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts1[i]])[0]))+1)]  
    num_divs = len(rel_pts_mult)
    
    # define a list of multiplicities
    mults = [len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts1[i]])[0]))+1 for i in range(len(pts1))]
    
    # sum multiplicities to get the offset
    sum_mults = [sum(mults[0:i]) for i in range(len(pts1))]

    # initialise a matrix for the inner form of toric divisors
    inner_form_tor_no_lin_rel = [[0 for i in range(num_divs)] for j in range(num_divs)]

    # self-intersections of the vertices
    for i in range(len(pts0)):
        inner_form_tor_no_lin_rel[i][i]=2*len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i]])[0]))-2
        inner_form_tor_no_lin_rel[i][i]=2*len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i]])[0]))-2

    # intersections between vertices
    for i in range(len(pts0)):
        for j in range(i+1,len(pts0)):
            if are_neighboors(fiber,pts0[i],pts0[j]):
                inner_form_tor_no_lin_rel[i][j] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i],pts0[j]])[0]))+1
                inner_form_tor_no_lin_rel[j][i] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i],pts0[j]])[0]))+1  

    # self-intersections of the points interior to 1d faces
    for i in range(num_divs-len(pts0)):
        inner_form_tor_no_lin_rel[i+len(pts0)][i+len(pts0)]=-2
            
    # intersections between vertices and points interior to 1d faces
    for i in range(len(pts0)):
        for j in range(len(pts1)):
            if are_neighboors(fiber,pts0[i],pts1[j]):
                for k in range(mults[j]):
                    inner_form_tor_no_lin_rel[i][len(pts0)+sum_mults[j]+k] = +1
                    inner_form_tor_no_lin_rel[len(pts0)+sum_mults[j]+k][i] = +1
            
    # intersections between points interior to 1d faces
    for i in range(len(pts1)):
        for j in range(i+1,len(pts1)):
            if are_neighboors(fiber,pts1[i],pts1[j]):
                for k in range(mults[i]):
                    inner_form_tor_no_lin_rel[len(pts0)+sum_mults[i]+k][len(pts0)+sum_mults[j]+k] = 1
                    inner_form_tor_no_lin_rel[len(pts0)+sum_mults[j]+k][len(pts0)+sum_mults[i]+k] = 1               
            
    # compute the linear relations
    linear_relations = [[vector((1,0,0))*vector(divisor) for divisor in rel_pts_mult],[vector((0,1,0))*vector(divisor) for divisor in rel_pts_mult] ,[vector((0,0,1))*vector(divisor) for divisor in rel_pts_mult] ]   

    # compute the lattice of toric divisors modulo linear relations
    V = ZZ**num_divs
    linear_relations_lattice = V.submodule(span(linear_relations,ZZ))
    lattice_toric_divisors = V.quotient(linear_relations_lattice)       

    # lift the generators of V/linear_relations_lattice to V
    toric_divisors_lin_rel = [generator.lift() for generator in lattice_toric_divisors.gens()]

    # compute the inner form on these 
    inner_form_tor = matrix(toric_divisors_lin_rel)*matrix(inner_form_tor_no_lin_rel)*matrix(toric_divisors_lin_rel).transpose()
    
    return matrix (inner_form_tor)


def N_lattice(fiber, dual_fiber, vb_1d_faces, return_basis=False):
    """
    **Description:**
    Computes the Gram matrix of the N lattice of the K3 fiber
    
    **Arguments:**
    - fiber: SageMath polyhedron object for the fiber
    - dual_fiber: SageMath polyhedron object for the dual fiber
    - vb_1d_faces: List of vertically embedded 1d faces of the fiber
    - return_basis: Boolean whether to return also the basis of the N lattice.
      If true, also returns a dictionary describing:
      - rel_pts_mult: the ordered list of prime divisors used for ZZ^num_divs
      - toric_divisors_lin_rel: the lifted basis vectors in ZZ^num_divs
      - basis_expansions: sparse matrix expressing the basis of N in terms of the divisors in rel_pts_mult
      - linear_relations: the linear relations used to quotient ZZ^num_divs
    
    **Returns:**
    - Intersection form matrix of the N lattice
    """
    pts = fiber.integral_points()
    pc = PointConfiguration(pts)
    pc0 =pc.face_interior(dim=0)
    pc1 =pc.face_interior(dim=1)
    pts0 = [pts[i] for i in pc0]
    pts1 = [pts[i] for i in pc1]

    # separate pts1 into those in vertically embedded edges and those not
    pts1_non_vb, pts1_vb = [], []
    for i in range(len(pts1)):
        vb = False
        for face in vb_1d_faces:
            # points lie in the relative interior of the vertically embedded edge
            if face.relative_interior_contains(pts1[i]):
                vb = True
                break
        if vb:
            pts1_vb.append(pts1[i])  
        else:
            pts1_non_vb.append(pts1[i])

    # define multiplicities for vertically embedded edge interior points 
    # one divisor component per dual-face interior point, plus 1
    mults = [len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts1_vb[i]])[0]))+1 for i in range(len(pts1_vb))]
    
    # sum multiplicities to get the offset
    sum_mults = [sum(mults[0:i]) for i in range(len(pts1_vb))]
    
    # build rel_pts_mult: coordinate list for ZZ^num_divs
    # order: vertices, non-vb edge interior pts, vb edge interior pts with multiplicity components
    rel_pts_mult = []
    for p in pts0:
        rel_pts_mult.append(("vertex", p))

    for p in pts1_non_vb:
        rel_pts_mult.append(("edge_int_non_vb", p))

    for j, p in enumerate(pts1_vb):
        for k in range(mults[j]):
            rel_pts_mult.append(("edge_int_vb", p, k))  # k labels the component

    num_divs = len(rel_pts_mult)

    # initialise a matrix for the inner form of toric divisors
    inner_form_N_no_lin_rel = [[0 for i in range(num_divs)] for j in range(num_divs)]

    # self-intersections of the vertices
    for i in range(len(pts0)):
        inner_form_N_no_lin_rel[i][i]=2*len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i]])[0]))-2

    # intersections between vertices
    for i in range(len(pts0)):
        for j in range(i+1,len(pts0)):
            if are_neighboors(fiber,pts0[i],pts0[j]):
                inner_form_N_no_lin_rel[i][j] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i],pts0[j]])[0]))+1
                inner_form_N_no_lin_rel[j][i] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i],pts0[j]])[0]))+1  

    # self-intersections of the points interior to non vertically embedded 1D faces
    for i in range(len(pts1_non_vb)):
        inner_form_N_no_lin_rel[i+len(pts0)][i+len(pts0)]=-2*(len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts1_non_vb[i]])[0]))+1)    

    # intersections between vertices and points interior to non vertically embedded 1d faces
    for i in range(len(pts0)):
        for j in range(len(pts1_non_vb)):
            if are_neighboors(fiber,pts0[i],pts1_non_vb[j]):
                inner_form_N_no_lin_rel[i][len(pts0)+j] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i],pts1_non_vb[j]])[0]))+1
                inner_form_N_no_lin_rel[len(pts0)+j][i] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i],pts1_non_vb[j]])[0]))+1
            
    # intersections points interior to non vertically embedded 1d faces
    for i in range(len(pts1_non_vb)):
        for j in range(i+1,len(pts1_non_vb)):
            if are_neighboors(fiber, pts1_non_vb[i],pts1_non_vb[j]):
                inner_form_N_no_lin_rel[len(pts0)+i][len(pts0)+j] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts1_non_vb[i],pts1_non_vb[j]])[0]))+1
                inner_form_N_no_lin_rel[len(pts0)+j][len(pts0)+i] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts1_non_vb[i],pts1_non_vb[j]])[0]))+1       
    
    # self-intersections of the points interior to vertically embedded 1d faces
    for i in range(num_divs-len(pts0)-len(pts1_non_vb)):
        inner_form_N_no_lin_rel[i+len(pts0)+len(pts1_non_vb)][i+len(pts0)+len(pts1_non_vb)]=-2

    # intersections between vertices and points interior to vertically embedded 1d faces
    for i in range(len(pts0)):
        for j in range(len(pts1_vb)):
            if are_neighboors(fiber,pts0[i],pts1_vb[j]):
                for k in range(mults[j]):
                    inner_form_N_no_lin_rel[i][len(pts0)+len(pts1_non_vb)+sum_mults[j]+k] = 1
                    inner_form_N_no_lin_rel[len(pts0)+len(pts1_non_vb)+sum_mults[j]+k][i] = 1
    
    # intersections between points interior to vertically embedded 1d faces
    for i in range(len(pts1_vb)):
        for j in range(i+1,len(pts1_vb)):
            if are_neighboors(fiber,pts1_vb[i],pts1_vb[j]):
                for k in range(mults[i]):
                    inner_form_N_no_lin_rel[len(pts0)+len(pts1_non_vb)+sum_mults[i]+k][len(pts0)+len(pts1_non_vb)+sum_mults[j]+k] = 1
                    inner_form_N_no_lin_rel[len(pts0)+len(pts1_non_vb)+sum_mults[j]+k][len(pts0)+len(pts1_non_vb)+sum_mults[i]+k] = 1  

    # compute the linear relations
    rel_pts_for_relations = [item[1] for item in rel_pts_mult]
    linear_relations = [
        [vector((1,0,0))*vector(divisor) for divisor in rel_pts_for_relations],
        [vector((0,1,0))*vector(divisor) for divisor in rel_pts_for_relations],
        [vector((0,0,1))*vector(divisor) for divisor in rel_pts_for_relations],   
    ]
      
    # quotient ZZ^num_divs by linear relations
    V = ZZ**num_divs
    linear_relations_lattice = V.submodule(span(linear_relations,ZZ))
    lattice_toric_divisors = V.quotient(linear_relations_lattice)       

    # lift the basis gens back to V
    toric_divisors_lin_rel = [generator.lift() for generator in lattice_toric_divisors.gens()]

    # compute the inner form on these 
    inner_form_tor = matrix(toric_divisors_lin_rel)*matrix(inner_form_N_no_lin_rel)*matrix(toric_divisors_lin_rel).transpose()

    if not return_basis:
        return matrix(inner_form_tor)
    
    basis_expansions = []
    for vec in toric_divisors_lin_rel:
        terms = []
        for i, coeff in enumerate(vec):
            if coeff != 0:
                terms.append((rel_pts_mult[i], int(coeff)))
        basis_expansions.append(terms)  

    basis_info = {
        "rel_pts_mult": rel_pts_mult,
        "toric_divisors_lin_rel": toric_divisors_lin_rel,
        "basis_expansions": basis_expansions,
        "linear_relations": linear_relations,
        "quotient_lattice": lattice_toric_divisors
    }
    
    return matrix(inner_form_tor), basis_info


def basis_intersection(A, B):
    """"
    **Description:**
    Computes the intersection of two matrices A and B given by their basis matrices in the K3 lattice

    **Arguments:**
    - A: SageMath matrix over the rational numbers describing the basis of a sublattice of the K3 latticw 
    - B: SageMath matrix over the rational numbers describing the basis of a sublattice of the K3 lattice 

    **Returns:**
    - A SageMath matrix for the basis matrix of the intersection of A and B
    """
    V = VectorSpace(QQ, 22)
    SA = V.subspace([vector(QQ, A.row(i)) for i in range(A.nrows())])
    SB = V.subspace([vector(QQ, B.row(i)) for i in range(B.nrows())])
    basis = SA.intersection(SB).basis()
    return matrix(QQ, [list(v) for v in basis]) if basis else matrix(QQ, 0, 22)


def rows_in_row_basis(A, X):
    """
    **Description:**
    Given a matrix A and another matrix X which is a subspace of the row space of A,
    finds the coefficients expressing the rows of X as linear combinations of the rows of A

    **Arguments:**
    - A: SageMath matrix over the rational numbers describing the basis of a sublattice of the K3 lattice
    - X: SageMath matrix over the rational numbers describing the basis of a sublattice of the K3 lattice 

    **Returns:**
    - C: SageMath matrix where the rows give the coefficients for expressing the rows of X in terms of the rows of A
    """
    A = matrix(QQ, A)
    X = matrix(QQ, X)

    if X.nrows() == 0:
        return matrix(QQ, 0, A.nrows())

    piv = list(A.pivots())[:A.nrows()]
    Ap = matrix(QQ, [[A[i, j] for j in piv] for i in range(A.nrows())])
    Xp = matrix(QQ, [[X[i, j] for j in piv] for i in range(X.nrows())])

    C = Xp * Ap.inverse()
    if C*A != X:
        raise ValueError("Rows of X are not in the row span of A, or A is not a row basis.")
    
    return C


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


def signature_from_basis(B, tol=1e-8):
    """
    **Description:**
    Computes the signature of a sublattice of K3 defined by the basis matrix

    **Arguments:**
    - B: SageMath matrix over the rational numbers, representing the basis matrix of a sublattice of K3
    - tol: a small positive number used to determine if an eigenvalue is considered zero

    **Returns:**
    - A tuple (n_pos, n_zero, n_neg) where:
        - n_pos: the number of positive eigenvalues of the Gram matrix of the sublattice
        - n_zero: the number of eigenvalues that are considered zero
        - n_neg: the number of negative eigenvalues of the Gram matrix of the sublattice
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
