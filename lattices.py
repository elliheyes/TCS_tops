import numpy as np
from sage.all import *
from itertools import combinations
from tops import dual_face_interior_pts, containing_faces, are_neighboors, dual_top_and_fiber, vb_1d_faces_and_dual, h11_building_block, h12_building_block

def compute_rankN(fiber, dual_fiber, vb_1d_faces, dual_non_vb_1d_faces):
    """  
    **Description:**
    Computes the rank of the N latice.
    
    **Arguments:**
    - SageMath polyhedron object for the fiber
    - SageMath polyhedron object for the dual fiber
    - List of SageMath polyhedron faces for the vertically embedded 1d faces of the fiber
    - List of SageMath polyhedron faces for the dual non vertically embedded 1d faces in the dual fiber
    
    **Returns:**
    - Integer rank of N lattice 
    """
    
    rankN = len(LatticePolytope([[int(i) for i in vert] for vert in fiber.vertices()]).skeleton_points()) - 3 
    for i in range(len(vb_1d_faces)):
        point_sum_1 = 0
        if len(vb_1d_faces[i].integral_points()) > 0:
            cone = Cone(vb_1d_faces[i].integral_points())
            for point in fiber.integral_points():
                if cone.relative_interior_contains(point):
                    point_sum_1 += 1
        point_sum_2 = 0
        if len(dual_non_vb_1d_faces[i].integral_points()) > 0:
            cone = Cone(dual_non_vb_1d_faces[i].integral_points())
            for point in dual_fiber.integral_points():
                if cone.relative_interior_contains(point):
                    point_sum_2 += 1
        rankN += point_sum_1*point_sum_2
        
    return rankN


def compute_rankK(h11, rankN):
    """
    **Description:**
    Computes the rank of the K latice from the rank of N and h11 of the building block.
    
    **Arguments:**
    - Integer h11 of building block 
    - Integer rank of N lattice
    
    **Returns:**
    - Integer rank of K lattice
    """
    return h11 - rankN - 1
 

def pic_tor_lattice(fiber, dual_fiber):
    """
    **Description:**
    Computes the Picard toric lattice of the K3 fiber.
    
    **Arguments:**
    - SageMath polyhedron object for the fiber
    - SageMath polyhedron object for the dual fiber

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
            
    # intersections between vertices and pts interior to 1d faces
    for i in range(len(pts0)):
        for j in range(len(pts1)):
            if are_neighboors(fiber,pts0[i],pts1[j]):
                inner_form_tor_no_lin_rel[i][len(pts0)+j] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i],pts1[j]])[0]))+1
                inner_form_tor_no_lin_rel[len(pts0)+j][i] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i],pts1[j]])[0]))+1
            
    # intersections pts interior to 1d faces
    for i in range(len(pts1)):
        for j in range(i+1,len(pts1)):
            if are_neighboors(fiber, pts1[i],pts1[j]):
                inner_form_tor_no_lin_rel[len(pts0)+i][len(pts0)+j] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts1[i],pts1[j]])[0]))+1
                inner_form_tor_no_lin_rel[len(pts0)+j][len(pts0)+i] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts1[i],pts1[j]])[0]))+1       
            
    # compute the linear relations; note we are keeping order pt0, pts1       
    linear_relations = [[vector((1,0,0))*vector(divisor) for divisor in rel_pts],[vector((0,1,0))*vector(divisor) for divisor in rel_pts] ,[vector((0,0,1))*vector(divisor) for divisor in rel_pts] ]   

    # the lattice of toric divisors modulo linear relations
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
    Computes the full Picard lattice of the K3 fiber.
    
    **Arguments:**
    - SageMath polyhedron object for the fiber
    - SageMath polyhedron object for the dual fiber
    
    **Returns:**
    - Intersection form matrix of the full Picard lattice
    """
    pts = fiber.integral_points()
    pc = PointConfiguration(pts)
    pc0 =pc.face_interior(dim=0)
    pc1 =pc.face_interior(dim=1)
    pts0 = [pts[i] for i in pc0]
    pts1 = [pts[i] for i in pc1]

    # to capture non-toric divisors, let each pt in an edge appear as many times in rel_pts
    rel_pts_mult = [pt for pt in pts0]
    for i in range(len(pts1)):
        rel_pts_mult = rel_pts_mult + [pts1[i] for k in range(len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts1[i]])[0]))+1)]  
    num_divs = len(rel_pts_mult)
    
    # make a list of multiplicities
    mults = [len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts1[i]])[0]))+1 for i in range(len(pts1))]
    
    # sum multiplicities to get the offset
    sum_mults = [sum(mults[0:i]) for i in range(len(pts1))]

    # setup a matrix for the inner form of toric divisors
    inner_form_tor_no_lin_rel = [[0 for i in range(num_divs)] for j in range(num_divs)]

    # get the self-intersections of the vertices
    for i in range(len(pts0)):
        inner_form_tor_no_lin_rel[i][i]=2*len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i]])[0]))-2
        inner_form_tor_no_lin_rel[i][i]=2*len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i]])[0]))-2

    # get the intersections between vertices
    for i in range(len(pts0)):
        for j in range(i+1,len(pts0)):
            if are_neighboors(fiber,pts0[i],pts0[j]):
                inner_form_tor_no_lin_rel[i][j] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i],pts0[j]])[0]))+1
                inner_form_tor_no_lin_rel[j][i] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i],pts0[j]])[0]))+1  

    # get the self-intersections of the points interior to 1d faces
    for i in range(num_divs-len(pts0)):
        inner_form_tor_no_lin_rel[i+len(pts0)][i+len(pts0)]=-2
            
    # get the intersections between vertices and points interior to 1d faces
    for i in range(len(pts0)):
        for j in range(len(pts1)):
            if are_neighboors(fiber,pts0[i],pts1[j]):
                for k in range(mults[j]):
                    inner_form_tor_no_lin_rel[i][len(pts0)+sum_mults[j]+k] = +1
                    inner_form_tor_no_lin_rel[len(pts0)+sum_mults[j]+k][i] = +1
            
    # get the intersections between points interior to 1d faces
    for i in range(len(pts1)):
        for j in range(i+1,len(pts1)):
            if are_neighboors(fiber,pts1[i],pts1[j]):
                for k in range(mults[i]):
                    inner_form_tor_no_lin_rel[len(pts0)+sum_mults[i]+k][len(pts0)+sum_mults[j]+k] = 1
                    inner_form_tor_no_lin_rel[len(pts0)+sum_mults[j]+k][len(pts0)+sum_mults[i]+k] = 1               
            
    # compute the linear relations; note we are keeping order pt0, pts1      
    linear_relations = [[vector((1,0,0))*vector(divisor) for divisor in rel_pts_mult],[vector((0,1,0))*vector(divisor) for divisor in rel_pts_mult] ,[vector((0,0,1))*vector(divisor) for divisor in rel_pts_mult] ]   

    # compute the lattice of toric divisors modulo linear relations
    V = ZZ**num_divs
    linear_relations_lattice = V.submodule(span(linear_relations,ZZ))
    lattice_toric_divisors = V.quotient(linear_relations_lattice)       

    # lift the generators of V/linear_relations_lattice to V
    toric_divisors_lin_rel = [generator.lift() for generator in lattice_toric_divisors.gens()]

    # compute the inner form on these which are an integral basis of toric divisors on the K3
    inner_form_tor = matrix(toric_divisors_lin_rel)*matrix(inner_form_tor_no_lin_rel)*matrix(toric_divisors_lin_rel).transpose()
    
    return matrix (inner_form_tor)


def N_lattice(fiber, dual_fiber, vb_1d_faces, return_basis=False):
    """
    **Description:**
    Computes the Gram matrix of the N lattice of the K3 fiber.
    
    **Arguments:**
    - SageMath polyhedron object for the fiber
    - SageMath polyhedron object for the dual fiber
    - List of vertically embedded 1d faces of the fiber
    - Boolean whether to return also the basis of the N lattice.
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

    # multiplicities for VB edge interior points (one divisor component per dual-face interior pt, plus 1)
    mults = [len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts1_vb[i]])[0]))+1 for i in range(len(pts1_vb))]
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

    # setup a matrix for the inner form 
    inner_form_N_no_lin_rel = [[0 for i in range(num_divs)] for j in range(num_divs)]

    # self-intersections of the vertices
    for i in range(len(pts0)):
        inner_form_N_no_lin_rel[i][i]=2*len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i]])[0]))-2

    # get the intersections between vertices
    for i in range(len(pts0)):
        for j in range(i+1,len(pts0)):
            if are_neighboors(fiber,pts0[i],pts0[j]):
                inner_form_N_no_lin_rel[i][j] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i],pts0[j]])[0]))+1
                inner_form_N_no_lin_rel[j][i] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i],pts0[j]])[0]))+1  

    # self-intersections of the points interior to non vertically embedded 1D faces
    for i in range(len(pts1_non_vb)):
        inner_form_N_no_lin_rel[i+len(pts0)][i+len(pts0)]=-2*(len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts1_non_vb[i]])[0]))+1)    

    # intersections between vertices and pts interior to non vertically embedded 1d faces
    for i in range(len(pts0)):
        for j in range(len(pts1_non_vb)):
            if are_neighboors(fiber,pts0[i],pts1_non_vb[j]):
                inner_form_N_no_lin_rel[i][len(pts0)+j] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i],pts1_non_vb[j]])[0]))+1
                inner_form_N_no_lin_rel[len(pts0)+j][i] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i],pts1_non_vb[j]])[0]))+1
            
    # intersections pts interior to non vertically embedded 1d faces
    for i in range(len(pts1_non_vb)):
        for j in range(i+1,len(pts1_non_vb)):
            if are_neighboors(fiber, pts1_non_vb[i],pts1_non_vb[j]):
                inner_form_N_no_lin_rel[len(pts0)+i][len(pts0)+j] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts1_non_vb[i],pts1_non_vb[j]])[0]))+1
                inner_form_N_no_lin_rel[len(pts0)+j][len(pts0)+i] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts1_non_vb[i],pts1_non_vb[j]])[0]))+1       
    
    # get the self-intersections of the points interior to vertically embedded 1d faces
    for i in range(num_divs-len(pts0)-len(pts1_non_vb)):
        inner_form_N_no_lin_rel[i+len(pts0)+len(pts1_non_vb)][i+len(pts0)+len(pts1_non_vb)]=-2

    # get the intersections between vertices and points interior to vertically embedded 1d faces
    for i in range(len(pts0)):
        for j in range(len(pts1_vb)):
            if are_neighboors(fiber,pts0[i],pts1_vb[j]):
                for k in range(mults[j]):
                    inner_form_N_no_lin_rel[i][len(pts0)+len(pts1_non_vb)+sum_mults[j]+k] = 1
                    inner_form_N_no_lin_rel[len(pts0)+len(pts1_non_vb)+sum_mults[j]+k][i] = 1
    
    # get the intersections between points interior to vertically embedded 1d faces
    for i in range(len(pts1_vb)):
        for j in range(i+1,len(pts1_vb)):
            if are_neighboors(fiber,pts1_vb[i],pts1_vb[j]):
                for k in range(mults[i]):
                    inner_form_N_no_lin_rel[len(pts0)+len(pts1_non_vb)+sum_mults[i]+k][len(pts0)+len(pts1_non_vb)+sum_mults[j]+k] = 1
                    inner_form_N_no_lin_rel[len(pts0)+len(pts1_non_vb)+sum_mults[j]+k][len(pts0)+len(pts1_non_vb)+sum_mults[i]+k] = 1  

    # compute the linear relations; note we are keeping order pt0, pts1_non_vb, pts1_vb 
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

    # compute the Gram matrix in that basis
    inner_form_tor = matrix(toric_divisors_lin_rel)*matrix(inner_form_N_no_lin_rel)*matrix(toric_divisors_lin_rel).transpose()

    if not return_basis:
        return matrix(inner_form_tor)
    
    # build basis expansion matrix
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


def Gram_K3():
    """
    **Description:**
    Returns the Gram matrix of the K3 lattice.
    
    **Returns:**
    - Gram matrix of the K3 lattice
    """
    U = matrix([[0,1],[1,0]])
    E8 = matrix([[-2,1,0,0,0,0,0,0],[1,-2,1,0,0,0,0,0],[0,1,-2,1,0,0,0,0],[0,0,1,-2,1,0,0,0],[0,0,0,1,-2,1,0,1],[0,0,0,0,1,-2,1,0],[0,0,0,0,0,1,-2,0],[0,0,0,0,1,0,0,-2]])
    return block_diagonal_matrix([U,U,U,E8,E8])


def build_top_data(top, fiber):
    """
    **Description:**
    Computes the list of data associated to the top and fiber
    
    **Returns:**
    - Top polyhedron vertices list 
    - Dual top polyhedron vertices list
    - Fiber polyhedron vertices list
    - Dual fiber polyhedron vertices list
    - Intersection form matrix of the Picard toric lattice
    - Intersection form matrix of the full Picard lattice
    - Intersection form matrix of the N lattice
    - Integer h11 of the building block
    - Integer h12 of the building block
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

    # compute the hodge numbers of the building blocks
    h11 = h11_building_block(top, dual_top)
    h12 = h12_building_block(poly, dual_top, dual_fiber)

    # compute the vertex matrices
    fiber_vertices = [[int(j) for j in vert] for vert in fiber.vertices()]
    dual_fiber_vertices = [[int(j) for j in vert] for vert in dual_fiber.vertices()]
    top_vertices = [[int(j) for j in vert] for vert in top.vertices()]
    dual_top_vertices = [[int(j) for j in vert] for vert in dual_top.vertices()]

    return [top_vertices, dual_top_vertices, fiber_vertices, dual_fiber_vertices, pic_tor_lat, pic_lat, N_lat, h11, h12]
