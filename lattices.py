import numpy as np
from sage.all import *
from itertools import combinations
from tops import dual_face_interior_pts, containing_faces, are_neighboors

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


def N_lattice(fiber, dual_fiber, vb_1d_faces):
    """
    **Description:**
    Computes the N of the K3 fiber.
    
    **Arguments:**
    - SageMath polyhedron object for the fiber
    - SageMath polyhedron object for the dual fiber
    - List of vertically embedded 1d faces of the fiber
    
    **Returns:**
    - Intersection form matrix of the N lattice
    """
    pts = fiber.integral_points()
    pc = PointConfiguration(pts)
    pc0 =pc.face_interior(dim=0)
    pc1 =pc.face_interior(dim=1)
    pts0 = [pts[i] for i in pc0]
    pts1 = [pts[i] for i in pc1]

    # to capture non-toric divisors, let each pt in an edge appear as many times in rel_pts
    rel_pts_mult = [pt for pt in pts0]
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
    for pt in pts1_non_vb:
        rel_pts_mult.append(pt)
    for pt in pts1_vb:
        rel_pts_mult = rel_pts_mult + [pt for k in range(len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pt])[0]))+1)]  
    num_divs = len(rel_pts_mult)

    # make a list of multiplicities
    mults = [len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts1_vb[i]])[0]))+1 for i in range(len(pts1_vb))]
    
    # sum multiplicities to get the offset
    sum_mults = [sum(mults[0:i]) for i in range(len(pts1_vb))]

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
    linear_relations = [[vector((1,0,0))*vector(divisor) for divisor in rel_pts_mult],[vector((0,1,0))*vector(divisor) for divisor in rel_pts_mult] ,[vector((0,0,1))*vector(divisor) for divisor in rel_pts_mult] ]   

    # compute the lattice of toric divisors modulo linear relations
    V = ZZ**num_divs
    linear_relations_lattice = V.submodule(span(linear_relations,ZZ))
    lattice_toric_divisors = V.quotient(linear_relations_lattice)       

    # lift the generators of V/linear_relations_lattice to V
    toric_divisors_lin_rel = [generator.lift() for generator in lattice_toric_divisors.gens()]

    # compute the inner form on these which are an integral basis of toric divisors on the K3
    inner_form_tor = matrix(toric_divisors_lin_rel)*matrix(inner_form_N_no_lin_rel)*matrix(toric_divisors_lin_rel).transpose()
    
    return matrix(inner_form_tor)
