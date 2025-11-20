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
 

def pic_tor(fiber, dual_fiber):

    pts = fiber.integral_points()
    pc = PointConfiguration(pts)
    pc0 =pc.face_interior(dim=0) # vertices
    pc1 =pc.face_interior(dim=1) # points interior to 1D faces
    pts0 = [pts[i] for i in pc0]
    pts1 = [pts[i] for i in pc1]
    rel_pts = pts0 + pts1
    len_rel_pts = len(pc0) + len(pc1)
    
    # initialise a matrix for the inner form of toric divisors
    inner_form_tor_no_lin_rel = [[0 for i in range(len(rel_pts))] for j in range(len(rel_pts))]

    # self-intersections of the vertices
    for i in range(len(pts0)):
        inner_form_tor_no_lin_rel[i][i]=2*len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i]])[0]))-2

    # self-intersections of the points interior to 1D faces
    for i in range(len(pts1)):
        inner_form_tor_no_lin_rel[i+len(pts0)][i+len(pts0)]=-2*(len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts1[i]])[0]))+1)    

    # intersections between vertices
    for i in range(len(pts0)):
        for j in range(i):
            if are_neighboors(fiber,pts0[i],pts0[j]):
                inner_form_tor_no_lin_rel[i][j] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i],pts0[j]])[0]))+1
                inner_form_tor_no_lin_rel[j][i] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i],pts0[j]])[0]))+1  
            
    # intersections between vertices and pts on edges
    for i in range(len(pts0)):
        for j in range(len(pts1)):
            if are_neighboors(fiber,pts0[i],pts1[j]):
                inner_form_tor_no_lin_rel[i][len(pts0)+j] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i],pts1[j]])[0]))+1
                inner_form_tor_no_lin_rel[len(pts0)+j][i] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts0[i],pts1[j]])[0]))+1
            
    # intersections pts on edges
    for i in range(len(pts1)):
        for j in range(len(pts1)):
            if are_neighboors(fiber, pts1[i],pts1[j]):
                inner_form_tor_no_lin_rel[len(pts0)+i][len(pts0)+j] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts1[i],pts1[j]])[0]))+1
                inner_form_tor_no_lin_rel[len(pts0)+j][len(pts0)+i] =len(dual_face_interior_pts(dual_fiber,containing_faces(fiber,[pts1[i],pts1[j]])[0]))+1       
            
    # compute the linear relations; note we are keeping order pt0,pts1       
    linear_relations = [[vector((1,0,0))*vector(divisor) for divisor in rel_pts],[vector((0,1,0))*vector(divisor) for divisor in rel_pts] ,[vector((0,0,1))*vector(divisor) for divisor in rel_pts] ]   

    # the lattice of toric divisors modulo linear relations
    V = ZZ**len(rel_pts)
    linear_relations_lattice = V.submodule(span(linear_relations,ZZ))
    lattice_toric_divisors = V.quotient(linear_relations_lattice)       

    # now we lift the generators of V/linear_relations_lattice to V
    toric_divisors_lin_rel = [generator.lift() for generator in lattice_toric_divisors.gens()]

    # finally, we compute the inner form on these 
    inner_form_tor = matrix(toric_divisors_lin_rel)*matrix(inner_form_tor_no_lin_rel)*matrix(toric_divisors_lin_rel).transpose()
    
    return list(inner_form_tor)


def N_lattice(rankN, pic_tor, fiber, dual_fiber, vb_1d_faces, dual_non_vb_1d_faces):
    """
    **Description:**
    Computes the N lattice of the K3 fiber.
    
    **Arguments:**
    - Rank of N lattice
    - Picard toric lattice intersection form matrix 
    - SageMath polyhedron object for the fiber
    - SageMath polyhedron object for the dual fiber
    - List of vertically embedded 1d faces of the fiber
    - List of dual non vertically embedded 1d faces the dual fiber
    
    **Returns:**
    - Intersection form matrix of the N lattice
    """
    # initialise the N lattice
    N = [[0 for i in range(rankN)] for j in range(rankN)]

    print('N lattice: initialized', N)
    
    # add contributions from the Picard toric lattice
    for i in range(len(pic_tor)):
        for j in range(len(pic_tor)):
            N[i][j] = pic_tor[i][j]

    print('N lattice: pic added', N)

    # add additional non toric contributions
    index = len(pic_tor)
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
        if point_sum_1*point_sum_2 != 0:
            A = -CartanMatrix(['A', point_sum_1]) #swapped sign
            for j in range(point_sum_2):
                for k in range(point_sum_1):
                    for l in range(point_sum_1):
                        N[index+k][index+l] = A[k][l]
                index += point_sum_1
    
    print('N lattice: non-toric added', N)
    
    return N