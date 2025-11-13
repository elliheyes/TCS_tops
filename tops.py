import numpy as np
from sage.all import *
from itertools import combinations


def poly_is_reflexive(poly, ambient_dim):
    """
    **Description:**
    Checks whether a given polyhedron in any dimensional lattice is reflexive.
    
    **Arguments:**
    - SageMath polyhedron object 
    - Dimension of the ambient lattice
    
    **Returns:**
    - 1 (0) if the polyhedron is (not) reflexive
    """
    
    # check if subpolyhedron contains the origin as an interior point
    if poly.interior_contains([0 for i in range(ambient_dim)]):
        # check if all hyperplanes lie at a distance 1 from the origin
        for i in range(1,len(poly.Hrepresentation())):
            if poly.Hrepresentation()[i][0] != 1:
                return False
        return True
    else:
        return False

    
def find_reflexive_sub_polys(ambient_poly, dim):
    """
    **Description:**
    Finds all reflexive subpolyhedrons of a given dimension.
    
    **Arguments:**
    - SageMath polyhedron object 
    - Dimension of the subpolyhedrons
    
    **Returns:**
    - List of SageMath polyhedron objects for the reflexive subpolyhedrons
    """
    
    # get the full list of points of the polyhedron (not including the origin)
    points = []
    for point in ambient_poly.integral_points():
        if list(point) != [0 for i in range(ambient_poly.dim())]:
            points.append(list(point))
            
    # get the list point indices tuples
    combs = list(combinations([int(j) for j in range(len(points))], int(dim))) 
    
    sub_polys, sub_poly_verts = [], []
    for comb in combs:
        # get sublattice hyperplane
        sublattice = [points[i] for i in comb]
        hyper = Polyhedron(sublattice).Hrepresentation()[0]
        
        # get points of ambient polyhedron that intersect sublattice hyperplane 
        sub_poly_points = []
        for point in points:
            if np.dot(list(hyper[1:]),[int(i) for i in point]) + hyper[0] == 0:
                sub_poly_points.append(point)
        sub_poly = Polyhedron(sub_poly_points)
     
        # check dimension and reflexivity of subpolyhedron
        if sub_poly.dim() == dim:
            if poly_is_reflexive(sub_poly, ambient_poly.dim()):
                vertices = [[i for i in point] for point in sub_poly.vertices()]
                if not vertices in sub_poly_verts:
                    sub_polys.append(sub_poly)
                    sub_poly_verts.append(vertices)
    
    return sub_polys


def transform_fiber(fiber, poly):
    """
    **Description:**
    Transforms 3d subpolyhedron fiber so that normal vector m0 is [0,0,0,1]
    
    **Arguments:**
    - SageMath polyhedron object for the 3d fiber
    - SageMath polyhedron object for the 4d ambient polyhedron
    
    **Returns:**
    - SageMath polyhedron object for the transformed 3d fiber
    - SageMath polyhedron object for the transformed 4d ambient polyhedron
    - Or None if no integer transformation matrix is found
    """
    # define vertices lists
    fiber_vertices = [[int(j) for j in vert] for vert in fiber.vertices()]
    poly_vertices = [[int(j) for j in vert] for vert in poly.vertices()]
    
    # define intial m0 vector
    m0 = [i for i in fiber.Hrepresentation()[0][1:]]
    
    # define varables and determinant equation 
    A11, A12, A13, A14, A21, A22, A23, A24, A31, A32, A33, A34 = sympy.symbols('A11, A12, A13, A14, A21, A22, A23, A24, A31, A32, A33, A34')
    Eqs = [sympy.Eq(A11*A22*A33*m0[3] + A11*A23*A34*m0[1] + A11*A24*A32*m0[2] - A11*A24*A33*m0[1] - A11*A23*A32*m0[3] - A11*A22*A34*m0[2] - A12*A21*A33*m0[3] - A13*A21*A34*m0[1] - A14*A21*A32*m0[2] + A14*A21*A33*m0[1] + A13*A21*A32*m0[3] + A12*A21*A34*m0[2] + A12*A23*A31*m0[3] + A13*A24*A31*m0[1] + A14*A22*A31*m0[2] - A14*A23*A31*m0[1] - A13*A22*A31*m0[3] - A12*A24*A31*m0[2] - A12*A23*A34*m0[0] - A13*A24*A32*m0[0] - A14*A22*A33*m0[0] + A14*A23*A32*m0[0] + A13*A22*A34*m0[0] + A12*A24*A33*m0[0] - 1, 0)] # detM = 1 condition

    # solve 
    output = sympy.solvers.solve(Eqs, [A11, A12, A13, A14, A21, A22, A23, A24, A31, A32, A33, A34], dict=True) 

    # randomly assign values for independent variables until integer transformation matrix is found  
    solved = False
    num_tries = 0
    while not solved or num_tries > 100:
        M = sympy.Matrix([[A11,A12,A13,A14],[A21,A22,A23,A24],[A31,A32,A33,A34],[m0[0],m0[1],m0[2],m0[3]]])

        # substitute expressions for dependent variables 
        for A in output[0].keys(): 
            M = M.subs({A:output[0][A]}) 

        # randomly assign values for independent variables 
        for A in [A11, A12, A13, A14, A21, A22, A23, A24, A31, A32, A33, A34]:
            if not A in output[0].keys():
                M = M.subs({A:random.randint(-2, 2)}) 

        # check if there are any infinities
        infin = False
        for item in list(M):
            if not (type(item) == sympy.core.numbers.Integer or type(item) == sympy.core.numbers.One or type(item) == sympy.core.numbers.NegativeOne or type(item) == sympy.core.numbers.Zero):
                infin = True
                break

        if not infin:
            solved = True

        num_tries += 1

    if solved:
        # transform fiber points by transformation matrix
        new_fiber_vertices = [list(np.matmul(np.array(M),np.array(point))) for point in fiber_vertices]
        new_fiber_vertices = [[int(i) for i in point] for point in new_fiber_vertices]

        # get new m0 vector
        m0 = [j for j in Polyhedron(new_fiber_vertices).Hrepresentation()[0][1:]]

        # check that transformed fiber is reflexive
        if poly_is_reflexive(Polyhedron(new_fiber_vertices), 4) and m0 == [0,0,0,1]:
            # transform ambient polytope points by transformation matrix
            new_poly_vertices = [list(np.matmul(np.array(M),np.array(point))) for point in poly_vertices]
            new_poly_vertices = [[int(i) for i in point] for point in new_poly_vertices]
            
            return Polyhedron(new_fiber_vertices), Polyhedron(new_poly_vertices)
        else:
            return None

    else:
        return None
    

def is_projecting(top, fiber):
    """
    **Description:**
    Determines whether a top is projecting.
    
    **Arguments:**
    - SageMath polyhedron object for the top
    - SageMath polyhedron object for the fiber
    
    **Returns:**
    - 1 (0) if the polytope is (not) projecting
    """
    # get the list of top vertices projected onto the fiber
    proj_verts = []
    for vertex in [list(vert) for vert in top.vertices()]:
        proj_verts.append([vertex[0],vertex[1],vertex[2]])
     
    # get the list of fiber points
    fiber_points = []
    for point in [list(p) for p in fiber.integral_points()]:
        fiber_points.append([point[0],point[1],point[2]])
    
    return all(pts in fiber_points for pts in proj_verts)
    

def dual_top_and_fiber(top):
    """
    **Description:**
    Computes dual top and dual fiber of a given top and fiber pair.
    
    **Arguments:**
    - SageMath polyhedron object for the top
    
    **Returns:**
    - SageMath polyhedron object for the dual top
    - SageMath polyhedron object for the dual fiber
    """
    # define the list of top points
    top_points = [[int(i) for i in point] for point in top.integral_points()]

    # define the reflexive polytope from the top by adding v0=[0,0,0,-1]
    poly = Polyhedron([[0,0,0,-1]]+ top_points)

    # get the dual reflexive polytope
    dual = poly.polar()

    # define the dual top by taking the points of the dual reflexive polytope
    dual_top_points = []
    for point in dual.integral_points():
        if np.dot(point,[0,0,0,-1]) >= 0:
            dual_top_points.append(point)
    dual_top = Polyhedron(dual_top_points)


    # get the dual fiber from the dual reflexive polytope
    dual_fiber_points = []
    for point1 in dual.integral_points():
        test = True
        if np.dot(point1,[0,0,0,-1]) != 0:
            test = False
        else:
            for point2 in poly.integral_points():
                if np.dot(point1,point2) < -1:
                    test = False
                    break
        if test:
            dual_fiber_points.append(point1)
    dual_fiber = Polyhedron(dual_fiber_points)

    return dual_top, dual_fiber


def vb_1d_faces_and_dual(top, dual_top, fiber, dual_fiber):
    """ 
    **Description:**
    Computes the 1d vertically embedded faces of the fiber and the dual 
    non vertically embedded 1d faces in the dual fiber.
    
    **Arguments:**
    - SageMath polyhedron object for the top
    - SageMath polyhedron object for the dual top
    - SageMath polyhedron object for the fiber
    - SageMath polyhedron object for the dual fiber
    
    **Returns:**
    - List of SageMath polyhedron faces for the vertically embedded 1d faces of the fiber
    - List of SageMath polyhedron faces for the dual 1d faces in the dual fiber
    """ 

    ## version 1 checking vertically embedded condition explicity           
            
    # # get the list of 2d vertical faces in the top      
    # v_2d_faces = []
    # for face in top.faces(2):
    #     hyper = face.Hrepresentation()
    #     # check if the face is orthogonal to the subpolytope fiber
    #     orthog = True
    #     for eq in hyper:
    #         if isinstance(eq, sage.geometry.polyhedron.representation.Equation):
    #             if np.dot(list(eq[1:]),[0,0,0,1]) != 0:
    #                 orthog = False
    #                 break
    #     if orthog:
    #         v_2d_faces.append(face)
    
    # # get the list of vertically embedded 1d faces of the fiber    
    # vb_1d_faces = []
    # for face1 in fiber.faces(1):
    #     face1_points = [[i for i in point] for point in face1.integral_points()]
    #     vb = False
    #     for face2 in v_2d_faces:
    #         face2_boundary_points = [[i for i in point] for point in LatticePolytope(face2.vertices()).boundary_points()]
    #         if np.array([point in face2_boundary_points for point in face1_points]).all():
    #             vb = True
    #     if vb:
    #         vb_1d_faces.append(face1)

    ## version 2 checking whether 1d face lies inside a 3d cone in the normal fan
    NF = NormalFan(dual_top)
    vb_1d_faces = []
    for face in fiber.faces(1):
        v = [face.vertices()[0][j] + face.vertices()[1][j] for j in range(3)]
        v.append(0)
        for cone in NF.cones(3):
            if cone.relative_interior_contains(vector(v)):
                vb_1d_faces.append(Polyhedron(face))

    # get the list of dual non vertically embedded 1d faces of the dual fiber
    dual_non_vb_1d_faces = []
    for face in vb_1d_faces:
        face_vertices = [vector([i for i in point]+[0]) for point in face.vertices()]
        dual_face_points = []
        for point1 in dual_fiber.integral_points():
            if all(face_vertices[i]*point1==-1 for i in range(len(face_vertices))):
                dual_face_points.append(point1)
        dual_face = Polyhedron(dual_face_points)
        dual_non_vb_1d_faces.append(dual_face)
    
    return vb_1d_faces, dual_non_vb_1d_faces


def containing_faces(poly, points):
    """
    **Description:**
    Determines on which 0d and 1d faces of a polyhedron a set of given points sits on.
    
    **Arguments:**
    - SageMath polyhedron object
    - A list of points
    
    **Returns:**
    - A list polyhedron face objects
    """
    faces = list()
    for face in poly.faces(0):
        if all(Polyhedron(face).contains(point) for point in points):
            faces.append(face)
    for face in poly.faces(1):
        if all(Polyhedron(face).contains(point) for point in points):
            faces.append(face)  
    return faces


def are_neighboors(poly, point1, point2):
    """
    **Description:**
    Determines whether two given points are neighbourse along an edge of the given polyhedron
    
    **Arguments:**
    - SageMath polyhedron object
    - Point1
    - Point2 
    
    **Returns:**
    - 1 (0) if the points are (not) neighbours
    """
    if containing_faces(poly,[point1,point2]) != []:
        if len(Polyhedron(vertices = [point1,point2]).integral_points()) == 2:
            return true
        else:
            return false    
    else:
        return false
    

def dual_face_interior_pts(dual_fiber, face):
    """ 
    **Description:**
    Computes the interior points on the dual face of a given face.
    
    **Arguments:**
    - SageMath polyhedron object for dual fiber 
    - SageMath polyhedron face object for the face of the fiber 
    
    **Returns:**
    - The list of interior points in the dual face in the dual fiber
    """
    # define the list of points in the face
    face_points = Polyhedron(face).integral_points()

    # get list of points on fiber and dual fiber
    dual_fiber_points = dual_fiber.integral_points()

    # get points of dual face
    dual_face_points = []
    for dual_point in dual_fiber_points:
        if all(vector(dual_point)*vector(face_point) == -1 for face_point in face_points):
            dual_face_points.append(dual_point)
    
    # define dual face
    dual_face = Polyhedron(dual_face_points)  
    
    # get list of interior points
    dual_face_interior_points = []
    for point in dual_fiber_points:
        if dual_face.relative_interior_contains(point):
            dual_face_interior_points.append(point)
               
    return dual_face_interior_points


def h11_building_block(top, dual_top):
    """
    **Description:**
    Computes h11 of the building block.
    
    **Arguments:**
    - SageMath polyhedron object for the top
    - SageMath polyhedron object for the dual top
    
    **Returns:**
    - h11 integer value
    """
    h11 = -4 + len(dual_top.faces(3))

    for cone in NormalFan(dual_top).cones(2):
        point_sum = 0
        for point in top.integral_points():
            if cone.relative_interior_contains(point):
                point_sum += 1
        h11 += point_sum

    for i in range(len(dual_top.faces(1))):
        cone = NormalFan(dual_top).cones(3)[i]
        rays = [[int(i) for i in ray] for ray in cone.rays()]

        # determine the corresponding face to cone in the normal fan
        face_points = []
        for point in dual_top.integral_points():
            test = True
            for ray in rays:
                if np.dot([int(i) for i in point],ray) < 0:
                    test = False
                    break
            if test:
                face_points.append(point)

        face = Polyhedron(face_points)
        point_sum_1 = 0
        for point in dual_top.integral_points():
            if face.relative_interior_contains(point):
                point_sum_1 += 1

        point_sum_2 = 0
        for point in top.integral_points():
            if cone.relative_interior_contains(point):
                point_sum_2 += 1
        h11 += (point_sum_1 + 1) * point_sum_2

    return h11
    

def h12_building_block(poly, dual_top, dual_fiber):
    """
    **Description:**
    Computes h11 of the building block.
    
    **Arguments:**
    - SageMath polyhedron object for the ambient polytope
    - SageMath polyhedron object for the dual top
    - SageMath polyhedron object for the dual fiber
    
    **Returns:**
    - h12 integer value
    """
    h12 = len(dual_top.integral_points()) - len(dual_fiber.integral_points())

    for face in dual_top.faces(2):
        F = Polyhedron(face.vertices())
        cone = Cone(face.vertices())
        point_sum_1 = 0
        for point in dual_top.integral_points():
            if F.relative_interior_contains(point):
                point_sum_1 += 1
        point_sum_2 = 0
        for point in poly.integral_points():
            if cone.relative_interior_contains(point):
                point_sum_2 += 1
        h12 += point_sum_1*point_sum_2

    for face in dual_top.faces(3):
        h12 -= len(LatticePolytope([[int(i) for i in vert] for vert in face.vertices()]).interior_points())

    return h12