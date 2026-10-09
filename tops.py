import itertools
import numpy as np
from sage.all import *
from functools import partial
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor, as_completed, wait, FIRST_COMPLETED
from sage.geometry.polyhedron.ppl_lattice_polytope import LatticePolytope_PPL


def poly_is_reflexive(poly, ambient_dim):
    """
    **Description:**
    Checks whether a given polyhedron in any dimensional ambient lattice is reflexive
    
    **Arguments:**
    - poly: SageMath polyhedron object 
    - ambient_dim: dimension of the ambient lattice
    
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
    Finds all reflexive subpolyhedrons of a given dimension inside an ambient polyhedron
    
    **Arguments:**
    - ambient_poly: SageMath polyhedron object for the ambient polyhedron
    - dim: dimension of the subpolyhedrons
    
    **Returns:**
    - List of SageMath polyhedron objects for the reflexive subpolyhedrons
    """
    points = []
    for point in ambient_poly.integral_points():
        if list(point) != [0 for i in range(ambient_poly.dim())]:
            points.append(list(point))
            
    # define list of point indices tuples
    combs = list(combinations([int(j) for j in range(len(points))], int(dim))) 
    
    sub_polys, sub_poly_verts = [], []
    for comb in combs:
        # define sublattice hyperplane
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
    - fiber: SageMath polyhedron object for the 3d fiber
    - poly: SageMath polyhedron object for the 4d ambient polyhedron
    
    **Returns:**
    - SageMath polyhedron object for the transformed 3d fiber
    - SageMath polyhedron object for the transformed 4d ambient polyhedron
    - Or None if no integer transformation matrix is found
    """
    fiber_vertices = [[int(j) for j in vert] for vert in fiber.vertices()]
    poly_vertices = [[int(j) for j in vert] for vert in poly.vertices()]
    
    # define intial m0 vector
    m0 = [i for i in fiber.Hrepresentation()[0][1:]]
    
    A11, A12, A13, A14, A21, A22, A23, A24, A31, A32, A33, A34 = sympy.symbols('A11, A12, A13, A14, A21, A22, A23, A24, A31, A32, A33, A34')
    
    # detM = 1 condition
    Eqs = [sympy.Eq(A11*A22*A33*m0[3] + A11*A23*A34*m0[1] + A11*A24*A32*m0[2] - A11*A24*A33*m0[1]
                    - A11*A23*A32*m0[3] - A11*A22*A34*m0[2] - A12*A21*A33*m0[3] - A13*A21*A34*m0[1]
                    - A14*A21*A32*m0[2] + A14*A21*A33*m0[1] + A13*A21*A32*m0[3] + A12*A21*A34*m0[2]
                    + A12*A23*A31*m0[3] + A13*A24*A31*m0[1] + A14*A22*A31*m0[2] - A14*A23*A31*m0[1]
                    - A13*A22*A31*m0[3] - A12*A24*A31*m0[2] - A12*A23*A34*m0[0] - A13*A24*A32*m0[0]
                    - A14*A22*A33*m0[0] + A14*A23*A32*m0[0] + A13*A22*A34*m0[0] + A12*A24*A33*m0[0] - 1, 0)]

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
            if not (type(item) == sympy.core.numbers.Integer 
                    or type(item) == sympy.core.numbers.One 
                    or type(item) == sympy.core.numbers.NegativeOne 
                    or type(item) == sympy.core.numbers.Zero):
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

        # check that transformed fiber is reflexive and m0 is equal to (0,0,0,1)
        if poly_is_reflexive(Polyhedron(new_fiber_vertices), 4) and m0 == [0,0,0,1]:
            # transform ambient polytope points by transformation matrix
            new_poly_vertices = [list(np.matmul(np.array(M),np.array(point))) for point in poly_vertices]
            new_poly_vertices = [[int(i) for i in point] for point in new_poly_vertices]
            
            return Polyhedron(new_fiber_vertices), Polyhedron(new_poly_vertices)
        else:
            return None
    else:
        return None


def dual_top_and_fiber(top):
    """
    **Description:**
    Computes the dual top and dual fiber from a given top
    
    **Arguments:**
    - top: SageMath polyhedron object for the top
    
    **Returns:**
    - SageMath polyhedron object for the dual top
    - SageMath polyhedron object for the dual fiber
    """
    top_points = [[int(i) for i in point] for point in top.vertices()]

    poly = Polyhedron([[0,0,0,-1]]+ top_points)

    dual = poly.polar()

    dual_top_points = []
    for point in dual.integral_points():
        if np.dot(point,[0,0,0,-1]) >= 0:
            dual_top_points.append(point)
    dual_top = Polyhedron(dual_top_points)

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


def is_projecting(top, fiber):
    """
    **Description:**
    Determines whether a top is projecting
    
    **Arguments:**
    - top: SageMath polyhedron object for the top
    - fiber: SageMath polyhedron object for the fiber
    
    **Returns:**
    - 1 (0) if the polytope is (not) projecting
    """
    proj_verts = [list(vert)[:3] for vert in top.vertices()]
    fiber_points = [list(p)[:3] for p in fiber.integral_points()]
    return all(pts in fiber_points for pts in proj_verts)
    

def unique_minimal_tops(fiber):
    """
    **Description:**
    Constructs all unique minimal tops using polytope lattice automorphisms
    
    **Arguments:**
    - fiber: SageMath polyhedron object for the fiber
    
    **Returns:**
    - List of SageMath polyhedron objects for the minimal tops
    """
    P = LatticePolytope_PPL(fiber.vertices_list())
    SYM = P.lattice_automorphism_group(P.integral_points())

    vertices3d = fiber.vertices_list()
    vertices4d = [v + [0] for v in vertices3d]

    all_min_tops = []
    for orbit in SYM.orbits():
        vextra = list(orbit[0]) + [1]
        topverts = vertices4d + [vextra]
        top = Polyhedron(topverts)
        if is_projecting(top, fiber):
            all_min_tops.append(top)

    return all_min_tops


def unique_maximal_tops(fiber):
    """
    **Description:**
    Constructs all unique maximal tops from the list of unique minimal tops
    
    **Arguments:**
    - fiber: SageMath polyhedron object for the fiber
    
    **Returns:**
    - List of SageMath polyhedron objects for the maximal tops
    """
    min_tops = unique_minimal_tops(fiber.polar())    

    all_max_tops = []
    for top in min_tops:
        dual_top, _ = dual_top_and_fiber(top)

        # flip last coordinate to get maximal top
        verts = []
        for v in list(dual_top.vertices_matrix().transpose()):
            vflip = (v[0],v[1],v[2],-v[3]) 
            verts.append(vflip)
        
        all_max_tops.append(Polyhedron(verts))
        
    return all_max_tops


def build_and_check_sub_top(elem, fiber_points):
    """
    **Description:**
    Constructs subpolyhedron from given heights and check if it is a projecting top
    
    **Arguments:**
    - elem: heights for each point in the fiber
    - fiber_points: list of points in the fiber
    
    **Returns:**
    - Subpolyhedron top if it is a projecting top, else None
    """
    fiber = Polyhedron(fiber_points)

    sub_top_verts = []
    for k, h in enumerate(elem):
        pt = fiber_points[k]
        sub_top_verts.append(list(pt) + [h])
        sub_top_verts.append(list(pt) + [0])

    sub_top = Polyhedron(sub_top_verts)
    poly = Polyhedron([[0, 0, 0, -1]] + sub_top_verts)

    if is_projecting(sub_top, fiber) and poly.is_reflexive():
        return sub_top
    
    return None


# def all_sub_tops(max_top):
#     """
#     **Description:**
#     Constructs all subpolyhedron tops by scanning over all heights
    
#     **Arguments:**
#     - max_top: SageMath polyhedron object for the maximal top
    
#     **Returns:**
#     - List of SageMath polyhedrons for the subpolyhedrons
#     """
#     # create fiber polytope
#     fiber_verts = []
#     for vertex in max_top.vertices():
#         proj_vert = [vertex[0],vertex[1],vertex[2]]
#         fiber_verts.append(proj_vert)
#     fiber = Polyhedron(fiber_verts)
#     fiber_points = fiber.integral_points()

#     # work out heights
#     heights= []
#     for pt in fiber_points:
#         for i in range(1000): # arbitrary large number for max height
#             if not max_top.contains([pt[0],pt[1],pt[2],i]):
#                 heights.append([pt,i-1])
#                 break          

#     pureheights = [elem[1] for elem in heights]
    
#     # scan over subpolytopes and check if they are tops
#     scan_space = itertools.product(*[list(range(j+1)) for j in pureheights])
#     sub_tops = []

#     for elem in scan_space:
#         result = build_and_check_sub_top(elem, fiber_points=fiber_points)
#         if result is not None:
#             sub_tops.append(result)
            
#     return sub_tops 


def all_sub_tops(max_top, workers=None, batch_size=256):
    """
    **Description:**
    Constructs all subpolyhedron tops by scanning over all heights
    
    **Arguments:**
    - max_top: SageMath polyhedron object for the maximal top
    - workers: number of worker processes for parallel processing (default: None, which uses all available CPUs)
    - batch_size: number of height tuples to process in each batch (default: 256)
    
    **Returns:**
    - List of SageMath polyhedrons for the subpolyhedrons
    """
    if workers is None:
        cpu_count = getattr(os, "process_cpu_count", os.cpu_count)
        workers = cpu_count() or 1
        if hasattr(os, "sched_getaffinity"):
            workers = min(workers, len(os.sched_getaffinity(0)))
    if workers < 1 or batch_size < 1:
        raise ValueError("workers and batch_size must be positive integers")

    fiber = Polyhedron([list(vertex)[:3] for vertex in max_top.vertices()])
    fiber_points = fiber.integral_points()

    # A vertex height bounds every point's height, avoiding an arbitrary cutoff.
    upper_height = int(floor(max(vertex[3] for vertex in max_top.vertices())))
    pureheights = []
    for pt in fiber_points:
        for height in range(upper_height + 2):
            if not max_top.contains(list(pt) + [height]):
                pureheights.append(height - 1)
                break

    scan_size = 1
    for height in pureheights:
        scan_size *= height + 1
    scan_space = itertools.product(*(range(height + 1) for height in pureheights))
    check_sub_top = partial(build_and_check_sub_top, fiber_points=fiber_points)
    sub_tops = set()

    with ProcessPoolExecutor(max_workers=workers) as executor:
        pending = set()
        exhausted = False
        while pending or not exhausted:
            while not exhausted and len(pending) < 2 * workers:
                batch = tuple(itertools.islice(scan_space, batch_size))
                if not batch:
                    exhausted = True
                    break
                pending.add(executor.submit(list, map(check_sub_top, batch)))
            if pending:
                completed, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in completed:
                    results = future.result()
                    sub_tops.update(top for top in results if top is not None)

    return Set(sub_tops)


def fibre_automorphism_matrices(fiber):
    """
    **Description:**
    Computes the matrix representations of the automorphism group of a given 3d fibre polyhedron.
        
    **Arguments:**
    - poly: SageMath polyhedron object of the 3d fibre
        
    **Returns:**
    - List of 3x3 matrices representing the automorphism group of the fibre
    """ 
    P = LatticePolytope_PPL(fiber.vertices_list())
    G = P.lattice_automorphism_group(P.integral_points())
    points = [vector(ZZ, p) for p in P.integral_points()]

    # find three linearly independent points
    basis_found = False
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            for k in range(j + 1, len(points)):

                B = matrix(ZZ, [
                    points[i],
                    points[j],
                    points[k]
                ])

                if B.det() != 0:
                    basis_found = True
                    break

            if basis_found:
                break

        if basis_found:
            break

    if not basis_found:
        raise ValueError("Could not find three linearly independent fibre points.")

    matrices_set = set() # use a set to remove repeated matrices
    for g in G:

        # iages of the three basis points
        B_image = matrix(ZZ, [
            vector(ZZ, g(points[i])),
            vector(ZZ, g(points[j])),
            vector(ZZ, g(points[k]))
        ])

        # recover A from B A^T = B_image
        A = (B.inverse() * B_image).transpose()

        # check A is an integral unimodular matrix
        if not all(x in ZZ for x in A.list()):
            continue

        if abs(A.det()) != 1:
            continue

        # verify that A agrees with g on all integral points
        if not all(A * p == vector(ZZ, g(p)) for p in points):
            continue

        matrices_set.add(tuple(A.list()))

    matrices = [matrix(ZZ, 3, 3, A_tuple) for A_tuple in matrices_set]
    return matrices


def tops_equivalent(top1, top2, G_matrices):
    """
    **Description:**
    Check whether two 4D tops are equivalent under action of the lattice
    automorphism group G of the common 3d fibre.

    The automorphism acts on the first three coordinates (x,y,z)
    and leaves the fourth coordinate (height) unchanged.
        
    **Arguments:**
    - top1: SageMath polyhedron object of the first top
    - top2: SageMath polyhedron object of the second top
    - G_matrices: List of 3x3 matrices representing the automorphism group of the fibre
        
    **Returns:**
    - True if the two tops are equivalent, False otherwise
    """ 
    V_top1 = set(tuple(v) for v in top1.vertices())
    V_top2 = set(tuple(v) for v in top2.vertices())

    # Necessary condition
    if len(V_top1) != len(V_top2):
        return False

    for A in G_matrices:
        image = set()
        for v in V_top1:
            x = vector(ZZ, v[:3])
            h = v[3]
            image.add(tuple(A * x) + (h,))

        if image == V_top2:
            return True

    return False


def all_unique_tops_over(fiber, inner_workers=None):
    """
    **Description:**
    Constructs all tops without redundancies for a given K3 3d reflexive polytope.
    
    **Arguments:**
    - fiber: SageMath polyhedron object for the fiber
    - inner_workers: number of worker processes for parallel processing (default: None, which uses all available CPUs)
    
    **Returns:**
    - List of SageMath polyhedrons for the tops.
    """
    max_tops = unique_maximal_tops(fiber)
    tops_over = []
    for max_top in max_tops:
        sub_tops = all_sub_tops(max_top, workers=inner_workers)
        tops_over.append(max_top)
        tops_over.extend(sub_tops)

    all_tops = Set(tops_over)

    Aut_F = fibre_automorphism_matrices(fiber)

    unique_tops = []
    for top1 in all_tops:
        if not any(tops_equivalent(top1, top2, Aut_F) for top2 in unique_tops):
            unique_tops.append(top1)

    return Set(unique_tops) 


def vb_1d_faces_and_dual(top, dual_top, fiber, dual_fiber):
    """ 
    **Description:**
    Computes the 1d vertically embedded faces of the fiber and the dual 
    non vertically embedded 1d faces in the dual fiber
    
    **Arguments:**
    - top: SageMath polyhedron object for the top
    - dual_top: SageMath polyhedron object for the dual top
    - fiber: SageMath polyhedron object for the fiber
    - dual_fiber: SageMath polyhedron object for the dual fiber
    
    **Returns:**
    - List of SageMath polyhedron faces for the vertically embedded 1d faces of the fiber
    - List of SageMath polyhedron faces for the dual 1d faces in the dual fiber
    """ 

    # check whether 1d face lies inside a 3d cone in the normal fan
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
    Determines on which 0d and 1d faces of a polyhedron a set of given points sits on
    
    **Arguments:**
    - poly: SageMath polyhedron object
    - points: list of points
    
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
    - poly: SageMath polyhedron object
    - point1: first point
    - point2: second point
    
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
    

def dual_face_interior_pts(dual_poly, face):
    """ 
    **Description:**
    Computes the interior points on the dual face of a given face
    
    **Arguments:**
    - dual_poly: SageMath polyhedron object for dual polyhedron 
    - face: SageMath polyhedron face object for the face of the fiber 
    
    **Returns:**
    - List of interior points in the dual face in the dual fiber
    """
    ambient_dim = dual_poly.ambient_dim()

    def lift(pt):
        coords = list(pt)
        if len(coords) < ambient_dim:
            coords += [0] * (ambient_dim - len(coords))
        return vector(coords)

    face_points = [lift(p) for p in Polyhedron(face).integral_points()]

    dual_poly_points = [lift(p) for p in dual_poly.integral_points()]

    dual_face_points = [
        dp for dp in dual_poly_points
        if all(dp * fp == -1 for fp in face_points)
    ]
    dual_face = Polyhedron(dual_face_points)

    dual_face_interior_points = [p for p in dual_poly_points if dual_face.relative_interior_contains(p)]

    return dual_face_interior_points


def lstar(face):
    """ 
    **Description:**
    Computes the number of lattice points in relative interior of a given face
    
    **Arguments:**
    - face: SageMath polyhedron face object 
    
    **Returns:**
    - Integer count for the number of interior lattice points
    """ 
    F = face.as_polyhedron()
    pts = {tuple(p) for p in F.integral_points()}
    
    if F.dim() == 0:
        return len(pts)

    boundary = set()
    for f in F.faces(F.dim() - 1):
        boundary |= {tuple(p) for p in f.as_polyhedron().integral_points()}

    return len(pts - boundary)


def minimizing_vertices(poly, point):
    """
    **Description:**
    Computes the vertices of a given polyhedron on which the inner product 
    with a given point is minimal
    
    **Arguments:**
    - poly: SageMath polyhedron object
    - point: lattice point
    
    **Returns:**
    - Set of minimal vertices
    """ 
    verts = [v for v in poly.vertices_list()] 
    vals = [np.dot(np.array(v), np.array(point)) for v in verts]
    mn = min(vals)
    return frozenset(tuple(v) for v, val in zip(verts, vals) if val == mn)


def normal_cone_lstar(theta, dual_top, top):
    """ 
    **Description:**
    Computes the number of interior lattice points in the normal cone 
    of a given face of the dual top
    
    **Arguments:**
    - theta: SageMath polyhedron face object for the face of the dual top
    - dual_top: SageMath polyhedron object for the dual top
    - top: SageMath polyhedron object for the top
    
    **Returns:**
    - Integer count for the number of interior lattice points in the normal cone
    """ 
    nu0 = [0, 0, 0, -1]

    theta_key = frozenset(tuple(v) for v in theta.vertices()) 
    pts = {tuple(p) for p in top.integral_points()}
    pts.add(tuple(nu0))

    count = 0
    for p in pts:
        if minimizing_vertices(dual_top, p) == theta_key:
            count += 1
            
    return count
