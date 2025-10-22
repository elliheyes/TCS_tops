import warnings
import numpy as np
from sage.all import *
from flint import fmpz_mat
from itertools import combinations


def poly_is_reflexive(poly, ambient_dim):
    """
    
    **Description:**
    Checks whether a given polytope in any dimensional lattice is reflexive.
    
    **Arguments:**
    - SageMath Lattice Polytope object 
    - dimension of the ambient lattice
    
    **Returns:**
    - 1 (0) if the polytope is (not) reflexive
    
    """
    
    # check if subpolytope contains the origin as an interior point
    poly_interior_points = [[i for i in point] for point in poly.interior_points()]
    if [0 for i in range(ambient_dim)] in poly_interior_points:
        # check if all hyperplanes lie at a distance 1 from the origin
        poly_points = [[i for i in point] for point in poly.points()]
        polyhedron = Polyhedron(poly_points)
        for i in range(1,len(polyhedron.Hrepresentation())):
            if polyhedron.Hrepresentation()[i][0] != 1:
                return False
        return True
    else:
        return False

    
def find_reflexive_sub_polys(ambient_poly, dim):
    """
    
    **Description:**
    Finds all reflexive subpolytopes of a given dimension.
    
    **Arguments:**
    - SageMath Lattice Polytope object 
    - dimension of the subpolytopes
    
    **Returns:**
    - list of SageMath LatticePolytope objects for the reflexive subpolytopes
    
    """
    
    # get the full list of points of the polytope (not including the origin)
    points = []
    for point in ambient_poly.points():
        if list(point) != [0 for i in range(ambient_poly.dim())]:
            points.append(list(point))
            
    # get the list point indices tuples
    combs = list(combinations([int(j) for j in range(len(points))], int(dim))) 
    
    sub_polys, sub_poly_verts = [], []
    for comb in combs:
        # get sublattice hyperplane
        sublattice = [points[i] for i in comb]
        hyper = Polyhedron(sublattice).Hrepresentation()[0]
        
        # get points of ambient polytope that intersect sublattice hyperplane 
        sub_poly_points = []
        for point in points:
            if np.dot(list(hyper[1:]),[int(i) for i in point]) + hyper[0] == 0:
                sub_poly_points.append(point)
        sub_poly = LatticePolytope(sub_poly_points)
     
        # check dimension and reflexivity of subpolytope
        if sub_poly.dim() == dim:
            if poly_is_reflexive(sub_poly, ambient_poly.dim()):
                vertices = [[i for i in point] for point in sub_poly.vertices()]
                if not vertices in sub_poly_verts:
                    sub_polys.append(sub_poly)
                    sub_poly_verts.append(vertices)
    
    return sub_polys


def is_projecting(top, fiber):
    """
    
    **Description:**
    Determines whether a top is projecting.
    
    **Arguments:**
    - SageMath Lattice Polytope object for the top
    - SageMath Lattice Polytope object for the fiber
    
    **Returns:**
    - 1 (0) if the polytope is (not) projecting
    
    """
    # get the list of top vertices projected onto the fiber
    proj_verts = []
    for vertex in [list(vert) for vert in top.vertices()]:
        proj_verts.append([vertex[0],vertex[1],vertex[2]])
     
    # get the list of fiber points
    fiber_points = []
    for point in [list(p) for p in fiber.points()]:
        fiber_points.append([point[0],point[1],point[2]])
    
    return all(pts in fiber_points for pts in proj_verts)


def transform_fiber(fiber, poly):
    """
        
    **Description:**
    Transforms 3d subpolytope fiber so that normal vector m0 is [0,0,0,1]
    
    **Arguments:**
    - SageMath Lattice Polytope object for the fiber
    - SageMath Lattice Polytope object for the ambient 4d polytope
    
    **Returns:**
    - SageMath Lattice Polytope object for the transformed fiber
    - SageMath Lattice Polytope object for the transformed ambient 4d polytope
    
    """
    # define vertices lists
    fiber_vertices = [[int(j) for j in vert] for vert in fiber.vertices()]
    poly_vertices = [[int(j) for j in vert] for vert in poly.vertices()]
    
    # define intial m0 vector
    m0 = [i for i in Polyhedron(fiber_vertices).Hrepresentation()[0][1:]]
    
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
        if poly_is_reflexive(LatticePolytope(new_fiber_vertices), 4) and m0 == [0,0,0,1]:
            # transform ambient polytope points by transformation matrix
            new_poly_vertices = [list(np.matmul(np.array(M),np.array(point))) for point in poly_vertices]
            new_poly_vertices = [[int(i) for i in point] for point in new_poly_vertices]
            
            return LatticePolytope(new_fiber_vertices), LatticePolytope(new_poly_vertices)
        else:
            return None

    else:
        return None

    
def h11_building_block(top, dual_top):
    """
    
    **Description:**
    Computes h11 of the building block.
    
    **Arguments:**
    - SageMath Lattice Polytope object for the top
    - SageMath Lattice Polytope object for the dual top
    
    **Returns:**
    - h11 integer value
    
    """
    h11 = -4 + len(dual_top.faces(3))

    for cone in NormalFan(dual_top).cones(2):
        point_sum = 0
        for point in top.points():
            if cone.relative_interior_contains(point):
                point_sum += 1
        h11 += point_sum

    for i in range(len(dual_top.faces(1))):
        cone = NormalFan(dual_top).cones(3)[i]
        rays = [[int(i) for i in ray] for ray in cone.rays()]

        # determine the corresponding face to cone in the normal fan
        face_points = []
        for point in dual_top.points():
            test = True
            for ray in rays:
                if np.dot([int(i) for i in point],ray) < 0:
                    test = False
                    break
            if test:
                face_points.append(point)

        face = Polyhedron(face_points)
        point_sum_1 = 0
        for point in dual_top.points():
            if face.relative_interior_contains(point):
                point_sum_1 += 1

        point_sum_2 = 0
        for point in top.points():
            if cone.relative_interior_contains(point):
                point_sum_2 += 1
        h11 += (point_sum_1 + 1) * point_sum_2

    return h11
    

def h12_building_block(poly, dual_top, dual_fiber):
    """
        
    **Description:**
    Computes h11 of the building block.
    
    **Arguments:**
    - SageMath Lattice Polytope object for the ambient polytope
    - SageMath Lattice Polytope object for the dual top
    
    **Returns:**
    - h12 integer value
    
    """
    h12 = len(dual_top.points()) - len(dual_fiber.points())

    for face in dual_top.faces(2):
        F = Polyhedron(face.points())
        cone = Cone(face.points())
        point_sum_1 = 0
        for point in dual_top.points():
            if F.relative_interior_contains(point):
                point_sum_1 += 1
        point_sum_2 = 0
        for point in poly.points():
            if cone.relative_interior_contains(point):
                point_sum_2 += 1
        h12 += point_sum_1*point_sum_2

    for face in dual_top.faces(3):
        h12 -= (len(face.interior_points()))

    return h12


def vb_1d_faces_and_dual(top, fiber, dual_fiber):
    """
        
    **Description:**
    Computes the 1d vertically embedded faces of the fiber and 
    the dual 1d faces in the dual fiber.
    
    **Arguments:**
    - SageMath Lattice Polytope object for the top
    - SageMath Lattice Polytope object for the fiber
    - SageMath Lattice Polytope object for the dual fiber
    
    **Returns:**
    - list of SageMath faces for the vertically embedded 1d faces of the fiber
    - list of SageMath faces for the dual 1d faces in the dual fiber
    
    """           
            
    # get the list of 2d vertical faces in the top      
    v_2d_faces = []
    for face in top.faces(2):
        hyper = Polyhedron(face).Hrepresentation()
        # check if the face is orthogonal to the subpolytope fiber
        orthog = True
        for eq in hyper:
            if isinstance(eq, sage.geometry.polyhedron.representation.Equation):
                if np.dot(list(eq[1:]),[0,0,0,1]) != 0:
                    orthog = False
                    break
        if orthog:
            v_2d_faces.append(face)
    
    # get the list of vertically embedded 1d faces of the fiber    
    vb_1d_faces = []
    for face1 in fiber.faces(1):
        face1_points = [[i for i in point] for point in face1.points()]
        vb = False
        for face2 in v_2d_faces:
            face2_boundary_points = [[i for i in point] for point in LatticePolytope(face2.vertices()).boundary_points()]
            if np.array([point in face2_boundary_points for point in face1_points]).all():
                vb = True
        if vb:
            vb_1d_faces.append(face1)
    
    # get the list of dual non vertically embedded 1d faces of the dual fiber
    dual_non_vb_1d_faces = []
    for face in vb_1d_faces:
        face_vertices = [vector([i for i in point]) for point in face.vertices()]
        dual_face_points = []
        for point1 in dual_fiber.points():
            if all(face_vertices[i]*point1==-1 for i in range(len(face_vertices))):
                dual_face_points.append(point1)
        dual_face = LatticePolytope(dual_face_points)
        dual_non_vb_1d_faces.append(dual_face)
    
    return vb_1d_faces, dual_non_vb_1d_faces


def compute_rankN(fiber, dual_fiber, vb_1d_faces, dual_non_vb_1d_faces):
    """
        
    **Description:**
    Computes the rank of the N latice
    
    **Arguments:**
    - SageMath Lattice Polytope object for the fiber
    - list of SageMath faces for the vertically embedded 1d faces of the fiber
    - list of SageMath faces for the dual non vertically embedded 1d faces in the dual fiber
    
    **Returns:**
    - integer for rank of N lattice
    
    """
    
    rankN = len(fiber.skeleton_points()) - 3 
    for i in range(len(vb_1d_faces)):
        cone = Cone(vb_1d_faces[i].points())
        point_sum_1 = 0
        for point in fiber.points():
            if cone.relative_interior_contains(point):
                point_sum_1 += 1
        cone = Cone(dual_non_vb_1d_faces[i].points())
        point_sum_2 = 0
        for point in dual_fiber.points():
            if cone.relative_interior_contains(point):
                point_sum_2 += 1
        rankN += point_sum_1*point_sum_2
        
    return rankN


def compute_rankK(h11, rankN):
    """
        
    **Description:**
    Computes the rank of the K latice
    
    **Arguments:**
    - integer for h11 of building block 
    - integer for rank of N lattice
    
    **Returns:**
    - integer for rank of K lattice
    
    """
    
    return h11 - rankN - 1


def divisor_basis(points):
    """
    
    **Description:**
    Reduces a list of divisors to a basis (this has been extracted from cytools).
    
    **Arguments:**
    - list of lattice points representing divisors
    
    **Returns:**
    - index list of chosen basis divisors
    
    """
    pts_ind = range(len(points))
    pts_ind = tuple(pts_ind)
    linrel = np.array(points)[list(pts_ind)].T
    sublat_ind = int(round(np.linalg.det(np.array(fmpz_mat(linrel.tolist()).snf().tolist(), dtype=int)[:,:linrel.shape[0]])))
    norms = [np.linalg.norm(p, 1) for p in linrel.T]
    linrel = np.insert(linrel, 0, np.ones(linrel.shape[1], dtype=int), axis=0)
    
    good_exclusions = 0
    basis_exc = []
    indices = np.argsort(norms)
    indices[: linrel.shape[0]] = np.sort(indices[: linrel.shape[0]])
    for n_try in range(14):
        if n_try == 1:
            indices[:] = np.array(range(linrel.shape[1]))
        elif n_try == 2:
            pts_lll = np.array(
                fmpz_mat(linrel[1:, :].tolist()).lll().tolist(),
                dtype=int,
            )
            norms = [np.linalg.norm(p, 1) for p in pts_lll.T]
            indices = np.argsort(norms)
            indices[: linrel.shape[0]] = np.sort(indices[: linrel.shape[0]])
        elif n_try == 3:
            indices[:] = np.array([0] + list(range(1, linrel.shape[1]))[::-1])
            indices[: linrel.shape[0]] = np.sort(indices[: linrel.shape[0]])
        elif n_try > 3:
            if n_try == 4:
                np.random.seed(1337)
            np.random.shuffle(indices[1:])
            indices[: linrel.shape[0]] = np.sort(indices[: linrel.shape[0]])

        for ctr in range(np.prod(linrel.shape) + 1):
            found_good_basis = True
            ctr += 1
            if ctr > 0:
                st = max([good_exclusions, 1])
                indices[st:] = np.roll(indices[st:], -1)
                indices[: linrel.shape[0]] = np.sort(indices[: linrel.shape[0]])
            linrel_rand = np.array(linrel[:, indices])
            try:
                linrel_hnf = fmpz_mat(linrel_rand.tolist()).hnf()
            except:
                continue
            linrel_rand = np.array(linrel_hnf.tolist(), dtype=int)
            good_exclusions = 0
            basis_exc = []
            tmp_sublat_ind = 1
            for v in linrel_rand:
                for i, ii in enumerate(v):
                    if ii == 0:
                        continue

                    tmp_sublat_ind *= abs(ii)
                    if sublat_ind % tmp_sublat_ind == 0:
                        v *= ii // abs(ii)
                        good_exclusions += 1
                    else:
                        found_good_basis = False
                    basis_exc.append(i)
                    break
                if not found_good_basis:
                    break
            if found_good_basis:
                break
        if found_good_basis:
            break

    if not found_good_basis:
        warnings.warn("An integral basis could not be found.")
        return None

    linrel_dict = {ii: i for i, ii in enumerate(indices)}
    linrel = np.array(linrel_rand[:, [linrel_dict[i] for i in range(linrel_rand.shape[1])]])
    basis_ind = np.array([i for i in range(linrel.shape[1]) if linrel_dict[i] not in basis_exc],dtype=int,)
    
    return basis_ind


def Pic_tor(divisors1, divisors2, fiber, dual_fiber):
    """
        
    **Description:**
    Computes the Picard toric lattice of the K3 surface defined
    by the fiber and dual fiber pair.
    
    **Arguments:**
    - list of lattice points corresponding to divisors of the fiber
    - list of lattice points corresponding to divisors of the dual fiber
    - SageMath Lattice Polytope object for the fiber
    - SageMath Lattice Polytope object for the dual fiber
    
    **Returns:**
    - square intersection form matrix of the Picard toric lattice
    
    """
    
    n1 = len(divisors1)
    n2 = len(divisors2) 
    
    # initialise the intersection form matrix
    P_tor = [[0 for i in range(n1+n2)] for j in range(n1+n2)]
    
    # D_i . D_i = 2 * ell^*(Theta^[2]) - 2
    for i in range(n2):
        point1 = divisors2[i]
        dual_face_points = []
        for point2 in dual_fiber.points():
            if np.dot(point1,[int(j) for j in point2]) == -1:
                dual_face_points.append(point2)
        dual_face = LatticePolytope(dual_face_points)
        P_tor[n1+i][n1+i] = 2 * len(dual_face.interior_points()) - 2
    
    # D_i . D_i  = -2 * (1 + ell^*(Theta^[1]))
    for i in range(n1):
        point1 = divisors1[i]
        dual_face_points = []
        for point2 in dual_fiber.points():
            if np.dot(point1,[int(j) for j in point2]) == -1:
                dual_face_points.append(point2)
        dual_face = LatticePolytope(dual_face_points)
        P_tor[i][i] = -2 * (1 + len(dual_face.interior_points()))
    
    # get list of 1d fiber faces
    fiber_1d_faces = []
    for face in fiber.faces(1):
        fiber_1d_faces.append([[int(i) for i in point] for point in face.points()]) 
    
    # D_i . D_j  = 1 + ell^*(Theta^[1])
    for i in range(n1):
        for j in range(i+1,n1):
            test1 = False
            for index in range(len(fiber_1d_faces)):
                face = fiber.faces(1)[index]
                face_vertices = [vector([k for k in point]) for point in face.vertices()]
                if (divisors1[i] in face) and (divisors1[j] in face):
                    test1 = True
                    break
            if test1:
                dual_face_points = []
                for point in dual_fiber.points():
                    if all(face_vertices[k]*point==-1 for k in range(len(face_vertices))):
                        dual_face_points.append(point)
                dual_face = LatticePolytope(dual_face_points)

                P_tor[i][j] = 1 + len(dual_face.interior_points()) 
                P_tor[j][i] = 1 + len(dual_face.interior_points())
    for i in range(n2):
        for j in range(i+1,n2):
            test1 = False
            for index in range(len(fiber_1d_faces)):
                face = fiber.faces(1)[index]
                face_vertices = [vector([k for k in point]) for point in face.vertices()]
                if (divisors2[i] in face) and (divisors2[j] in face):
                    test1 = True
                    break
            if test1:
                dual_face_points = []
                for point in dual_fiber.points():
                    if all(face_vertices[k]*point==-1 for k in range(len(face_vertices))):
                        dual_face_points.append(point)
                dual_face = LatticePolytope(dual_face_points)

                P_tor[n1+i][n1+j] = 1 + len(dual_face.interior_points()) 
                P_tor[n1+j][n1+i] = 1 + len(dual_face.interior_points())
    for i in range(n1):
        for j in range(n2):
            test1 = False
            for index in range(len(fiber_1d_faces)):
                face = fiber_1d_faces[index]
                if (divisors1[i] in face) and (divisors2[j] in face):
                    test1 = True
                    break
            if test1:
                dual_face_points = []
                for point1 in dual_fiber.points():
                    test2 = True
                    for point2 in face:
                        if np.dot([int(k) for k in point1],point2) != -1: 
                            test2 = False
                            break
                    if test2:
                        dual_face_points.append(point1)
                dual_face = LatticePolytope(dual_face_points)

                P_tor[i][n1+j] = 1 + len(dual_face.interior_points()) 
                P_tor[n1+j][i] = 1 + len(dual_face.interior_points())  
    
    return P_tor


def Pic(divisors1, divisors2, fiber, dual_fiber):
    """
        
    **Description:**
    Computes the Picard lattice of the K3 surface defined by the fiber and 
    dual fiber pair.
    
    **Arguments:**
    - list of lattice points corresponding to divisors of the fiber
    - list of lattice points corresponding to divisors of the dual fiber
    - SageMath Lattice Polytope object for the fiber
    - SageMath Lattice Polytope object for the dual fiber
    
    **Returns:**
    - square intersection form matrix of the Picard lattice
    
    """
    
    n1 = len(divisors1)
    n2 = len(divisors2)
    n =  sum(alphas) + len(divisors2)
    
    # initialise the intersection form matrix
    P = [[0 for i in range(n)] for j in range(n)]

    # D_i . D_i = 2 * ell^*(Theta^[2]) - 2
    for i in range(n2):
        point1 = divisors2[i]
        dual_face_points = []
        for point2 in dual_fiber.points():
            if np.dot(point1,[int(j) for j in point2]) == -1:
                dual_face_points.append(point2)
        dual_face = LatticePolytope(dual_face_points)
        P[sum(alphas)+i][sum(alphas)+i] = 2 * len(dual_face.interior_points()) - 2
    
    # get list of 1d fiber faces
    fiber_1d_faces = []
    for face in fiber.faces(1):
        fiber_1d_faces.append([[int(i) for i in point] for point in face.points()]) 

    # D_i . D_j  = 1 + ell^*(Theta^[1])
    for i in range(n2):
        for j in range(i+1,n2):
            test1 = False
            for index in range(len(fiber_1d_faces)):
                face = fiber_1d_faces[index]
                face_vertices = [vector([k for k in point]) for point in face.vertices()]
                if (divisors2[i] in face) and (divisors2[j] in face):
                    test1 = True
                    break
            if test1:
                dual_face_points = []
                for point in dual_fiber.points():
                    if all(face_vertices[k]*point==-1 for k in range(len(face_vertices))):
                        dual_face_points.append(point)
                dual_face = LatticePolytope(dual_face_points)

                P[sum(alphas)+i][sum(alphas)+j] = 1 + len(dual_face.interior_points()) 
                P[sum(alphas)+j][sum(alphas)+i] = 1 + len(dual_face.interior_points())
                
    # D_j^alpha . D_i = 1
    for i in range(n2):
        for j in range(n1):
            test = False
            for index in range(len(fiber_1d_faces)):
                face = fiber_1d_faces[index]
                if (divisors2[i] in face) and (divisors1[j] in face):
                    test = True
                    break
            if test:
                for k in range(alphas[j]):
                    P[sum(alphas)+i][sum(alphas[:j])+k] = 1
                    P[sum(alphas[:j])+k][sum(alphas)+i] = 1 

                
    # D_i^alpha . D_i^beta = -2 * delta^{alpha*beta}
    for i in range(n1):
        for j in range(alphas[i]):
            P[sum(alphas[:i])+j][sum(alphas[:i])+j] = -2

    # D_j^alpha . D_i^beta = delta^{alpha*beta} or 0
    for i in range(n1):
        for j in range(i+1,n1):
            test = False
            for index in range(len(fiber_1d_faces)):
                face = fiber_1d_faces[index]
                if (divisors1[i] in face) and (divisors1[j] in face):
                    test = True
                    break
            if test:
                for k in range(alphas[i]):
                    for l in range(alphas[j]):
                        if k == l:
                            P[sum(alphas[:i])+k][sum(alphas[:j])+l] = 1
                            P[sum(alphas[:j])+l][sum(alphas[:i])+k] = 1
    
    return P


def N_lattice(rankN, P_tor, fiber, dual_fiber, non_vb_1d_faces, dual_vb_1d_faces):
    """
        
    **Description:**
    Computes the Picard N lattice of the K3 fiber.
    
    **Arguments:**
    - Picard toric lattice intersection form matrix 
    - SageMath Lattice Polytope object for the fiber
    - SageMath Lattice Polytope object for the dual fiber
    - list of lattice points corresponding to divisors of the fiber
    - list of lattice points corresponding to divisors of the dual fiber
    
    **Returns:**
    - square intersection form matrix of the N lattice
    
    """
    # initialise the N lattice
    N = [[0 for i in range(rankN)] for j in range(rankN)]
    
    # add contributions from the Picard toric lattice
    for i in range(len(P_tor)):
        for j in range(len(P_tor)):
            N[i][j] = P_tor[i][j]

    # add additional non toric contributions
    index = len(P_tor)
    for i in range(len(non_vb_1d_faces)):
        cone = Cone(non_vb_1d_faces[i].points())
        point_sum_1 = 0
        for point in fiber.points():
            if cone.relative_interior_contains(point):
                point_sum_1 += 1
        cone = Cone(dual_vb_1d_faces[i].points())
        point_sum_2 = 0
        for point in dual_fiber.points():
            if cone.relative_interior_contains(point):
                point_sum_2 += 1
        if point_sum_1*point_sum_2 != 0:
            A = CartanMatrix(['A', point_sum_1])
            for j in range(point_sum_2):
                for k in range(point_sum_1):
                    for l in range(point_sum_1):
                        N[index+k][index+l] = A[k][l]
                index += point_sum_1
    
    return N