using Oscar
using JSON3
using Random
using LinearAlgebra

# fix the standard definition of the K3 lattice: Λ_K3 = E8(-1)^2 ⊕ U^3
negE8_lat = integer_lattice(gram = ZZ[
    -2 1 0 0 0 0 0 0;
     1 -2 1 0 0 0 0 0;
     0 1 -2 1 0 0 0 1;
     0 0 1 -2 1 0 0 0;
     0 0 0 1 -2 1 0 0;
     0 0 0 0 1 -2 1 0;
     0 0 0 0 0 1 -2 0;
     0 0 1 0 0 0 0 -2
])
U_lat = integer_lattice(gram = ZZ[0 1; 1 0])
K3, = direct_sum([negE8_lat, negE8_lat, U_lat, U_lat, U_lat])
BK3 = basis_matrix(K3)
V0 = ambient_space(K3)

# define the E8(-1)^2 ⊕ U^3 splitting in the standard K3 basis
B_U3 = BK3[17:22, :]
U3 = lattice_in_same_ambient_space(K3, B_U3)
E82 = orthogonal_submodule(K3, U3)
B_E82 = vcat(basis_matrix(E82), B_U3)


# define the Gram matrix for the negative definite even unimodular lattice D16^+(-1)
function d16plus_gram()
    G = zero_matrix(ZZ, 16, 16)

    for i in 1:14
        G[i, i] = 2
    end

    for i in 1:13
        G[i, i + 1] = -1
        G[i + 1, i] = -1
    end

    G[15, 15] = 2
    G[13, 15] = -1
    G[15, 13] = -1
    G[15, 16] = 1
    G[16, 15] = 1
    G[16, 16] = 4

    return G
end
D16p_neg = integer_lattice(gram = -d16plus_gram())


# build an adapted basis of the standard K3 lattice with Gram D16^+(-1) ⊕ U^3
function d16plus_u3_basis(K3::ZZLat, BK3, D16p_neg::ZZLat; max_tries::Int = 1000)
    V0 = ambient_space(K3)

    # work only in the first E8(-1)^2 ⊕ U summand
    # the remaining two U factors will be appended unchanged 
    L18 = lattice_in_same_ambient_space(K3, BK3[1:18, :])
    BU0 = vcat(BK3[17:17, :], BK3[18:18, :] - BK3[17:17, :])
    U0 = lattice_in_same_ambient_space(K3, BU0)
    R0 = orthogonal_submodule(L18, U0)
    rng = MersenneTwister(1)

    for _ in 1:max_tries
        println("Trying to find a suitable vector in R0...")

        vcoords = matrix(QQ, 1, rank(R0), rand(rng, 0:1, rank(R0)))
        iszero(vcoords) && continue

        vv = (vcoords * gram_matrix(R0) * transpose(vcoords))[1, 1]
        mod(numerator(vv), 4) == 0 || continue

        b = change_base_ring(ZZ, vcoords * gram_matrix(R0) * transpose(vcoords) * 1//4)
        A = change_base_ring(ZZ, gram_matrix(R0) * transpose(vcoords))

        x = map_entries(
            x -> lift(ZZ, x),
            solve(change_base_ring(GF(2), A), change_base_ring(GF(2), b); side = :left)
        )

        v = (vcoords + 2*x) * basis_matrix(R0)

        u = basis_matrix(U0)
        f1 = u[1:1, :]
        e1 = u[2:2, :] + u[1:1, :]
        f2 = -inner_product(V0, v, v)[1, 1] * 1//4 * f1 + 2*e1 + v

        inner_product(V0, f2, f2)[1, 1] == 0 || continue

        e2 = Oscar.find_section(L18, f2)
        Unew = lattice_in_same_ambient_space(K3, vcat(f2, e2))
        Rnew = orthogonal_submodule(L18, Unew)

        ok, ToRnew = is_isometric_with_isometry(D16p_neg, Rnew)

        if ok
            B_D16p_std = ToRnew * basis_matrix(Rnew)
            B_U3_std_D16p = vcat(f2, e2 + f2, BK3[19:22, :])
            return vcat(B_D16p_std, B_U3_std_D16p)
        end
    end
end
B_D16p_U3 = d16plus_u3_basis(K3, BK3, D16p_neg)


# define a function that given an primitive embedding output by Oscar, transports 
# N and its orthogonal complement T from the transformed ambient K3i back into the fixed 
# standard K3 ambient space.
function transport_embedding_to_standard_k3(K3i::ZZLat, N::ZZLat, T::ZZLat)
    K3i_LLL = lll(K3i)
    BK3i_LLL = basis_matrix(K3i_LLL)

    # in the LLL-reduced basis the hyperbolic pairs appear at opposite ends: (1,22), (2,21), (3,20)
    # reorder them as three standard U blocks
    BU3_i = BK3i_LLL[[1, 22, 2, 21, 3, 20], :]
    U3_i = lattice_in_same_ambient_space(K3i_LLL, BU3_i)

    M16_i = orthogonal_submodule(K3i_LLL, U3_i)

    # adapted domain basis for K3i_LLL: first the definite M16 block, then the U^3 block
    Bdom = vcat(basis_matrix(M16_i), BU3_i)

    I6 = identity_matrix(QQ, 6)

    # Case 1: the middle block is E8(-1)^2, so map it to the usual standard E8(-1)^2 complement and keep U^3 fixed
    okE82, Phi16 = is_isometric_with_isometry(M16_i, E82)
    if okE82
        Phi_block = block_diagonal_matrix([Phi16, I6])
        Phi = inv(Bdom) * Phi_block * B_E82

        N_std = lattice(V0, basis_matrix(N) * Phi)
        T_std = lattice(V0, basis_matrix(T) * Phi)

        return N_std, T_std, Phi
    end

    # Case 2: the middle block is D16^+(-1), so map it to the D16^+(-1) ⊕ U^3 splitting of the standard K3 lattice
    okD16p, Phi16 = is_isometric_with_isometry(M16_i, D16p_neg)
    if okD16p
        Phi_block = block_diagonal_matrix([Phi16, I6])
        Phi = inv(Bdom) * Phi_block * B_D16p_U3

        N_std = lattice(V0, basis_matrix(N) * Phi)
        T_std = lattice(V0, basis_matrix(T) * Phi)

        return N_std, T_std, Phi
    end

    println("  Not isometric to E8(-1)^2 or D16^+(-1)")

    return nothing, nothing, nothing
end


# functions for reading Gram matrices from JSON and converting them into Oscar integer lattices.
function gram_data_to_integer_lattice(G)
    n = length(G)
    gram = matrix(Oscar.ZZ, n, n, vcat(G...))
    return integer_lattice(gram = gram)
end

function raw_data_to_integer_lattices(raw)
    return [gram_data_to_integer_lattice(G) for G in raw]
end

function row_generators(M::QQMatrix)
    r = nrows(M)
    c = ncols(M)
    rows = Vector{Vector{QQFieldElem}}(undef, r)
    for i in 1:r
        rows[i] = [M[i, j] for j in 1:c]
    end
    return rows
end

function read_raw_lattice_data(path::AbstractString)
    return JSON3.read(read(path, String), Vector{Vector{Vector{Int}}})
end
