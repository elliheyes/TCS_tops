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
D16p_gram = zero_matrix(ZZ, 16, 16)
for i in 1:14
    D16p_gram[i, i] = 2
end
for i in 1:13
    D16p_gram[i, i + 1] = -1
    D16p_gram[i + 1, i] = -1
end
D16p_gram[15, 15] = 2
D16p_gram[13, 15] = -1
D16p_gram[15, 13] = -1
D16p_gram[15, 16] = 1
D16p_gram[16, 15] = 1
D16p_gram[16, 16] = 4

D16p_neg = integer_lattice(gram=-D16p_gram)


# build an adapted basis of the standard K3 lattice with Gram D16^+(-1) ⊕ U^3
function d16plus_u3_basis(max_tries::Int = 1000)
    V0 = ambient_space(K3)

    # work only in the first E8(-1)^2 ⊕ U summand
    # the remaining two U factors will be appended unchanged 
    L18 = lattice_in_same_ambient_space(K3, BK3[1:18, :])
    BU0 = vcat(BK3[17:17, :], BK3[18:18, :] - BK3[17:17, :])
    U0 = lattice_in_same_ambient_space(K3, BU0)
    R0 = orthogonal_submodule(L18, U0)
    rng = MersenneTwister(1)

    for _ in 1:max_tries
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
B_D16p_U3 = d16plus_u3_basis()


function random_unimodular_matrix(n; rng = MersenneTwister(1), steps = 40)
    P = identity_matrix(ZZ, n)

    for _ in 1:steps
        i = rand(rng, 1:n)
        j = rand(rng, 1:n)
        i == j && continue

        a = rand(rng, [-2, -1, 1, 2])

        for c in 1:n
            P[i, c] = P[i, c] + a * P[j, c]
        end
    end

    return P
end


function hyperbolic_plane_candidate(Lwork, Lamb; rng = MersenneTwister(1), randomize = false)
    Bwork = basis_matrix(Lwork)
    G = gram_matrix(Lwork)
    n = rank(Lwork)

    P = randomize ? random_unimodular_matrix(n; rng = rng) : identity_matrix(ZZ, n)

    Lcoord = integer_lattice(gram = P * G * transpose(P))
    Ucoord = Oscar.find_hyperbolic_plane(Lcoord)

    B = basis_matrix(Ucoord) * P * Bwork
    return lattice_in_same_ambient_space(Lamb, B)
end


function standard_U_basis(Uraw, V)
    B = basis_matrix(Uraw)

    f = B[1:1, :]
    s = B[2:2, :]

    fs = inner_product(V, f, s)[1, 1]
    if fs == -1
        f = -f
        fs = 1
    end

    fs == 1 || error("Unexpected hyperbolic plane pairing: $fs")

    ss = inner_product(V, s, s)[1, 1]
    e = s - (ss * 1//2) * f

    return vcat(f, e)
end


function split_off_standard_U3(L; tries_per_level = 100, rng = MersenneTwister(1))
    V = ambient_space(L)

    function search(Lwork, BU3, depth)
        if depth == 3
            U3 = lattice_in_same_ambient_space(L, BU3)
            M16 = orthogonal_submodule(L, U3)

            if abs(det(gram_matrix(M16))) == 1
                return BU3, U3, M16
            else
                return nothing
            end
        end

        for attempt in 1:tries_per_level
            try
                Uraw = hyperbolic_plane_candidate(
                    Lwork,
                    L;
                    rng = rng,
                    randomize = attempt > 1,
                )

                BU = standard_U_basis(Uraw, V)
                BU3_next = vcat(BU3, BU)

                U_partial = lattice_in_same_ambient_space(L, BU3_next)
                M_partial = orthogonal_submodule(L, U_partial)

                # This is the key primitivity/unimodularity test.
                abs(det(gram_matrix(M_partial))) == 1 || continue

                result = search(M_partial, BU3_next, depth + 1)
                result !== nothing && return result

            catch err
                continue
            end
        end

        return nothing
    end

    result = search(L, zero_matrix(QQ, 0, degree(L)), 0)

    if result === nothing
        return nothing, nothing, nothing
    end

    return result
end


# define a function that given an primitive embedding output by Oscar, transports 
# N and its orthogonal complement T from the transformed ambient K3i back into the fixed 
# standard K3 ambient space.
function transport_embedding_to_standard_k3(K3i::ZZLat, N::ZZLat, T::ZZLat)
    K3i_LLL = lll(K3i)
    BK3i_LLL = basis_matrix(K3i_LLL)

    # in the LLL-reduced basis the hyperbolic pairs appear 
    # reorder them as three standard U blocks
    BU3_i, U3_i, M16_i = split_off_standard_U3(K3i_LLL; tries_per_level = 200)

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


# functions for reading Gram matrices from JSON and converting them into Oscar integer lattices

function read_raw_lattice_data(path::AbstractString)
    return JSON3.read(read(path, String), Vector{Vector{Vector{Int}}})
end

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