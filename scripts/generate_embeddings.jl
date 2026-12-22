# Step 3: primitive embeddings of the polarising lattices N into the K3 lattice.
#
# Command-line equivalent of notebooks/generating_embeddings.ipynb. For each fibre
# index i in [start, end) it reads <data-dir>/Unique N Lattices/unique_N_lattices_{i}.json,
# computes one primitive embedding of each lattice with OSCAR, moves it into the fixed
# copy of the K3 lattice and writes
# <output-dir>/Unique Lattice Embeddings/unique_N_lattice_embeddings_{i}.json.
#
# Example, from the repository root:
#
#     julia --project=src/julia scripts/generate_embeddings.jl --start 0 --end 25
#
# Note that --end is exclusive, as in the Python scripts (the notebook's
# `start_index:end_index` range is inclusive). By default the output overwrites the
# files in data/, as the notebook does. Pass --output-dir to write somewhere else.

include(joinpath(@__DIR__, "..", "src", "julia", "embeddings.jl"))

function parse_options(args)
    opts = Dict("start" => "0", "end" => "25",
                "data-dir" => joinpath(@__DIR__, "..", "data"), "output-dir" => "")
    i = 1
    while i <= length(args)
        key = lstrip(args[i], '-')
        (haskey(opts, key) && i < length(args)) || error("unknown or incomplete option: $(args[i])")
        opts[key] = args[i + 1]
        i += 2
    end
    output_dir = isempty(opts["output-dir"]) ? opts["data-dir"] : opts["output-dir"]
    return parse(Int, opts["start"]), parse(Int, opts["end"]), opts["data-dir"], output_dir
end

function main(args)
    start_index, stop_index, data_dir, output_dir = parse_options(args)
    out_dir = joinpath(output_dir, "Unique Lattice Embeddings")
    mkpath(out_dir)

    # same loop body as notebooks/generating_embeddings.ipynb
    for file_index in start_index:(stop_index - 1)
        raw = read_raw_lattice_data(joinpath(data_dir, "Unique N Lattices", "unique_N_lattices_$(file_index).json"))
        lattices = raw_data_to_integer_lattices(raw)

        records = Vector{Any}()
        for (local_index, L) in enumerate(lattices)

            try
                ok, peN = primitive_embeddings(K3, L; classification = :first)

                if !ok || length(peN) == 0
                    println("  No primitive embedding found")

                    push!(records, Dict(
                        "file_index" => file_index,
                        "local_index" => local_index,
                        "ok" => false,
                        "reason" => "no_primitive_embedding"
                    ))

                    continue
                end

                K3i = peN[1][1]
                N = peN[1][2]
                T = peN[1][3]

                N_std, T_std, Phi = transport_embedding_to_standard_k3(K3i, N, T)

                if N_std === nothing || T_std === nothing || Phi === nothing
                    println("  Transport to standard K3 failed")
                    push!(records, Dict(
                        "file_index" => file_index,
                        "local_index" => local_index,
                        "ok" => false,
                        "reason" => "transport_failed"
                    ))

                    continue
                end

                BN_std = change_base_ring(QQ, basis_matrix(N_std))
                BT_std = change_base_ring(QQ, basis_matrix(T_std))

                push!(records, Dict(
                    "file_index" => file_index,
                    "local_index" => local_index,
                    "ok" => true,
                    "BN_rows" => row_generators(BN_std),
                    "BT_rows" => row_generators(BT_std)
                ))

            catch err
                println("  Transport to standard K3 failed")

                push!(records, Dict(
                    "file_index" => file_index,
                    "local_index" => local_index,
                    "ok" => false,
                    "reason" => "transport_failed",
                ))
            end
        end

        println("Fiber index: $(file_index)\n# of unique N lattices processed: $(length(lattices))\n")

        open(joinpath(out_dir, "unique_N_lattice_embeddings_$(file_index).json"), "w") do io
            write(io, String(JSON3.write(records)))
        end
    end
end

main(ARGS)
