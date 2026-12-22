# Data

- `fibre_polys.pkl`: the 899 three-dimensional reflexive fibre polytopes with no lattice points interior to facets. This is the input to the pipeline.
- `Tops/`, `Building Blocks/`, `Unique N Lattices/`, `Unique Lattice Embeddings/` and `All Data/`: the output of steps 1–4 for fibre indices 0–24. Start with `All Data/`.

The `.pkl` files contain SageMath objects. Run `import sage.all` before loading them. The data for all 899 fibre polytopes is on HuggingFace (link in the main README).
