# KV cache and attention, step by step

`index.html` is the home page and links to three interactive pages, in the order a model runs: `prefill.html`, `decode.html` and `attention.html`.

The first page, `prefill.html`, runs a whole prompt of 1 to 9 tokens through one Llama-style decoder layer in one pass: it defines the notation and formulas, shows every step below with all rows computed at once, the causal mask, the write of all keys and values to the KV cache, and the handoff of the first new token to decode. The last box of its diagram and the first box of the decode diagram are the same token and link to each other; `?s=N` opens either page at a given slider value.

The second page, `decode.html`, walks through the same layer as the sequence grows from 1 to 10 tokens, comparing decoding without a KV cache and with one.

Toy sizes on the first two pages, in the notation of [How To Scale Your Model](https://jax-ml.github.io/scaling-book/transformers/) (see References): V = 16 (vocab), D = 10 (d_model), one attention head (N = K = 1) with H = 10 (d_k = d_v), MLP hidden dimension F = 16 (d_ff). B = 1; T is the number of query rows (T = S in prefill or without a KV cache, T = 1 with one) and S is the number of tokens so far (the slider). Shapes in the page use the book's letters, e.g. `W_Q [D, H]`, `Q [T, H]`, `K [T, H]`, `P [T, S]`. Weights come from a fixed random seed.

On `decode.html`, an end-to-end diagram of one decode step sits above the panels (`prefill.html` has a static version for one prefill pass); Play, the slider and the Prev / Next stage buttons animate it stage by stage: every arrow is labelled with what it carries, a dot follows the data, the KV cache box gains one row per step, and a callout to the right of the diagram, pinned at the top of the screen while the diagram scrolls, holds the Prev / Next stage buttons and shows that stage's input, computation and output tensors with shapes and the KV cache panel's numbers (below the diagram on narrow windows; with reduced motion: highlights only, no moving dot). The numbers in the diagram's boxes are the step numbers below, clicking a box jumps to that step in the KV cache panel, and every step links back to its box and to the same step in the other panel. Every step shows real numbers, with an expandable full calculation for the newest token:

0. Embedding lookup `X = emb[ids]`
1. Input RMSNorm `a = RMSNorm(X; γ₁)`
2. Query, key, value projections `Q = a·W_Q`, `K = a·W_K`, `V = a·W_V` (each `[T, H]`; attention then reads `K`, `V` as `[S, H]`: all S rows just computed without a cache, the key/value cache with one)
2b. Write to KV cache: append the new key and value (KV cache panel; in prefill, all S rows at once)
3. Attention scores and weights `Z = Q·Kᵀ/√H`, `P = softmax(Z + causal mask)`
4. Attention output `O = P·V`
5. Output projection and first residual add `h = X + O·W_O`
6. Post-attention RMSNorm `m = RMSNorm(h; γ₂)`
7. MLP (SwiGLU) `y = (SiLU(m·W_In1) ⊙ (m·W_In2))·W_Out` (the book's gating einsum; Llama's gate_proj, up_proj, down_proj)
8. Second residual add `X⁽²⁾ = h + y` (output of layer 1)
9. Final RMSNorm `n = RMSNorm(X⁽²⁾; γ_f)` for the last token
10. Unembedding (LM head) and next-token choice `logits = n·W_unembed` (`W_unembed [D, V]`), softmax and greedy choice of the next token id (weights are random, so the choice is only a worked example)

Left out of both pages on purpose: rotary position embedding (RoPE), multiple heads / grouped-query attention, and layers after layer 1.

The numbers were checked against an independent NumPy implementation of the same layer, and the KV-cache decode path was checked to match full recomputation at every step.

The third page, `attention.html`, zooms in on the attention op (steps 3 and 4) next to PyTorch's `F.scaled_dot_product_attention`: tensor shapes, the computation on the same Q, K, V numbers, multiple heads and grouped-query attention, the `is_causal` trap with a KV cache, prefill vs. decode cost, and how blocked (flash) kernels work. It links back to the first two pages for notation and step details.

`layer.js` (toy model and step panels) and `layer.css` are shared by `prefill.html` and `decode.html`.

Open `index.html` in a browser. No build step or dependencies.

## References

Austin et al., "How to Scale Your Model", Google DeepMind, online, 2025. Part 4: [All the Transformer Math You Need to Know](https://jax-ml.github.io/scaling-book/transformers/). <https://jax-ml.github.io/scaling-book/transformers/>

The symbols and shape letters (B, L, T, S, V, D, F, H, N, K, G, W_In1, W_In2, W_Out, W_unembed, the KV cache shape [2, S, L, K, H]) follow that chapter. Where this project differs: it uses Llama's RMSNorm and SiLU where the book's diagram writes a generic norm (layernorm in its text) and gelu, it leaves out RoPE, and the first two pages have a single head (N = K = 1). The book does not number steps; the step numbers here are this project's own.
