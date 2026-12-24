# One Llama decoder layer: with vs. without KV cache

An interactive, single-file page that walks through one Llama-style decoder layer as the sequence grows from 1 to 10 tokens, comparing decoding without a KV cache and with one.

Toy sizes: vocab = 16, d_model = 10, one attention head with d_k = d_v = 10, MLP intermediate size d_ff = 16. Weights come from a fixed random seed.

An end-to-end diagram of one decode step sits above the panels; Play, the slider and Prev / Next animate it stage by stage: a dot follows the data, and the KV cache box gains one row per step (with reduced motion: highlights only, no moving dot). Every step shows real numbers, with an expandable full calculation for the newest token:

0. Embedding lookup `x = emb[ids]`
1. Input RMSNorm `a = RMSNorm(x; γ₁)`
2. Query, key and value projections `Q = a·W_Q`, `K = a·W_K`, `V = a·W_V`
2b. Write the new key and value to the KV cache (KV cache panel only)
3. Attention scores and weights `P = softmax(Q·Kᵀ/√d_k + causal mask)`
4. Attention output `O = P·V`
5. Output projection and first residual `h = x + O·W_O`
6. Post-attention RMSNorm `m = RMSNorm(h; γ₂)`
7. SwiGLU MLP `y = (SiLU(m·W_gate) ⊙ (m·W_up))·W_down`
8. Second residual `x⁽²⁾ = h + y` (output of layer 1)
9. Final RMSNorm `n = RMSNorm(x⁽²⁾; γ_f)` for the last token
10. LM head `logits = n·W_lm`, softmax and greedy choice of the next token id (weights are random, so the choice is only a worked example)

Left out on purpose: rotary position embedding (RoPE), multiple heads / grouped-query attention, and layers after layer 1.

The numbers were checked against an independent NumPy implementation of the same layer, and the KV-cache decode path was checked to match full recomputation at every step.

Open `index.html` in a browser. No build step or dependencies.
