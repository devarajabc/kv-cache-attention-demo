# Attention decode: with vs. without KV cache

An interactive, single-file page that walks through one layer / one head of causal self-attention as the sequence grows from 1 to 10 tokens, comparing decoding without a KV cache and with one.

Each step shows real numbers for:

0. Embedding lookup `x = emb[ids]`
1. Projections `Q = x·W_Q`, `K = x·W_K`, `V = x·W_V`
2. Scores `S = Q·Kᵀ/√d_k + mask` and row-wise softmax `P`
3. Weighted sum `O = P·V`
4. Output projection and residual add `x' = x + O·W_O`

Open `index.html` in a browser. No build step or dependencies.
