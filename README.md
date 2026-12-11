# Recursive Trace Logic — Markov Community Workbench

A zero-backend, client-side web workbench for projecting finite Markov chains onto visible state subsets via the **Schur complement trace**, detecting attractor communities with deterministic Louvain clustering, and measuring trajectory residence across experimental runs.

## Mathematical Pipeline

1. **Empirical Transition Matrix ($P$):** Counts sequential transitions $s_i \to s_j$ within each `series_id` ordered by `step` and row-normalizes.
2. **Schur Complement Trace ($P_V$):** Given visible states $V$ and hidden states $H = S \setminus V$, computes $P_V = P_{VV} + P_{VH}(I - P_{HH})^{-1}P_{HV}$ via LU decomposition (`ml-matrix`), with singularity guardrails against absorbing hidden classes.
3. **Community Detection & Residence:** Clusters $P_V$ via seeded Louvain modularity optimization (`graphology-communities-louvain`) and calculates per-series community residence and terminal attractor basins.

## Local Setup & Deployment

```bash
npm install
npm test
npm run build
```
