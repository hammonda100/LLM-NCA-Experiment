# LLM-NCA Experiment — Minimal Blueprint

**Experiment ID:** NCA-001  
**Framework:** LLM-as-Neural-Cellular-Automaton  
**Date:** May 2026  

---

## 1. Hypothesis

Arranging small transformer blocks in a 1-D lattice with nearest-neighbor coupling produces **emergent semantic attractors** — stable, recurring patterns of hidden-state activity that correspond to discrete computational modes (reasoning, generation, compression, retrieval, etc.). The number and structure of attractors are determined by (a) coupling strength, (b) lattice size, and (c) temperature/threshold parameters.

---

## 2. Architecture

```
Cell₀ ↔ Cell₁ ↔ Cell₂ ↔ ... ↔ Cellₙ₋₁
  ↑         ↑         ↑              ↑
  └─ periodic boundary (ring topology) ─┘
```

| Parameter | Value | Justification |
|-----------|-------|---------------|
| **Cell model** | Qwen-2.5-0.5B (frozen), using transformer blocks as cells | Small enough for multi-copy deployment; open weights |
| **Number of cells (N)** | 8, 16, 32 (three conditions) | Scales lattice density |
| **Hidden dim per cell** | 512 (or 2048 if using full model layers) | Matches base model internals |
| **Coupling** | Nearest-neighbor only (left, right) | 1-D NCA constraint |
| **Boundary** | Periodic (ring) | Eliminates edge effects; enables topological winding |
| **Coupling mechanism** | Cross-attention: each cell queries its two neighbors' hidden states as K, V | Soft information exchange, differentiable |
| **Cell depth** | 4 transformer sub-layers per cell | Sufficient for local computation |

### Coupling detail

At each timestep $t$, cell $i$ computes:

```
h_i^{t+1} = CellBlock(
    h_i^t,
    CrossAttn(h_i^t, K=h_{i-1}^t, V=h_{i-1}^t),
    CrossAttn(h_i^t, K=h_{i+1}^t, V=h_{i+1}^t)
)
```

All indices mod $N$ (periodic boundary).

---

## 3. Input Protocol

| Input type | Description | Purpose |
|------------|-------------|---------|
| **Seed tokens** | 5–20 tokens drawn from a fixed vocabulary subset | Initialize cell states from a shared embedding |
| **Noise perturbation** | Gaussian noise $\epsilon \sim \mathcal{N}(0, 0.01)$ added to initial hidden states | Break symmetry, test basin convergence |
| **Context injection** | Optional: one cell receives a task-specific prefix (arithmetic, logic, factual QA) | Test attractor sensitivity to input |

**Total input per trial:** One short prompt → run NCA for $T$ steps → observe final state distribution.

---

## 4. Experimental Conditions

| Condition | Coupling strength | Temperature | Steps $T$ |
|-----------|-------------------|-------------|-----------|
| **A. Weak coupling** | $\lambda = 0.1$ | $\tau = 1.0$ | 50 |
| **B. Medium coupling** | $\lambda = 0.5$ | $\tau = 1.0$ | 50 |
| **C. Strong coupling** | $\lambda = 1.0$ | $\tau = 1.0$ | 50 |
| **D. Strong + low temp** | $\lambda = 1.0$ | $\tau = 0.5$ | 50 |
| **E. Strong + high temp** | $\lambda = 1.0$ | $\tau = 2.0$ | 50 |
| **F. No coupling (control)** | $\lambda = 0.0$ | $\tau = 1.0$ | 50 |

Where coupling modifies the cross-attention weight: $\text{out} = \text{self-attn} + \lambda \cdot \text{cross-attn}$.

Temperature $\tau$ scales the softmax inside each cell's output projection.

---

## 5. Metrics

### Primary

| Metric | Definition | Target |
|--------|-----------|--------|
| **Attractor count** | Number of distinct final-state clusters across 1000 random seeds (use Ward's linkage on flattened $h_{:,T}$) | Converge to a small, stable number (predicted: **~13**) |
| **CKA stability** | Centered Kernel Alignment between $H^t$ and $H^{t+1}$ across all cells, averaged over timesteps | $> 0.95$ for $t > 10$ (convergence) |
| **Power-law exponent** | Fit $\log P(k) = -\alpha \log k + c$ to phrase/cluster frequency distribution | $\alpha \in [1.5, 2.5]$ |

### Secondary

| Metric | What it captures |
|--------|-----------------|
| **Convergence time** | Timestep at which CKA > 0.95 for 10 consecutive steps |
| **Basin size** | Fraction of random seeds converging to each attractor |
| **Input sensitivity** | Change in attractor identity when seed is perturbed by 1 token |
| **Phase transition** | Critical coupling $\lambda_c$ where attractors first emerge (scan $\lambda \in [0, 1]$) |
| **Lattice-size scaling** | Attractor count vs. $N$ (does it grow, saturate, or shrink?) |

---

## 6. Baselines

| Baseline | What it tests |
|----------|---------------|
| **Single model (no lattice)** | Same model, single forward pass — no iterative dynamics. Attractor count should be 1 (or trivially many, unclustered). |
| **Independent cells (no coupling)** | Each cell evolves independently — tests whether coupling creates emergent structure. |
| **Random coupling** | Cross-attention to random cells (not neighbors) — tests whether spatial locality matters. |
| **Fine-tuned cells** | Same architecture but end-to-end trained on a task — tests whether emergent attractors differ from trained attractors. |
| **Classical NCA (RGB grid)** | Standard neural cellular automaton with 2D grid and pixel-level update rules — direct architectural comparison. |

---

## 7. Computational Requirements

| Resource | Estimate |
|----------|----------|
| GPU memory | 8 × 0.5B params × ~4 GB each = **~16 GB** (with offloading or 8-bit quantization: **~8 GB**) |
| Wall time per trial | ~30 min (50 steps × 8–32 cells, batch = 1000 seeds) |
| Total trials | 6 conditions × 5 lattice sizes × 1000 seeds = **30,000 trials** → ~60 GPU-hours |
| Storage | Final hidden states + cluster assignments: **~50 GB** |

**Optimization:** Use 8-bit quantization (bitsandbytes) and gradient checkpointing. All cells share weights (no parameter growth with $N$).

---

## 8. Procedure (Step-by-Step)

```
1. Load Qwen-2.5-0.5B; extract transformer blocks as cell weights
2. For each condition (coupling λ, temperature τ, lattice size N):
   a. Initialize ring of N cells with shared weights
   b. For each of 1000 random seeds:
      i.   Embed seed tokens → initial hidden states h_i^0
      ii.  Add noise ε
      iii. For t = 1 to 50:
            - Each cell computes self-attention + cross-attention to neighbors
            - Apply temperature τ to output distribution
            - Store h_i^t
      iv.  Extract h_i^T (final states), flatten across cells
   c. Cluster final states using Ward's hierarchical clustering
   d. Count distinct attractors (clusters with >5 seeds)
   e. Compute CKA stability across timesteps
   f. Fit power law to cluster size distribution
3. Repeat for all lattice sizes N ∈ {8, 16, 32}
4. Repeat for baseline conditions
5. Analyze:
   - Does attractor count converge to ~13 for medium/strong coupling?
   - Is CKA stability > 0.95 after t ≈ 10?
   - Is α in [1.5, 2.5]?
   - Does random coupling destroy attractor structure?
```

---

## 9. Predicted Outcomes

| Prediction | Confidence |
|-----------|------------|
| 13 semantic attractors emerge at $\lambda \approx 0.5$–$1.0$ | High (reproduces prior NCA results) |
| CKA crosses 0.95 by step 10–15 | High |
| Power-law exponent $\alpha \approx 1.8$ | Medium |
| Attractor count saturates at $N > 16$ (independent of lattice size) | Medium |
| Random coupling yields no structured attractors | High |
| Low temperature sharpens attractor boundaries; high temperature blurs them | High |

---

## 10. Failure Modes & What They Tell You

| Failure | Interpretation |
|---------|---------------|
| No attractors at any $\lambda$ | Cell model too large / too expressive — dynamics dominated by individual computation, not coupling |
| >30 attractors | Under-coupled or temperature too high — no convergence to stable basins |
| Power law absent | Emergence is not genuinely scale-free; attractor structure is artifact of initialization |
| Random coupling also produces attractors | Attractors are artifacts of weight sharing, not spatial topology |
| CKA never stabilizes | System is chaotic at this scale — needs stronger coupling or lower temperature |

---

## 11. Deliverables

| Output | Format |
|--------|--------|
| Cluster visualizations (t-SNE/UMAP of final states, colored by attractor) | Figure |
| CKA heatmaps across time (cells × steps) | Figure |
| Power-law log-log plot with fitted $\alpha$ | Figure |
| Bifurcation diagram: attractor count vs. $\lambda$ | Figure |
| Table of attractor labels (top-10 tokens per attractor, nearest-neighbor probe) | Table |
| Code repository (PyTorch + HuggingFace) | GitHub |

---

**Total: ~2 pages. This is everything needed to run the experiment, evaluate it, and understand what the results mean.**
