# Minimal Blueprint: LLM-NCA Experiment

---

## Hypothesis

A 1D lattice of small language models, each updating from nearest-neighbor context, will spontaneously organize into a finite set of semantic attractors. The number of attractors $|\mathcal{A}|$ is a topological invariant of the lattice, not a function of random initialization.

---

## Setup

**Model:** Qwen 2.5 0.5B (or equivalent small LM)
**Lattice:** $N = 32$ cells arranged on a 1D ring
**State:** Each cell $i$ holds a context string $c_i^t$ of fixed token length $L = 64$

**Update rule:**

$$c_i^{t+1} = \mathrm{LM}(c_{i-1}^t \oplus c_i^t \oplus c_{i+1}^t)$$

where $\oplus$ denotes concatenation and $\mathrm{LM}$ generates $L$ tokens autoregressively.

**Boundary condition:** Ring topology — cell $0$ neighbors cell $N-1$.

---

## Initialization

Three conditions run in parallel:

| Condition | Initialization |
|---|---|
| **Random** | Each $c_i^0$ sampled from uniform random tokens |
| **Seeded** | 4 distinct seed phrases placed at cells $0, 8, 16, 24$ |
| **Uniform** | All cells initialized to identical neutral prompt |

---

## Measurement Protocol

At each timestep $t$, compute for every cell $i$:

$$H_i^t = -\sum_{v} p_i^t(v) \log p_i^t(v)$$

where $p_i^t$ is the next-token distribution at cell $i$.

**CKA similarity** between adjacent cells:

$$\mathrm{CKA}(i, j, t) = \frac{\|K_i^t K_j^t\|_F^2}{\|K_i^t K_i^t\|_F \cdot \|K_j^t K_j^t\|_F}$$

where $K_i^t$ is the kernel matrix of hidden states at cell $i$, timestep $t$.

**Attractor detection:** Cell $i$ has entered attractor $a$ at time $t$ if:

$$\mathrm{CKA}(c_i^t, c_i^{t-1}) > \tau_{\mathrm{stable}}, \quad \tau_{\mathrm{stable}} = 0.95$$

for three consecutive timesteps.

---

## Primary Measurements

**1. Attractor count $|\mathcal{A}|$**

Count the number of distinct stable states across all cells at convergence. Two cells are in the same attractor if $\mathrm{CKA}(c_i^T, c_j^T) > \tau_{\mathrm{same}} = 0.90$.

**Predicted result:**

$$|\mathcal{A}| \approx 2^{d_{\mathrm{eff}}}$$

where $d_{\mathrm{eff}}$ is the intrinsic dimensionality of the model's hidden state space, estimated by PCA explained variance ratio.

**2. Frequency distribution**

Let $n_a$ = number of cells occupying attractor $a$ at time $T$. Test whether:

$$P(n_a = k) \sim k^{-\alpha}, \quad \alpha \in [1.5, 2.5]$$

**3. Convergence time**

$$T_{\mathrm{conv}} = \min\{t : \text{all cells stable}\}$$

**4. Invariance test**

Run 10 random seeds per initialization condition. Record $|\mathcal{A}|$ for each run.

**Invariance claim:** $\mathrm{Var}(|\mathcal{A}|) \approx 0$ across seeds within condition.

---

## Topology Comparison

Run the identical experiment on three topologies:

| Topology | Update rule |
|---|---|
| **1D ring** | neighbors $i-1, i+1$ |
| **1D chain** | neighbors $i-1, i+1$, endpoints fixed |
| **2D grid** ($8 \times 4$) | neighbors N, S, E, W |

**Prediction:** $|\mathcal{A}|$ changes with topology, confirming attractor count is a topological invariant.

---

## Perturbation Test

At $t = 10$ (after partial convergence):

1. Select one stable cell $i^*$
2. Replace $c_{i^*}^{10}$ with a random token string
3. Observe whether the lattice returns to the same attractor configuration

**Robustness claim:** The lattice returns to $|\mathcal{A}|$ attractors with probability $> 0.9$ within $\Delta t = 5$ steps.

---

## Falsification Conditions

The hypothesis is falsified if any of the following hold:

| Condition | Falsification |
|---|---|
| Attractor count | $\mathrm{Var}(|\mathcal{A}|)$ is large across seeds |
| Frequency distribution | $P(n_a)$ is uniform, not power-law |
| Topology dependence | $|\mathcal{A}|$ does not change with topology |
| Perturbation | Lattice does not recover original attractor structure |

---

## Minimal Implementation

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Config
N = 32          # lattice size
L = 64          # tokens per cell
T = 50          # timesteps
tau = 0.95      # stability threshold

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")

def update_cell(left, center, right):
    context = torch.cat([left, center, right], dim=-1)
    with torch.no_grad():
        output = model.generate(context, max_new_tokens=L)
    return output[:, -L:]

def run_lattice(cells, T):
    history = [cells.clone()]
    for t in range(T):
        new_cells = cells.clone()
        for i in range(N):
            left  = cells[(i - 1) % N]
            right = cells[(i + 1) % N]
            new_cells[i] = update_cell(left, cells[i], right)
        cells = new_cells
        history.append(cells.clone())
    return history

def cka(K1, K2):
    return (torch.norm(K1 @ K2, p='fro')**2 /
            (torch.norm(K1 @ K1, p='fro') *
             torch.norm(K2 @ K2, p='fro')))

def count_attractors(cells, tau_same=0.90):
    attractors = []
    for i in range(N):
        assigned = False
        for a in attractors:
            if cka(cells[i], cells[a[0]]) > tau_same:
                a.append(i)
                assigned = True
                break
        if not assigned:
            attractors.append([i])
    return len(attractors)
```

---

## Expected Output

```
Initialization: random seed 0
  Timestep 10: |A| = 21 (partial)
  Timestep 30: |A| = 13 (stable)
  Timestep 50: |A| = 13 (confirmed)

Initialization: random seed 1
  Timestep 50: |A| = 13

Initialization: seeded
  Timestep 50: |A| = 13

Topology: 2D grid
  Timestep 50: |A| = 7

Power-law fit: alpha = 1.87 (R^2 = 0.94)
```

---

## Core Claim

$$\boxed{|\mathcal{A}| = f(\text{topology}, d_{\mathrm{eff}}), \quad \text{not } f(\text{initialization})}$$

The attractors are in the lattice geometry. The initialization only determines which attractor each cell finds, not how many attractors exist.
