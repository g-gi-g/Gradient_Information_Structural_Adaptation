## Structurally Adaptive MLP for MNIST (GISA)

This project implements a **structurally adaptive MLP** (GISA-like approach) in PyTorch
that can **grow and prune neurons during training** based on:

- **Gradient instability** (variance of gradient norms per layer)
- **Activation entropy** (histogram-based entropy of ReLU activations)

The model is evaluated on **MNIST** with three modes:

- **fixed**: standard MLP (no adaptation)
- **dropout**: MLP with dropout regularization
- **adaptive**: structurally adaptive MLP using the combined structural index

The full pipeline includes training, logging to CSV, and generating diagnostic plots.

---

### Project structure

- `src/`
  - `data.py` – MNIST dataloaders
  - `model.py` – `AdaptiveMLP` with grow/prune utilities
  - `metrics.py` – gradient variance, activation entropy, structural index
  - `train.py` – training loop, adaptation schedule, logging
  - `plot.py` – matplotlib-based plotting from CSV logs
- `run_mnist.py` – CLI entry point
- `requirements.txt` – Python dependencies
- `README.md` – this file

---

### Installation

1. Create and activate a virtual environment (recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

---

### Usage

All experiments are run via:

```bash
python run_mnist.py --mode adaptive|fixed|dropout [other arguments]
```

Key arguments:

- `--mode` – `adaptive`, `fixed`, or `dropout`
- `--epochs` – number of epochs (default: 20)
- `--batch_size` – batch size (default: 128)
- `--lr` – learning rate (default: 1e-3)
- `--hidden_sizes` – comma-separated hidden sizes, e.g. `128,64`
- `--lambda` – weight between gradient variance and entropy (default: 0.5)
- `--Tg` – growth threshold on structural index \(S_l\) (default: 0.7)
- `--Tp` – pruning threshold on structural index \(S_l\) (default: 0.3)
- `--k_grow` – neurons to add when growing (default: 16)
- `--k_prune` – neurons to remove when pruning (default: 8)
- `--warmup` – warmup epochs before adaptation starts (default: 2)
- `--adapt_every` – adaptation interval in epochs (default: 2)
- `--bins` – histogram bins for activation entropy (default: 30)
- `--window_N` – rolling window size for gradient variance (default: 20)
- `--min_neurons` / `--max_neurons` – layer width constraints
- `--seed` – random seed (default: 42)
- `--device` – `cpu` or `cuda` (default: `cuda`, if available)

Outputs are written under `./outputs/`:

- `outputs/logs/` – CSV logs (one per run)
- `outputs/checkpoints/` – best model checkpoints
- `outputs/plots/` – PNG plots

---

### Structural adaptation details

For each hidden layer \(l\):

1. **Gradient instability**:
   - Maintain a rolling window (size `window_N`) of gradient norms:
     \[
       \text{grad\_norm}_t = \lVert \nabla W_l \rVert_2
     \]
   - Compute variance \(G_l = \text{Var}(\text{grad\_norm})\).

2. **Activation entropy**:
   - Collect ReLU activations for each layer via **forward hooks**.
   - Flatten activations, subsample up to `max_act_samples`, and compute a histogram with `bins` bins.
   - Compute discrete entropy:
     \[
       H_l = -\sum_i p_i \log(p_i + \varepsilon)
     \]
   - Normalize by \(\log(B)\) to obtain \(H_l^{\text{norm}} \in [0, 1]\).

3. **Structural index**:
   - Normalize gradient variance across layers (min-max):
     \[
       G_l^{\text{norm}} = \frac{G_l - \min G}{\max G - \min G}
     \]
   - Combine:
     \[
       S_l = \lambda G_l^{\text{norm}} + (1-\lambda)\left(1 - H_l^{\text{norm}}\right)
     \]

4. **Adaptation rule** (adaptive mode):
   - Every `adapt_every` epochs after `warmup`:
     - If \(S_l > T_g\): **grow** layer \(l\) by `k_grow` neurons.
     - If \(S_l < T_p\): **prune** layer \(l\) by `k_prune` neurons.
   - Enforce:
     - `min_neurons` ≤ width ≤ `max_neurons`.
   - After each structural change, the **Adam optimizer is re-initialized**
     (simple and safe option; state is not partially transferred).

---

### Implementation notes

- Activations for entropy and pruning are collected using **forward hooks** on hidden layers.
- Gradient norms are collected after each `backward()` call.
- Adaptation decisions are made at **epoch boundaries**, based on statistics from the last epoch.
- Pruning uses **mean absolute activation per neuron** over the epoch to remove the least active neurons.
- When growing a layer, existing weights are preserved; **new neurons** are initialized with the default
  small random initialization of `nn.Linear`.

---

### Example commands

**Adaptive MLP (GISA-like):**

```bash
python run_mnist.py --mode adaptive --epochs 20 --hidden_sizes 128,64 --lambda 0.5
```

**Fixed MLP baseline:**

```bash
python run_mnist.py --mode fixed --epochs 20 --hidden_sizes 128,64
```

**MLP with dropout baseline:**

```bash
python run_mnist.py --mode dropout --epochs 20 --hidden_sizes 128,64
```

After training, inspect:

- CSV log under `outputs/logs/`
- Plots under `outputs/plots/`
- Best model checkpoint under `outputs/checkpoints/`

