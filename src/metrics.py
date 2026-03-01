from collections import deque
from typing import Deque, Dict, List, Tuple

import numpy as np
import torch
from torch import nn


class GradStats:
    """
    Tracks gradient norms over a rolling window and computes variance per layer.
    """

    def __init__(self, num_layers: int, window_size: int = 20) -> None:
        self.window_size = window_size
        self.grad_windows: Dict[int, Deque[float]] = {
            i: deque(maxlen=window_size) for i in range(num_layers)
        }

    def update(self, layers: List[nn.Linear]) -> None:
        """
        Update gradient statistics using the current gradients of each layer.
        """
        for idx, layer in enumerate(layers):
            if layer.weight.grad is None:
                continue
            grad_norm = layer.weight.grad.detach().norm(p=2).item()
            self.grad_windows[idx].append(grad_norm)

    def get_variances(self) -> Dict[int, float]:
        """
        Return gradient norm variance G_l for each layer.
        """
        variances: Dict[int, float] = {}
        for idx, dq in self.grad_windows.items():
            if len(dq) < 2:
                variances[idx] = 0.0
            else:
                arr = np.array(dq, dtype=np.float32)
                variances[idx] = float(np.var(arr, ddof=1))
        return variances


class ActivationStats:
    """
    Collects activations via forward hooks for each hidden layer and computes:
      - histogram-based entropy H_l
      - mean |activation| per neuron for pruning
    """

    def __init__(self, max_samples: int = 10000) -> None:
        self.max_samples = max_samples
        self.handles: List[torch.utils.hooks.RemovableHandle] = []
        self.samples: Dict[int, List[float]] = {}
        self.sum_abs: Dict[int, torch.Tensor] = {}
        self.count: Dict[int, int] = {}

    def attach(self, layers: List[nn.Module]) -> None:
        """
        Register forward hooks on the given list of hidden layers.
        """
        self.clear()
        self.samples = {i: [] for i in range(len(layers))}
        self.sum_abs = {}
        self.count = {i: 0 for i in range(len(layers))}

        for idx, layer in enumerate(layers):

            def hook(
                module: nn.Module, inputs, output, layer_idx: int = idx
            ) -> None:
                with torch.no_grad():
                    # Use post-ReLU activations (apply ReLU here to the linear output).
                    act = torch.relu(output.detach())
                    # Assume shape (batch, units, ...)
                    if act.dim() > 2:
                        act_flat_units = act.view(act.size(0), act.size(1), -1).mean(
                            dim=2
                        )
                    else:
                        act_flat_units = act

                    # Per-neuron mean |activation| accumulation.
                    abs_act = act_flat_units.abs()
                    if layer_idx not in self.sum_abs:
                        self.sum_abs[layer_idx] = torch.zeros(
                            abs_act.size(1), device=abs_act.device
                        )
                    # Resize if structure changed mid-epoch (defensive).
                    if self.sum_abs[layer_idx].numel() != abs_act.size(1):
                        self.sum_abs[layer_idx] = torch.zeros(
                            abs_act.size(1), device=abs_act.device
                        )
                        self.count[layer_idx] = 0

                    self.sum_abs[layer_idx] += abs_act.sum(dim=0)
                    self.count[layer_idx] += abs_act.size(0)

                    # Samples for entropy (flatten all activations).
                    flat = act_flat_units.view(-1)
                    if self.max_samples is not None:
                        remaining = self.max_samples - len(self.samples[layer_idx])
                        if remaining > 0:
                            # Take first 'remaining' values.
                            sample_vals = flat[:remaining].cpu().tolist()
                            self.samples[layer_idx].extend(sample_vals)

            handle = layer.register_forward_hook(hook)
            self.handles.append(handle)

    def clear(self) -> None:
        """
        Remove hooks and reset internal buffers.
        """
        for h in self.handles:
            h.remove()
        self.handles = []
        self.samples = {}
        self.sum_abs = {}
        self.count = {}

    def reset_epoch(self) -> None:
        """
        Reset per-epoch statistics (samples and activation aggregates).
        """
        for k in self.samples.keys():
            self.samples[k] = []
        self.sum_abs = {}
        for k in list(self.count.keys()):
            self.count[k] = 0

    def compute_entropies(self, bins: int = 30, eps: float = 1e-8) -> Dict[int, float]:
        """
        Compute normalized entropy H_l for each layer using histogram of activations.
        Entropy is normalized by log(B) to lie in [0, 1].
        """
        entropies: Dict[int, float] = {}
        log_b = float(np.log(bins))

        for idx, values in self.samples.items():
            if not values:
                entropies[idx] = 0.0
                continue
            arr = np.asarray(values, dtype=np.float32)
            vmin, vmax = float(arr.min()), float(arr.max())
            if vmin == vmax:
                entropies[idx] = 0.0
                continue
            hist, _ = np.histogram(arr, bins=bins, range=(vmin, vmax))
            total = hist.sum()
            if total == 0:
                entropies[idx] = 0.0
                continue
            p = hist.astype(np.float32) / float(total)
            H = float(-(p * np.log(p + eps)).sum())
            entropies[idx] = H / log_b if log_b > 0 else 0.0

        return entropies

    def compute_mean_abs_activations(self) -> Dict[int, torch.Tensor]:
        """
        Compute mean |activation| per neuron for each layer.
        """
        means: Dict[int, torch.Tensor] = {}
        for idx, sum_tensor in self.sum_abs.items():
            count = self.count.get(idx, 0)
            if count <= 0:
                means[idx] = torch.zeros_like(sum_tensor)
            else:
                means[idx] = sum_tensor / float(count)
        return means


def compute_structural_index(
    grad_variances: Dict[int, float],
    entropies: Dict[int, float],
    lambda_struct: float = 0.5,
    eps: float = 1e-8,
) -> Tuple[Dict[int, float], Dict[int, float], Dict[int, float]]:
    """
    Compute structural index S_l for each layer:

        S_l = lambda * G_l_norm + (1 - lambda) * (1 - H_l_norm)

    where:
      - G_l_norm is min-max normalized gradient variance across layers
      - H_l_norm is already normalized entropy in [0, 1]

    Returns:
      - G_l_norm per layer
      - H_l_norm per layer
      - S_l per layer
    """
    layer_indices = sorted(set(grad_variances.keys()) | set(entropies.keys()))

    G_vals = np.array([grad_variances.get(i, 0.0) for i in layer_indices], dtype=np.float32)
    G_min = float(G_vals.min()) if G_vals.size > 0 else 0.0
    G_max = float(G_vals.max()) if G_vals.size > 0 else 0.0
    denom = G_max - G_min
    if denom < eps:
        G_norm_arr = np.zeros_like(G_vals)
    else:
        G_norm_arr = (G_vals - G_min) / (denom + eps)

    G_norm: Dict[int, float] = {}
    H_norm: Dict[int, float] = {}
    S: Dict[int, float] = {}
    for idx, g_norm_val in zip(layer_indices, G_norm_arr):
        h_norm_val = float(entropies.get(idx, 0.0))
        G_norm[idx] = float(g_norm_val)
        H_norm[idx] = h_norm_val
        S[idx] = float(lambda_struct * g_norm_val + (1.0 - lambda_struct) * (1.0 - h_norm_val))

    return G_norm, H_norm, S

