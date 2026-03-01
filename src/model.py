from typing import Dict, Iterable, List, Optional

import torch
from torch import nn


class AdaptiveMLP(nn.Module):
    """
    MLP with support for dynamic growth and pruning of hidden layers.

    The number of hidden units can be changed during training while preserving
    learned weights as much as possible. New neurons are initialized with
    standard Linear initialization (small random weights).
    """

    def __init__(
        self,
        input_size: int = 784,
        hidden_sizes: Iterable[int] = (128, 64),
        output_size: int = 10,
        dropout_p: float = 0.0,
        min_neurons: int = 16,
        max_neurons: int = 512,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_sizes: List[int] = list(hidden_sizes)
        self.dropout_p = dropout_p
        self.min_neurons = min_neurons
        self.max_neurons = max_neurons

        self.layers: nn.ModuleList = nn.ModuleList()
        self.output_layer: nn.Linear
        self.dropout = nn.Dropout(p=dropout_p) if dropout_p > 0.0 else None

        # Per-layer importance statistics (e.g., mean activations) used for pruning.
        self.activation_importance: Dict[int, torch.Tensor] = {}

        self._build_network()

    # ------------------------------------------------------------------
    # Network construction
    # ------------------------------------------------------------------
    def _build_network(self) -> None:
        layers: List[nn.Linear] = []
        prev_dim = self.input_size
        for h in self.hidden_sizes:
            layers.append(nn.Linear(prev_dim, h))
            prev_dim = h
        self.layers = nn.ModuleList(layers)
        self.output_layer = nn.Linear(prev_dim, self.output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)  # flatten MNIST images
        for layer in self.layers:
            x = layer(x)
            x = torch.relu(x)
            if self.dropout is not None:
                x = self.dropout(x)
        x = self.output_layer(x)
        return x

    # ------------------------------------------------------------------
    # Utilities for structural adaptation
    # ------------------------------------------------------------------
    def set_activation_importance(
        self, importance: Dict[int, torch.Tensor]
    ) -> None:
        """
        Store per-layer neuron importance scores (e.g., mean |activation|).

        Keys correspond to hidden layer indices [0, ..., L-1].
        """
        # Clone to avoid accidental in-place modifications from outside.
        self.activation_importance = {
            idx: tensor.detach().clone().cpu() for idx, tensor in importance.items()
        }

    def _rebuild_with_new_hidden_sizes(
        self,
        new_hidden_sizes: List[int],
        keep_indices_per_layer: Optional[Dict[int, torch.Tensor]] = None,
    ) -> None:
        """
        Rebuild the MLP with new hidden sizes, copying compatible weights.

        If keep_indices_per_layer is provided for a given layer index, only the
        selected neurons (rows) are preserved for that layer and corresponding
        incoming weights in the next layer.
        """
        device = next(self.parameters()).device

        old_layers: List[nn.Linear] = list(self.layers)
        old_output: nn.Linear = self.output_layer

        new_layers: List[nn.Linear] = []
        prev_in = self.input_size

        for i, h in enumerate(new_hidden_sizes):
            new_layer = nn.Linear(prev_in, h).to(device)
            if i < len(old_layers):
                old_layer = old_layers[i]
                with torch.no_grad():
                    if keep_indices_per_layer and i in keep_indices_per_layer:
                        keep_idx = keep_indices_per_layer[i].to(old_layer.weight.device)
                        # Rows correspond to neurons to keep.
                        selected_w = old_layer.weight[keep_idx, :]
                        selected_b = (
                            old_layer.bias[keep_idx] if old_layer.bias is not None else None
                        )
                        out_dim = min(h, selected_w.size(0))
                        in_dim = min(prev_in, selected_w.size(1))
                        new_layer.weight[:out_dim, :in_dim] = selected_w[:out_dim, :in_dim]
                        if selected_b is not None:
                            new_layer.bias[:out_dim] = selected_b[:out_dim]
                    else:
                        out_dim = min(h, old_layer.out_features)
                        in_dim = min(prev_in, old_layer.in_features)
                        new_layer.weight[:out_dim, :in_dim] = old_layer.weight[
                            :out_dim, :in_dim
                        ]
                        if old_layer.bias is not None:
                            new_layer.bias[:out_dim] = old_layer.bias[:out_dim]
            new_layers.append(new_layer)
            prev_in = h

        # Output layer: potentially adjust input dimension if last hidden size changed.
        new_output = nn.Linear(prev_in, self.output_size).to(device)
        with torch.no_grad():
            in_dim = min(prev_in, old_output.in_features)
            out_dim = min(self.output_size, old_output.out_features)
            if keep_indices_per_layer and len(new_hidden_sizes) > 0:
                last_idx = len(new_hidden_sizes) - 1
                if last_idx in keep_indices_per_layer:
                    keep_idx_last = keep_indices_per_layer[last_idx].to(
                        old_output.weight.device
                    )
                    selected_w = old_output.weight[:, keep_idx_last]
                    new_output.weight[:out_dim, :in_dim] = selected_w[:, :in_dim]
                    if old_output.bias is not None:
                        new_output.bias[:out_dim] = old_output.bias[:out_dim]
                else:
                    new_output.weight[:out_dim, :in_dim] = old_output.weight[
                        :out_dim, :in_dim
                    ]
                    if old_output.bias is not None:
                        new_output.bias[:out_dim] = old_output.bias[:out_dim]
            else:
                new_output.weight[:out_dim, :in_dim] = old_output.weight[
                    :out_dim, :in_dim
                ]
                if old_output.bias is not None:
                    new_output.bias[:out_dim] = old_output.bias[:out_dim]

        self.hidden_sizes = list(new_hidden_sizes)
        self.layers = nn.ModuleList(new_layers)
        self.output_layer = new_output

    def grow_layer(self, layer_idx: int, k: int) -> None:
        """
        Grow a hidden layer by k neurons.

        Existing neurons keep their learned weights; new neurons are randomly
        initialized by the Linear layer's default initialization.
        """
        if layer_idx < 0 or layer_idx >= len(self.hidden_sizes):
            raise IndexError("Invalid layer_idx for grow_layer")

        current = self.hidden_sizes[layer_idx]
        target = min(current + k, self.max_neurons)
        if target <= current:
            return

        new_hidden_sizes = list(self.hidden_sizes)
        new_hidden_sizes[layer_idx] = target
        self._rebuild_with_new_hidden_sizes(new_hidden_sizes)

    def prune_layer(self, layer_idx: int, k: int) -> None:
        """
        Prune k neurons from a hidden layer.

        Neurons with the smallest mean activation magnitude (over the last
        epoch) are removed by default. If no activation statistics are
        available, neurons with the smallest outgoing weight norms are removed.
        """
        if layer_idx < 0 or layer_idx >= len(self.hidden_sizes):
            raise IndexError("Invalid layer_idx for prune_layer")

        current = self.hidden_sizes[layer_idx]
        if current <= self.min_neurons:
            return

        # Enforce minimal size constraint.
        k_eff = min(k, current - self.min_neurons)
        if k_eff <= 0:
            return

        layer: nn.Linear = self.layers[layer_idx]
        device = layer.weight.device

        if layer_idx in self.activation_importance:
            importance = self.activation_importance[layer_idx].to(device)
        else:
            # Fallback: use outgoing weight L2 norms as importance.
            importance = layer.weight.data.norm(p=2, dim=1)

        if importance.numel() != current:
            # Safety check; fall back to uniform (no-op) if mismatch.
            return

        num_keep = current - k_eff
        if num_keep <= 0:
            return

        # Keep neurons with largest importance.
        keep_idx = torch.topk(importance, k=num_keep, largest=True).indices
        keep_idx, _ = torch.sort(keep_idx)

        new_hidden_sizes = list(self.hidden_sizes)
        new_hidden_sizes[layer_idx] = num_keep
        keep_indices_per_layer: Dict[int, torch.Tensor] = {layer_idx: keep_idx}

        self._rebuild_with_new_hidden_sizes(
            new_hidden_sizes=new_hidden_sizes,
            keep_indices_per_layer=keep_indices_per_layer,
        )

