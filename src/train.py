import os
import random
from argparse import Namespace
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from .data import get_mnist_dataloaders
from .metrics import ActivationStats, GradStats, compute_structural_index
from .model import AdaptiveMLP
from . import plot as plot_module


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss_sum += loss.item() * labels.size(0)

            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = loss_sum / total
    acc = correct / total
    return avg_loss, acc


def init_model_and_optimizer(
    args: Namespace, device: torch.device
) -> Tuple[AdaptiveMLP, Adam]:
    hidden_sizes = [int(h) for h in args.hidden_sizes.split(",") if h]
    dropout_p = 0.5 if args.mode == "dropout" else 0.0

    model = AdaptiveMLP(
        input_size=784,
        hidden_sizes=hidden_sizes,
        output_size=10,
        dropout_p=dropout_p,
        min_neurons=args.min_neurons,
        max_neurons=args.max_neurons,
    ).to(device)

    optimizer = Adam(model.parameters(), lr=args.lr)
    return model, optimizer


def run_training(args: Namespace) -> None:
    """
    Main training loop for MNIST.

    Modes:
      - fixed:     no structural adaptation
      - dropout:   dropout regularization, no structural adaptation
      - adaptive:  gradient/entropy-based structural adaptation (GISA)
    """
    set_seed(args.seed)

    device = torch.device(
        "cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu"
    )

    train_loader, test_loader = get_mnist_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    model, optimizer = init_model_and_optimizer(args, device)
    criterion = nn.CrossEntropyLoss()

    num_layers = len(model.hidden_sizes)
    grad_stats = GradStats(num_layers=num_layers, window_size=args.window_N)
    activation_stats = ActivationStats(max_samples=args.max_act_samples)
    activation_stats.attach(list(model.layers))

    history_rows: List[Dict] = []
    best_test_acc = 0.0

    logs_dir = os.path.join(args.output_dir, "logs")
    ckpt_dir = os.path.join(args.output_dir, "checkpoints")
    plots_dir = os.path.join(args.output_dir, "plots")
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        activation_stats.reset_epoch()

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()

            # Update gradient statistics after backward.
            grad_stats.update(list(model.layers))

            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = correct / total

        # Evaluation on test set.
        test_loss, test_acc = evaluate(model, test_loader, device)

        # Compute per-layer metrics.
        grad_variances = grad_stats.get_variances()
        entropies = activation_stats.compute_entropies(bins=args.bins)
        mean_abs_acts = activation_stats.compute_mean_abs_activations()
        G_norm, H_norm, S = compute_structural_index(
            grad_variances=grad_variances,
            entropies=entropies,
            lambda_struct=args.lambda_struct,
        )

        # Store activation importance in the model for potential pruning.
        model.set_activation_importance(mean_abs_acts)

        # Structural adaptation (adaptive mode only).
        structure_changed = False
        if (
            args.mode == "adaptive"
            and epoch > args.warmup
            and (epoch - args.warmup) % args.adapt_every == 0
        ):
            for layer_idx in range(num_layers):
                width = model.hidden_sizes[layer_idx]
                s_val = S.get(layer_idx, 0.0)

                if s_val > args.Tg and width < args.max_neurons:
                    model.grow_layer(layer_idx, args.k_grow)
                    structure_changed = True
                elif s_val < args.Tp and width > args.min_neurons:
                    model.prune_layer(layer_idx, args.k_prune)
                    structure_changed = True

            if structure_changed:
                # Re-create Adam optimizer after structural change.
                # NOTE: This discards old optimizer state (simple and robust option).
                optimizer = Adam(model.parameters(), lr=args.lr)

                # Re-attach activation hooks to new layers.
                activation_stats.attach(list(model.layers))

                # Update number of layers if changed (it should remain the same here,
                # but we recompute defensively).
                num_layers = len(model.hidden_sizes)
                grad_stats = GradStats(num_layers=num_layers, window_size=args.window_N)

        # Logging.
        row: Dict = {
            "epoch": epoch,
            "mode": args.mode,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "test_loss": test_loss,
            "test_acc": test_acc,
        }

        # Per-layer logs.
        for layer_idx in range(num_layers):
            width = model.hidden_sizes[layer_idx]
            row[f"width_l{layer_idx}"] = width
            row[f"grad_var_l{layer_idx}"] = grad_variances.get(layer_idx, 0.0)
            row[f"G_norm_l{layer_idx}"] = G_norm.get(layer_idx, 0.0)
            row[f"entropy_l{layer_idx}"] = entropies.get(layer_idx, 0.0)
            row[f"H_norm_l{layer_idx}"] = H_norm.get(layer_idx, 0.0)
            row[f"S_l{layer_idx}"] = S.get(layer_idx, 0.0)

        history_rows.append(row)

        # Save best model checkpoint (by test accuracy).
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            ckpt_path = os.path.join(
                ckpt_dir, f"mnist_{args.mode}_best_seed{args.seed}.pth"
            )
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "args": vars(args),
                    "best_test_acc": best_test_acc,
                },
                ckpt_path,
            )

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
            f"test_loss={test_loss:.4f}, test_acc={test_acc:.4f}"
        )

    # Save CSV log.
    df = pd.DataFrame(history_rows)
    csv_path = os.path.join(
        logs_dir, f"mnist_{args.mode}_seed{args.seed}.csv"
    )
    df.to_csv(csv_path, index=False)

    # Generate plots.
    plot_module.generate_all_plots(csv_path, plots_dir, mode=args.mode)

