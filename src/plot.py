import os
from typing import List

import matplotlib.pyplot as plt
import pandas as pd


def _get_layer_indices(df: pd.DataFrame, prefix: str) -> List[int]:
    indices: List[int] = []
    for col in df.columns:
        if col.startswith(prefix):
            try:
                idx = int(col[len(prefix) :])
                indices.append(idx)
            except ValueError:
                continue
    return sorted(set(indices))


def plot_accuracy(df: pd.DataFrame, output_dir: str, mode: str) -> None:
    plt.figure()
    plt.plot(df["epoch"], df["train_acc"], label="Train acc")
    plt.plot(df["epoch"], df["test_acc"], label="Test acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"Accuracy vs Epoch ({mode})")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    path = os.path.join(output_dir, f"accuracy_{mode}.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def plot_loss(df: pd.DataFrame, output_dir: str, mode: str) -> None:
    plt.figure()
    plt.plot(df["epoch"], df["train_loss"], label="Train loss")
    plt.plot(df["epoch"], df["test_loss"], label="Test loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Loss vs Epoch ({mode})")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    path = os.path.join(output_dir, f"loss_{mode}.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def plot_per_layer_metric(
    df: pd.DataFrame, output_dir: str, mode: str, metric_prefix: str, ylabel: str
) -> None:
    layer_indices = _get_layer_indices(df, metric_prefix)
    if not layer_indices:
        return
    plt.figure()
    for idx in layer_indices:
        col = f"{metric_prefix}{idx}"
        plt.plot(df["epoch"], df[col], label=f"Layer {idx}")
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(f"{ylabel} vs Epoch ({mode})")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    filename = f"{metric_prefix.rstrip('_')}_{mode}.png"
    path = os.path.join(output_dir, filename)
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def generate_all_plots(csv_path: str, output_dir: str, mode: str) -> None:
    """
    Generate and save all required plots from a CSV log file.
    """
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(csv_path)

    plot_accuracy(df, output_dir, mode)
    plot_loss(df, output_dir, mode)

    # Neuron counts per layer vs epoch.
    plot_per_layer_metric(df, output_dir, mode, metric_prefix="width_l", ylabel="Neurons")

    # Entropy per layer vs epoch.
    plot_per_layer_metric(
        df, output_dir, mode, metric_prefix="entropy_l", ylabel="Entropy"
    )

    # Gradient variance per layer vs epoch.
    plot_per_layer_metric(
        df, output_dir, mode, metric_prefix="grad_var_l", ylabel="Grad variance"
    )

    # Structural index per layer vs epoch.
    plot_per_layer_metric(df, output_dir, mode, metric_prefix="S_l", ylabel="Structural index")

