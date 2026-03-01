import argparse

from src.train import run_training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MNIST training with structurally adaptive MLP (GISA)."
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices=["adaptive", "fixed", "dropout"],
        default="adaptive",
        help="Training mode: adaptive | fixed | dropout",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument(
        "--hidden_sizes",
        type=str,
        default="128,64",
        help="Comma-separated hidden layer sizes, e.g. '128,64'",
    )
    parser.add_argument(
        "--lambda",
        dest="lambda_struct",
        type=float,
        default=0.5,
        help="Lambda weighting between gradient variance and activation entropy",
    )
    parser.add_argument(
        "--Tg",
        type=float,
        default=0.7,
        help="Growth threshold on structural index S_l",
    )
    parser.add_argument(
        "--Tp",
        type=float,
        default=0.3,
        help="Pruning threshold on structural index S_l",
    )
    parser.add_argument(
        "--k_grow",
        type=int,
        default=16,
        help="Number of neurons to add per growth step",
    )
    parser.add_argument(
        "--k_prune",
        type=int,
        default=8,
        help="Number of neurons to prune per pruning step",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="Number of warmup epochs before adaptation starts",
    )
    parser.add_argument(
        "--adapt_every",
        type=int,
        default=2,
        help="Adaptation frequency (in epochs)",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=30,
        help="Number of bins for activation entropy histogram",
    )
    parser.add_argument(
        "--window_N",
        type=int,
        default=20,
        help="Rolling window size for gradient norm variance",
    )
    parser.add_argument(
        "--min_neurons",
        type=int,
        default=16,
        help="Minimum number of neurons per hidden layer",
    )
    parser.add_argument(
        "--max_neurons",
        type=int,
        default=512,
        help="Maximum number of neurons per hidden layer",
    )
    parser.add_argument(
        "--max_act_samples",
        type=int,
        default=10000,
        help="Maximum activation samples per layer for entropy estimation",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="./data",
        help="Directory for MNIST data",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./outputs",
        help="Directory to store logs, checkpoints and plots",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=2,
        help="Number of DataLoader workers",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cpu", "cuda"],
        help="Device to use (cpu or cuda)",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_training(args)


if __name__ == "__main__":
    main()

