from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def plot_qubit_scaling(df: pd.DataFrame, output_path: Path):
    plt.figure(figsize=(8, 5))
    for label, group in df.groupby("config"):
        plt.plot(
            group["n_qubits"],
            group["grad_variance"].clip(lower=1e-10),
            marker="o",
            linewidth=2,
            label=label,
        )
    plt.yscale("log")
    plt.xlabel("Number of Qubits (n)")
    plt.ylabel("Gradient Variance  Var(∂C / ∂θ₀)  [log scale]")
    plt.title("Barren Plateau: Gradient Variance vs. Qubit Count")
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_depth_scaling(df: pd.DataFrame, output_path: Path):
    plt.figure(figsize=(8, 5))
    for label, group in df.groupby("config"):
        plt.plot(
            group["n_layers"],
            group["grad_variance"].clip(lower=1e-10),
            marker="s",
            linewidth=2,
            label=label,
        )
    plt.yscale("log")
    plt.xlabel("Circuit Depth (Number of Layers L)")
    plt.ylabel("Gradient Variance  Var(∂C / ∂θ₀)  [log scale]")
    plt.title("Effect of Circuit Depth on Gradient Variance (n = 6 Qubits)")
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_training_comparison(
    barren_hist: pd.DataFrame,
    trainable_hist: pd.DataFrame,
    output_path: Path,
):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left: Training Loss
    axes[0].plot(
        barren_hist["epoch"],
        barren_hist["train_loss"],
        label="Deep HEA + Global Cost (Barren)",
        color="#d62728",
        linewidth=2,
    )
    axes[0].plot(
        trainable_hist["epoch"],
        trainable_hist["train_loss"],
        label="Shallow HEA + Local Cost (Trainable)",
        color="#1f77b4",
        linewidth=2,
    )
    axes[0].set_title("Training Loss (MSE) on make_moons")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    # Right: Test Accuracy
    axes[1].plot(
        barren_hist["epoch"],
        barren_hist["test_acc"],
        label="Deep HEA + Global Cost (Barren)",
        color="#d62728",
        linewidth=2,
    )
    axes[1].plot(
        trainable_hist["epoch"],
        trainable_hist["test_acc"],
        label="Shallow HEA + Local Cost (Trainable)",
        color="#1f77b4",
        linewidth=2,
    )
    axes[1].set_title("Test Accuracy (%) on Held-Out Split")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 105)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()