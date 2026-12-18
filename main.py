from pathlib import Path
import numpy as np
import pandas as pd

from src.deep_learning.experiments import (
    run_depth_scaling_experiment,
    run_qubit_scaling_experiment,
    train_qnn_classifier,
)
from src.deep_learning.plotting import (
    plot_depth_scaling,
    plot_qubit_scaling,
    plot_training_comparison,
)


def main():
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    print("1/3 Running Qubit Scaling experiment (Barren Plateau proof)...")
    qubit_df = run_qubit_scaling_experiment(qubit_counts=(2, 4, 6, 8), n_layers=4, n_samples=40)
    plot_qubit_scaling(qubit_df, results_dir / "barren_plateau_variance.png")

    print("2/3 Running Depth Scaling experiment...")
    depth_df = run_depth_scaling_experiment(n_qubits=6, depths=(1, 2, 4, 6, 8), n_samples=40)
    plot_depth_scaling(depth_df, results_dir / "depth_scaling.png")

    print("3/3 Training QNN classifiers on make_moons (Barren vs. Trainable)...")
    barren_hist = train_qnn_classifier(
        n_qubits=6,
        n_layers=6,
        architecture="hea",
        cost_type="global",
        init_scale=np.pi,
        epochs=20,
    )
    trainable_hist = train_qnn_classifier(
        n_qubits=6,
        n_layers=2,
        architecture="hea",
        cost_type="local",
        init_scale=0.2,
        epochs=20,
    )
    plot_training_comparison(
        barren_hist, trainable_hist, results_dir / "training_comparison.png"
    )

    # Save combined quantitative summary
    summary = pd.concat([qubit_df, depth_df], ignore_index=True)
    summary.to_csv(results_dir / "experiment_summary.csv", index=False)

    print("\n--- Final Classification Summary ---")
    print(
        f"Barren QNN    -> Final Train Loss: {barren_hist['train_loss'].iloc[-1]:.4f} | "
        f"Test Acc: {barren_hist['test_acc'].iloc[-1]:.1f}%"
    )
    print(
        f"Trainable QNN -> Final Train Loss: {trainable_hist['train_loss'].iloc[-1]:.4f} | "
        f"Test Acc: {trainable_hist['test_acc'].iloc[-1]:.1f}%"
    )
    print(f"\nAll plots and CSV saved to: {results_dir.resolve()}")


if __name__ == "__main__":
    main()