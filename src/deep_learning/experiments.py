import numpy as np
import pandas as pd
import pennylane as qml
from pennylane import numpy as pnp

from src.deep_learning.circuits import build_classifier_qnode, build_landscape_qnode
from src.deep_learning.data import load_moons_dataset


def estimate_gradient_variance(
    n_qubits: int,
    n_layers: int,
    architecture: str,
    cost_type: str,
    n_samples: int = 40,
    seed: int = 42,
) -> float:
    """Estimate Var(dC / dtheta_0) over random uniform initializations."""
    rng = np.random.default_rng(seed)
    qnode = build_landscape_qnode(n_qubits, architecture=architecture, cost_type=cost_type)
    grad_fn = qml.grad(qnode)

    grads = []
    for _ in range(n_samples):
        raw_weights = rng.uniform(0.0, 2 * np.pi, size=(n_layers, n_qubits, 2))
        weights = pnp.array(raw_weights, requires_grad=True)
        grad = grad_fn(weights)
        grads.append(float(grad[0, 0, 0]))

    return float(np.var(grads))


def run_qubit_scaling_experiment(
    qubit_counts=(2, 4, 6, 8),
    n_layers: int = 4,
    n_samples: int = 40,
) -> pd.DataFrame:
    """Compare gradient variance across qubit counts for 3 regimes."""
    configs = [
        ("HEA + Global Cost (Barren)", "hea", "global"),
        ("HEA + Local Cost (Trainable)", "hea", "local"),
        ("Unentangled + Local Cost (Baseline)", "unentangled", "local"),
    ]
    rows = []
    for label, arch, cost in configs:
        for n_q in qubit_counts:
            var = estimate_gradient_variance(
                n_qubits=n_q,
                n_layers=n_layers,
                architecture=arch,
                cost_type=cost,
                n_samples=n_samples,
            )
            rows.append(
                {
                    "experiment": "qubit_scaling",
                    "config": label,
                    "n_qubits": n_q,
                    "n_layers": n_layers,
                    "grad_variance": var,
                }
            )
    return pd.DataFrame(rows)


def run_depth_scaling_experiment(
    n_qubits: int = 6,
    depths=(1, 2, 4, 6, 8),
    n_samples: int = 40,
) -> pd.DataFrame:
    """Show how increasing circuit depth flattens gradients for a fixed qubit count."""
    configs = [
        ("HEA + Global Cost", "hea", "global"),
        ("HEA + Local Cost", "hea", "local"),
    ]
    rows = []
    for label, arch, cost in configs:
        for depth in depths:
            var = estimate_gradient_variance(
                n_qubits=n_qubits,
                n_layers=depth,
                architecture=arch,
                cost_type=cost,
                n_samples=n_samples,
            )
            rows.append(
                {
                    "experiment": "depth_scaling",
                    "config": label,
                    "n_qubits": n_qubits,
                    "n_layers": depth,
                    "grad_variance": var,
                }
            )
    return pd.DataFrame(rows)


def train_qnn_classifier(
    n_qubits: int = 6,
    n_layers: int = 2,
    architecture: str = "hea",
    cost_type: str = "local",
    init_scale: float = 0.1,
    epochs: int = 20,
    batch_size: int = 20,
    lr: float = 0.08,
    seed: int = 42,
):
    """Train a QNN on make_moons and track training loss & test accuracy."""
    rng = np.random.default_rng(seed)
    X_train, X_test, y_train, y_test = load_moons_dataset(seed=seed)
    qnode = build_classifier_qnode(n_qubits, architecture=architecture, cost_type=cost_type)

    weights = pnp.array(
        rng.uniform(-init_scale, init_scale, size=(n_layers, n_qubits, 2)),
        requires_grad=True,
    )
    opt = qml.AdamOptimizer(stepsize=lr)

    def batch_loss(w, X_b, y_b):
        preds = pnp.stack([qnode(x, w) for x in X_b])
        return pnp.mean((preds - y_b) ** 2)

    history = {"epoch": [], "train_loss": [], "test_acc": []}

    for epoch in range(1, epochs + 1):
        idx = rng.choice(len(X_train), size=batch_size, replace=False)
        X_b = pnp.array(X_train[idx], requires_grad=False)
        y_b = pnp.array(y_train[idx], requires_grad=False)

        weights, loss_val = opt.step_and_cost(lambda w: batch_loss(w, X_b, y_b), weights)

        # Evaluate on held-out test set
        test_preds = np.array([1.0 if float(qnode(x, weights)) >= 0 else -1.0 for x in X_test])
        test_acc = float(np.mean(test_preds == y_test) * 100.0)

        history["epoch"].append(epoch)
        history["train_loss"].append(float(loss_val))
        history["test_acc"].append(test_acc)

    return pd.DataFrame(history)