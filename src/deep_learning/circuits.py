import numpy as np
import pennylane as qml


def _apply_ansatz(weights, n_qubits: int, architecture: str):
    """Apply parameterized rotation and optional entanglement layers."""
    n_layers = weights.shape[0]
    for layer in range(n_layers):
        for q in range(n_qubits):
            qml.RY(weights[layer, q, 0], wires=q)
            qml.RZ(weights[layer, q, 1], wires=q)

        if architecture == "hea" and n_qubits > 1:
            for q in range(n_qubits - 1):
                qml.CNOT(wires=[q, q + 1])
            if n_qubits > 2:
                qml.CNOT(wires=[n_qubits - 1, 0])


def _get_observable(n_qubits: int, cost_type: str):
    """Return either a Global (all-qubit) or Local (single-qubit) Pauli-Z observable."""
    if cost_type == "global" and n_qubits > 1:
        return qml.prod(*[qml.PauliZ(i) for i in range(n_qubits)])
    return qml.PauliZ(0)


def build_landscape_qnode(n_qubits: int, architecture: str = "hea", cost_type: str = "global"):
    """QNode for measuring gradient variance at random initializations."""
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, diff_method="backprop")
    def circuit(weights):
        # Fixed initial rotation avoids starting at a trivial eigenstate of Z
        for q in range(n_qubits):
            qml.RY(np.pi / 4, wires=q)
        _apply_ansatz(weights, n_qubits, architecture)
        return qml.expval(_get_observable(n_qubits, cost_type))

    return circuit


def build_classifier_qnode(n_qubits: int, architecture: str = "hea", cost_type: str = "local"):
    """QNode for supervised binary classification with angle-encoded features."""
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, diff_method="backprop")
    def circuit(x, weights):
        # Angle-encode 2D input features across all qubits
        for q in range(n_qubits):
            qml.RY(x[q % len(x)], wires=q)
        _apply_ansatz(weights, n_qubits, architecture)
        return qml.expval(_get_observable(n_qubits, cost_type))

    return circuit