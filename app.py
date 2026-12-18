import numpy as np
import streamlit as st

from src.deep_learning.experiments import estimate_gradient_variance, train_qnn_classifier

st.set_page_config(page_title="Barren Plateau Research Platform", layout="wide")
st.title("Barren Plateau Research Platform")
st.caption("Investigating how QNN architecture, depth, and cost functions affect trainability.")

with st.sidebar:
    st.header("QNN Architecture Controls")
    n_qubits = st.slider("Number of Qubits (n)", min_value=2, max_value=8, value=6, step=1)
    n_layers = st.slider("Circuit Depth (Layers L)", min_value=1, max_value=8, value=4, step=1)
    architecture = st.selectbox("Ansatz Architecture", ["hea", "unentangled"])
    cost_type = st.selectbox("Cost Observable", ["global", "local"])
    init_mode = st.selectbox("Initialization", ["Random Uniform [-π, π]", "Small-Angle [-0.2, 0.2]"])
    epochs = st.slider("Training Epochs", min_value=10, max_value=30, value=15, step=5)
    run_btn = st.button("Run Experiment", type="primary")

if run_btn:
    init_scale = np.pi if "Random" in init_mode else 0.2

    with st.spinner("Computing gradient variance across random initializations..."):
        grad_var = estimate_gradient_variance(
            n_qubits=n_qubits,
            n_layers=n_layers,
            architecture=architecture,
            cost_type=cost_type,
            n_samples=30,
        )

    with st.spinner("Training QNN on make_moons (160 train / 40 test)..."):
        hist = train_qnn_classifier(
            n_qubits=n_qubits,
            n_layers=n_layers,
            architecture=architecture,
            cost_type=cost_type,
            init_scale=init_scale,
            epochs=epochs,
        )

    col1, col2, col3 = st.columns(3)
    col1.metric("Gradient Variance", f"{grad_var:.2e}")
    col2.metric("Final Train Loss", f"{hist['train_loss'].iloc[-1]:.4f}")
    col3.metric("Final Test Accuracy", f"{hist['test_acc'].iloc[-1]:.1f}%")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Training Loss Curve")
        st.line_chart(hist.set_index("epoch")["train_loss"])
    with c2:
        st.subheader("Test Accuracy (%) Curve")
        st.line_chart(hist.set_index("epoch")["test_acc"])
else:
    st.info("Select your QNN architecture in the sidebar and click **Run Experiment**.")
