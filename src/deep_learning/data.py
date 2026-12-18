import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


def load_moons_dataset(n_samples: int = 200, noise: float = 0.15, seed: int = 42):
    """Create a scaled train/test split of the non-linear moons dataset."""
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=seed)

    # Convert labels from {0, 1} to {-1, +1} to align with Pauli-Z expectation [-1, 1]
    y = np.where(y == 0, -1.0, 1.0)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )

    # Scale features to [0, pi] for RY angle encoding
    scaler = MinMaxScaler(feature_range=(0.0, np.pi))
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test