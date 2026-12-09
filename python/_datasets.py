"""Shared toy datasets reused across every ESL chapter notebook in this folder.
Run via `from _datasets import *` as the first code cell of each chapter notebook.
"""
import numpy as np

RNG = np.random.default_rng(42)

# --- Dataset 1: 1-D regression toy, y = 2*sin(2*pi*x) + noise ---
n_reg1 = 100
x1 = np.sort(RNG.uniform(0, 1, n_reg1))
y1 = 2 * np.sin(2 * np.pi * x1) + RNG.normal(0, 0.5, n_reg1)

# --- Dataset 2: multi-feature regression, p=20, only 5 features truly matter ---
n_reg2, p_reg2 = 100, 20
X2 = RNG.normal(0, 1, size=(n_reg2, p_reg2))
beta_true = np.zeros(p_reg2)
beta_true[:5] = [3, -2, 1.5, 0, -1]   # feature 3 (index 3) is a decoy with coef 0
y2 = X2 @ beta_true + RNG.normal(0, 1, n_reg2)


def make_moons_np(n_samples=300, noise=0.2, rng=RNG):
    """Replicates sklearn's make_moons formula without requiring sklearn at import time."""
    n_out, n_in = n_samples // 2, n_samples - n_samples // 2
    outer_x = np.cos(np.linspace(0, np.pi, n_out))
    outer_y = np.sin(np.linspace(0, np.pi, n_out))
    inner_x = 1 - np.cos(np.linspace(0, np.pi, n_in))
    inner_y = 1 - np.sin(np.linspace(0, np.pi, n_in)) - 0.5
    X = np.vstack([np.column_stack([outer_x, outer_y]), np.column_stack([inner_x, inner_y])])
    y = np.hstack([np.zeros(n_out), np.ones(n_in)])
    X += rng.normal(0, noise, X.shape)
    return X, y.astype(int)


# --- Dataset 3: two-moons binary classification ---
X3, y3 = make_moons_np(300, noise=0.25)

# --- Dataset 4: iris (multiclass) ---
from sklearn.datasets import load_iris
iris = load_iris()
X4, y4 = iris.data, iris.target
feat_names4, class_names4 = iris.feature_names, iris.target_names

print("Toy datasets ready:")
print(f"  reg1 (1D):       x1{x1.shape}, y1{y1.shape}")
print(f"  reg2 (multi-p):  X2{X2.shape}, y2{y2.shape}")
print(f"  moons (2-class): X3{X3.shape}, y3{y3.shape}, classes={np.unique(y3)}")
print(f"  iris (3-class):  X4{X4.shape}, y4{y4.shape}, classes={class_names4}")
