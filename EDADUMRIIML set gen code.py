"""Create demo_features_clear_signal.csv (same layout as the built-in demo, stronger signal)."""
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

seed = 7
rng = np.random.default_rng(seed)
X, y = make_classification(n_samples=120, n_features=200, n_informative=20, n_redundant=10,
                           weights=[0.55, 0.45], class_sep=1.5, flip_y=0.01, random_state=seed)
X[rng.random(X.shape) < 0.01] = np.nan
cols = [f"ROI{i:03d}_{m}" for m in ("ALFF", "fALFF", "ReHo") for i in range(1, 68)][:200]
df = pd.DataFrame(X, columns=cols)
df.insert(0, "subject_id", [f"sub-{i:03d}" for i in range(len(df))])
df.insert(1, "label", np.where(y == 1, "AD", "CN"))
df["age"] = rng.integers(60, 85, len(df))
df["sex"] = rng.integers(0, 2, len(df))
df.to_csv("demo_features_clear_signal.csv", index=False)
