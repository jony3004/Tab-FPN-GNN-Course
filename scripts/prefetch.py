
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from tabpfn import TabPFNClassifier  # noqa: E402
from tabpfn.model_loading import ModelVersion  # noqa: E402

from src.data import CC18_NUMERICAL_18, load_dataset  # noqa: E402


def main():
    print("Downloading TabPFN v2 checkpoint (tiny dummy fit on CPU)...")
    clf = TabPFNClassifier.create_default_for_version(
        ModelVersion.V2, n_estimators=1, device="cpu"
    )
    X = np.random.default_rng(0).normal(size=(8, 3))
    y = np.array([0, 1] * 4)
    clf.fit(X, y)
    clf.predict(X[:2])
    print("  model OK")

    for name in CC18_NUMERICAL_18:
        X, y = load_dataset(name)
        print(f"  {name}: X={X.shape}, classes={len(np.unique(y))}")
    print("All datasets cached. Ready for sbatch.")


if __name__ == "__main__":
    main()
