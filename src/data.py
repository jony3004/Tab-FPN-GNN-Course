"""Dataset loading and fixed splits.

The 18 purely-numerical, no-missing-value datasets from the OpenML-CC18 suite
used in the TabPFN paper (Hollmann et al., ICLR 2023, Table 7: all CC18
datasets with <= 2000 samples, <= 100 features, <= 10 classes, restricted to
those with only numerical features and no missing values).
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# name -> OpenML data_id
CC18_NUMERICAL_18 = {
    "balance-scale": 11,
    "mfeat-fourier": 14,
    "mfeat-karhunen": 16,
    "mfeat-morphological": 18,
    "mfeat-zernike": 22,
    "diabetes": 37,
    "vehicle": 54,
    "analcatdata_authorship": 458,
    "pc4": 1049,
    "pc3": 1050,
    "kc2": 1063,
    "pc1": 1068,
    "banknote-authentication": 1462,
    "blood-transfusion-service-center": 1464,
    "qsar-biodeg": 1494,
    "wdbc": 1510,
    "steel-plates-fault": 40982,
    "climate-model-simulation-crashes": 40994,
}


def load_dataset(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Load one dataset by name. Returns (X float64 [n, d], y int64 [n])."""
    data_id = CC18_NUMERICAL_18[name]
    bunch = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
    X = bunch.data.to_numpy(dtype=np.float64)
    y = LabelEncoder().fit_transform(bunch.target.to_numpy())
    assert not np.isnan(X).any(), f"{name}: unexpected NaNs"
    return X, y.astype(np.int64)


def fixed_split(X: np.ndarray, y: np.ndarray, seed: int):
    """50/50 stratified train/test split, deterministic in the seed.

    Mirrors the TabPFN paper's evaluation protocol (5 seeds, 50/50 splits).
    """
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.5, random_state=seed, stratify=y
    )
    return X_tr, X_te, y_tr, y_te
