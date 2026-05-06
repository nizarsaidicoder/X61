import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_blobs
from typing import cast
from numpy.typing import NDArray

def load_and_split_mnist(filepath: str, test_size: float = 0.25):
    data = pd.read_csv(filepath)
    return train_test_split(data, test_size=test_size, random_state=1, shuffle=True)

def filter_mnist_digits(df: pd.DataFrame, digits: list[int], count: int):
    filtered = df[df.iloc[:, 0].isin(digits)]
    subset = filtered.head(count)
    
    y = subset.iloc[:, 0].values.astype(np.int64)
    x = subset.iloc[:, 1:].values.astype(np.float32) / 255.0
    return x, y

def make_blobs_xy(dim: int, n_samples: int=1000, random_state: int=12) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    blobs = make_blobs(n_features=dim, centers=2, n_samples=n_samples, random_state=random_state)
    x_values, y_values = blobs[0], blobs[1]
    return cast(NDArray[np.float64], x_values.astype(float)), cast(NDArray[np.int64], y_values.astype(int))