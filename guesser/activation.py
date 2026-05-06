import numpy as np

def heavyside(x: float) -> int:
    return 1 if x > 0 else 0

def softmax(x: np.ndarray) -> np.ndarray:
    exp_x = np.exp(x - np.max(x, axis=0, keepdims=True))
    return exp_x / exp_x.sum(axis=0, keepdims=True)