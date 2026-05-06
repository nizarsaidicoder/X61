import numpy as np
from numpy.typing import NDArray
from typing import Callable
from activation import heavyside
from visualization import plot_training_errors

class Perceptron:
    def __init__(self, 
                 dim: int = 2, 
                 activation_function: Callable[[float], int] = heavyside, 
                 learning_rate: float = 1.0, 
                 adjustment_factor: float = 1.0):
        self.bias = float(np.random.rand())
        self.weights: NDArray[np.float64] = np.random.rand(dim)
        self.activation_function = activation_function
        self.learning_rate = learning_rate
        self.adjustment_factor = adjustment_factor

    def output(self, x: NDArray[np.float64]) -> int:
        return self.activation_function(float(np.dot(x, self.weights) + self.bias))

    def train(self, x_data: NDArray[np.float64], y_data: NDArray[np.int64], nb_epoch: int = 100, to_plot: bool = True) -> None:
        errors: list[float] = []
        for iteration in range(nb_epoch):
            total_error = 0
            for idx, x_i in enumerate(x_data):
                y_predicted = self.output(x_i)
                diff = int(y_data[idx]) - y_predicted
                total_error += abs(diff)
                
                update = diff * self.learning_rate
                self.weights += update * x_i
                self.bias += update

            self.learning_rate *= self.adjustment_factor
            errors.append(total_error)
            print(f'Iteration {iteration + 1}/{nb_epoch}, Error: {total_error}')
        
        if to_plot:
            plot_training_errors(errors)

    def calculate_accuracy(self, x_test: NDArray[np.float64], y_test: NDArray[np.int64]) -> float:
        predictions = np.array([self.output(xi) for xi in x_test])
        accuracy = np.mean(predictions == y_test)
        print(f'Précision: {accuracy * 100:.2f}%')
        return accuracy