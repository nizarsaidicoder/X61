from data_loader import load_and_split_mnist, filter_mnist_digits
from model import Perceptron
from visualization import plot_weight_heatmap, plot_prediction_grid
import numpy as np

def main():
    train_df, test_df = load_and_split_mnist('data_mnist.zip')
    
    X_train, y_train = filter_mnist_digits(train_df, [1, 7], 300)
    y_train_binary = (y_train == 7).astype(int)

    if X_train.size == 0:
        return

    model = Perceptron(dim=X_train.shape[1], learning_rate=0.1)
    model.train(X_train, y_train_binary, nb_epoch=50, to_plot=True)

    plot_weight_heatmap(model.weights)

    X_test, y_test = filter_mnist_digits(test_df, [1, 7], 10)
    
    guesses = []
    actual_digits = []
    
    for i in range(len(X_test)):
        output = model.output(X_test[i])
        guesses.append(7 if output == 1 else 1)
        actual_digits.append(int(y_test[i]))

    plot_prediction_grid(X_test, guesses, actual_digits)

if __name__ == "__main__":
    main()