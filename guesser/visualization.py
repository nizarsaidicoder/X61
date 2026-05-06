import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

def plot_training_errors(errors: list[float]) -> None:
    plt.plot(errors)
    plt.xlabel('Epochs')
    plt.ylabel('Error')
    plt.title('Erreur par iteration')
    plt.show()

def plot_perceptron_weights(weights: NDArray[np.float64]) -> None:
    weights_img = weights.reshape((28, 28))
    plt.imshow(weights_img, cmap='RdBu', interpolation='nearest')
    plt.colorbar(label='Poids')
    plt.title('Visualisation des poids du Perceptron')
    plt.axis('off')
    plt.show()

def show_mnist_image(image: np.ndarray) -> None:
    reshaped = image.flatten().reshape((28, 28))
    plt.imshow(reshaped, cmap='gray')
    plt.axis('off')
    plt.show()
    
def plot_weight_heatmap(weights: NDArray[np.float64]):
    """Displays the perceptron's weights as a 28x28 heatmap."""
    plt.figure(figsize=(6, 5))
    weights_img = weights.reshape((28, 28))
    plt.imshow(weights_img, cmap='RdBu', interpolation='nearest')
    plt.colorbar(label='Weight Intensity')
    plt.title('Perceptron Weight Heatmap (Feature Importance)')
    plt.axis('off')
    plt.show()

def plot_prediction_grid(images: NDArray[np.float32], 
                         predictions: list[int], 
                         actuals: list[int], 
                         rows: int = 2, 
                         cols: int = 5):
    """Displays a grid of images with AI guesses and actual labels."""
    fig, axes = plt.subplots(rows, cols, figsize=(15, 7))
    axes = axes.flatten()

    for i in range(len(images)):
        if i >= rows * cols:
            break
            
        img = images[i].reshape((28, 28))
        axes[i].imshow(img, cmap='gray')
        
        color = 'green' if predictions[i] == actuals[i] else 'red'
        title = f"AI: {predictions[i]}\nActual: {actuals[i]}"
        
        axes[i].set_title(title, color=color, fontsize=10)
        axes[i].axis('off')

    plt.tight_layout()
    plt.show()