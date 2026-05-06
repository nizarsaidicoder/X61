import matplotlib.pyplot as plt
import numpy as np

def display_prediction(image: np.ndarray, prediction: int, actual: int):
    """
    Displays the digit image with the AI's answer and the ground truth.
    """
    reshaped = image.flatten().reshape((28, 28))
    
    plt.figure(figsize=(5, 5))
    plt.imshow(reshaped, cmap='gray')
    
    # Determine color: green for correct, red for incorrect
    color = 'green' if prediction == actual else 'red'
    
    title_text = f"AI Prediction: {prediction}\nActual Label: {actual}"
    plt.title(title_text, color=color, fontsize=14, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    plt.show()