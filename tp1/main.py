import numpy as np
import matplotlib.pyplot as plt
from itertools import permutations
from typing import List, Tuple, Optional

def init_cities(n: int) -> np.ndarray:
    """Generate n cities with coordinates (x, y) in range [0, 1]."""
    return np.random.rand(n, 2)

def draw_tour(
    cities: np.ndarray, 
    tour: np.ndarray, 
    optimal_tour: Optional[np.ndarray] = None
) -> None:
    """
    Plot city positions and the designated cyclic path.
    Optionally overlays the optimal route in a different style.
    """
    plt.figure(figsize=(10, 8))
    
    # Plot current tour
    if tour.size > 0:
        path_indices = list(tour) + [tour[0]]
        path = cities[path_indices]
        plt.plot(path[:, 0], path[:, 1], 'o-', color='blue', alpha=0.6, label='Current Tour')

    # Plot optimal tour if provided
    if optimal_tour is not None and optimal_tour.size > 0:
        opt_indices = list(optimal_tour) + [optimal_tour[0]]
        opt_path = cities[opt_indices]
        plt.plot(opt_path[:, 0], opt_path[:, 1], '--', color='red', linewidth=2, label='Optimal Tour')
    
    # Annotate city indices
    for i in range(len(cities)):
        plt.annotate(str(i), (cities[i, 0], cities[i, 1]), 
                     textcoords="offset points", xytext=(0, 7), ha='center', fontweight='bold')
    
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.title("Traveling Salesman Problem Visualization")
    plt.show()

def distance_matrix(cities: np.ndarray) -> np.ndarray:
    """Compute Euclidean distance matrix using NumPy broadcasting."""
    diff = cities[:, np.newaxis, :] - cities[np.newaxis, :, :]
    return np.sqrt(np.sum(diff**2, axis=-1))

def tour_length(tour: np.ndarray, dist_mat: np.ndarray) -> float:
    """Calculate total cycle length using vectorized indexing."""
    return float(np.sum(dist_mat[tour, np.roll(tour, -1)]))


# def generate_all_tours(n : int, start : int = 0) -> np.ndarray :
#     output = []
#     for i in range(n):
#         for j in range()
        
        
    

def force_brute(dist_mat: np.ndarray) -> Tuple[np.ndarray, float]:
    """Exhaustive search for the shortest Hamiltonian cycle."""
    n = len(dist_mat)
    if n < 2:
        return np.array([0]), 0.0
        
    city_indices = range(1, n)
    best_tour = np.array([])
    min_length = float('inf')
    
    for p in permutations(city_indices):
        current_tour = np.array([0] + list(p))
        current_length = tour_length(current_tour, dist_mat)
        
        if current_length < min_length:
            min_length = current_length
            best_tour = current_tour
            
    return best_tour, min_length

if __name__ == "__main__":
    N_CITIES = 6
    coords = init_cities(N_CITIES)
    matrix = distance_matrix(coords)
    
    # Generate an arbitrary initial tour
    initial_tour = np.arange(N_CITIES)
    
    # Find the optimal tour
    best_path, total_dist = force_brute(matrix)
    
    print(f"Optimal Path: {best_path}")
    print(f"Optimal Distance: {total_dist:.4f}")
    
    # Visualize both
    draw_tour(coords, initial_tour, optimal_tour=best_path)