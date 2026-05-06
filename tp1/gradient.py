import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.animation import FuncAnimation
import pandas as pd


def polynome(x):
    return x**4 + 3*(x**3) - 4*x

def polynome_derive(x):
    return 4 * (x**3) + 9*(x**2) - 4

def gradient_descent(diff, start, learning_rate, n_iter=50, tolerance=1e-06):
    points = [start]
    last_point = start
    for _ in range(n_iter):
        grad_value = diff(last_point)
        print("Point " , last_point)
        print("Grad Value ",grad_value)
        step = -grad_value * learning_rate
        if abs(step) < tolerance:
            break
        last_point += step
        points.append(last_point)
    return points



def ssr_gradient(u, v, b):
    total_sum = 0.0
    for i in range(len(u)):
        total_sum += (v[i] - (b[0] + (b[1] * u[i])))**2
    return total_sum

def mse(u, v, b):
    return ssr_gradient(u, v, b) / len(u)

def lin_reg_descent(u, v, learn_rate=0.01, n_iter=1000, tolerance=1e-06):
    b = np.zeros(2)
    n = len(u)
    for _ in range(n_iter):
        prediction = b[0] + b[1] * u
        error = v - prediction
        grad_b0 = -2 * np.sum(error) / n
        grad_b1 = -2 * np.sum(u * error) / n
        step = learn_rate * np.array([grad_b0, grad_b1])
        if np.all(np.abs(step) < tolerance):
            break
        b -= step
    return b

# Load and Parse
df = pd.read_csv('data.csv')
u_raw = df['AT'].values.astype(np.float64)
v_raw = df['PE'].values.astype(np.float64)

# Scale features to prevent gradient explosion
u_mean, u_std = np.mean(u_raw), np.std(u_raw)
u_scaled = (u_raw - u_mean) / u_std

# Compute Parameters
b_final = lin_reg_descent(u_scaled, v_raw)
final_mse = mse(u_scaled, v_raw, b_final)

# Visualization
u_line_scaled = np.linspace(min(u_scaled), max(u_scaled), 100)
v_line = b_final[0] + b_final[1] * u_line_scaled
u_line_orig = (u_line_scaled * u_std) + u_mean

plt.scatter(u_raw, v_raw, s=1, color='blue', alpha=0.3, label='Actual')
plt.plot(u_line_orig, v_line, color='red', label=f'MSE: {final_mse:.2f}')
plt.xlabel('Ambient Temperature (AT)')
plt.ylabel('Net Energy (PE)')
plt.legend()
plt.grid(True)
plt.show()

print(f"Intercept (b0): {b_final[0]}")
print(f"Slope (b1): {b_final[1]}")

# start_x = -5
# lr = 0.005
# iterations = 100

# px = gradient_descent(polynome_derive, start_x, lr, n_iter=iterations)
# py = [polynome(x) for x in px]

# # Background curve
# x_curve = np.linspace(-5.5, 2.5, 500)
# y_curve = polynome(x_curve)

# # Visualization
# plt.plot(x_curve, y_curve, color='gray', linestyle='--', label='$y = x^2$', alpha=0.5)
# # Use 'ro-' to plot red dots connected by lines
# plt.plot(px, py, 'ro-', markersize=4, linewidth=1, label='Path')

# plt.title('Gradient Descent Trajectory')
# plt.xlabel('$x$')
# plt.ylabel('$y$')
# plt.grid(True)
# plt.legend()
# plt.show()