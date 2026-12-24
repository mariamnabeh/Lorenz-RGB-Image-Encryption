
import numpy as np
import matplotlib.pyplot as plt

from src.lorenz import generate_lorenz


key = (10, 28, 8/3, 1, 1, 1)

h = 0.001

# Generate sequences for plotting
n_plot = 50000

x_e, y_e, z_e = generate_lorenz(
    n_plot, "euler", key, h
)

x_r, y_r, z_r = generate_lorenz(
    n_plot, "rk4", key, h
)

fig = plt.figure(figsize=(12, 5))

ax1 = fig.add_subplot(121, projection="3d")
ax1.plot(x_e, y_e, z_e, linewidth=0.4)
ax1.set_title("Lorenz - Euler")

ax2 = fig.add_subplot(122, projection="3d")
ax2.plot(x_r, y_r, z_r, linewidth=0.4)
ax2.set_title("Lorenz - RK4")

plt.tight_layout()
plt.show()


# Numerical accuracy comparison
n = 1000

x_e, y_e, z_e = generate_lorenz(n, "euler", key, h)

x_r, y_r, z_r = generate_lorenz(n, "rk4", key, h)

x_ref, y_ref, z_ref = generate_lorenz(
    n * 10, "rk4", key, h / 10
)

x_ref = x_ref[9::10]
y_ref = y_ref[9::10]
z_ref = z_ref[9::10]

euler_error = np.mean(
    (x_e - x_ref)**2 +
    (y_e - y_ref)**2 +
    (z_e - z_ref)**2
)

rk4_error = np.mean(
    (x_r - x_ref)**2 +
    (y_r - y_ref)**2 +
    (z_r - z_ref)**2
)

print("Euler Error:", euler_error)
print("RK4 Error:", rk4_error)
