
def lorenz_equations(x, y, z, sigma, rho, beta):
    dx = sigma * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - beta * z
    return dx, dy, dz


def lorenz_euler(x, y, z, sigma, rho, beta, h):
    dx, dy, dz = lorenz_equations(
        x, y, z, sigma, rho, beta
    )

    x_new = x + h * dx
    y_new = y + h * dy
    z_new = z + h * dz

    return x_new, y_new, z_new


def lorenz_rk4(x, y, z, sigma, rho, beta, h):
    k1x, k1y, k1z = lorenz_equations(
        x, y, z, sigma, rho, beta
    )

    k2x, k2y, k2z = lorenz_equations(
        x + h*k1x/2, y + h*k1y/2, z + h*k1z/2,
        sigma, rho, beta
    )

    k3x, k3y, k3z = lorenz_equations(
        x + h*k2x/2, y + h*k2y/2, z + h*k2z/2,
        sigma, rho, beta
    )

    k4x, k4y, k4z = lorenz_equations(
        x + h*k3x, y + h*k3y, z + h*k3z,
        sigma, rho, beta
    )

    x_new = x + (h/6) * (k1x + 2*k2x + 2*k3x + k4x)
    y_new = y + (h/6) * (k1y + 2*k2y + 2*k3y + k4y)
    z_new = z + (h/6) * (k1z + 2*k2z + 2*k3z + k4z)

    return x_new, y_new, z_new



import numpy as np


def generate_lorenz(n, method, key, h):

    sigma, rho, beta, x, y, z = key

    xs = np.zeros(n)
    ys = np.zeros(n)
    zs = np.zeros(n)

    if method == "euler":
        step = lorenz_euler
    elif method == "rk4":
        step = lorenz_rk4
    else:
        raise ValueError("Unknown method")

    for i in range(n):

        x, y, z = step(
            x, y, z,
            sigma, rho, beta, h
        )

        xs[i] = x
        ys[i] = y
        zs[i] = z

    return xs, ys, zs



import numpy as np


def lorenz_bytes(xs, ys, zs):

    sf = 10**12

    xl = (np.floor(np.abs(xs) * sf).astype(np.uint64) % 256)
    yl = (np.floor(np.abs(ys) * sf).astype(np.uint64) % 256)
    zl = (np.floor(np.abs(zs) * sf).astype(np.uint64) % 256)

    return (
        xl.astype(np.uint8),
        yl.astype(np.uint8),
        zl.astype(np.uint8)
    )
