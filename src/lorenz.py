sigma = 10
rho = 28
beta = 8 / 3

x0 = 1
y0 = 1
z0 = 1

h = 0.001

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
        x + h*k1x/2,
        y + h*k1y/2,
        z + h*k1z/2,
        sigma, rho, beta
    )

    k3x, k3y, k3z = lorenz_equations(
        x + h*k2x/2,
        y + h*k2y/2,
        z + h*k2z/2,
        sigma, rho, beta
    )

    k4x, k4y, k4z = lorenz_equations(
        x + h*k3x,
        y + h*k3y,
        z + h*k3z,
        sigma, rho, beta
    )

    x_new = x + (h/6) * (k1x + 2*k2x + 2*k3x + k4x)
    y_new = y + (h/6) * (k1y + 2*k2y + 2*k3y + k4y)
    z_new = z + (h/6) * (k1z + 2*k2z + 2*k3z + k4z)

    return x_new, y_new, z_new
