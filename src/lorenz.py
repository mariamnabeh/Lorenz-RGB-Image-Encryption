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

