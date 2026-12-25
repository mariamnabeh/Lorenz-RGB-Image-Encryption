
import numpy as np

from src.lorenz import generate_lorenz


def generate_permutation(total_pixels, key, h):

    n_steps = (total_pixels + 2) // 3

    x, y, z = generate_lorenz(
        n_steps,
        "rk4",
        key,
        h
    )

    x_fraction = x - np.floor(x)
    y_fraction = y - np.floor(y)
    z_fraction = z - np.floor(z)

    chaotic_values = np.concatenate((
        x_fraction,
        y_fraction,
        z_fraction
    ))

    chaotic_values = chaotic_values[:total_pixels]

    permutation = np.argsort(
        chaotic_values,
        kind="stable"
    )

    return permutation


def apply_permutation(image, permutation):

    height, width, channels = image.shape

    pixels = image.reshape(-1, 3)

    permuted_pixels = pixels[permutation]

    return permuted_pixels.reshape(
        height, width, channels
    )


def reverse_permutation(permuted_image, permutation):

    height, width, channels = permuted_image.shape

    permuted_pixels = permuted_image.reshape(-1, 3)

    original_pixels = np.zeros_like(permuted_pixels)

    original_pixels[permutation] = permuted_pixels

    return original_pixels.reshape(
        height, width, channels
    )
