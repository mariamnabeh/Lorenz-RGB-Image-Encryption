
import numpy as np

from src.lorenz import generate_lorenz


def generate_permutation(total_pixels, key, h):

    # Calculate the required number of Lorenz iterations
    n_steps = (total_pixels + 2) // 3

    # Generate Lorenz sequences using RK4
    x, y, z = generate_lorenz(
        n_steps,
        "rk4",
        key,
        h
    )

    # Combine the three Lorenz sequences
    chaotic_values = np.concatenate((x, y, z))

    # Select exactly one value for each pixel
    chaotic_values = chaotic_values[:total_pixels]

    # Sort values and obtain their original indices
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
