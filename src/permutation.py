
import numpy as np

from src.lorenz import generate_lorenz


def generate_permutation(total_pixels, key, h):

    # Each Lorenz iteration generates 3 values
    n_steps = (total_pixels + 2) // 3

    # Generate Lorenz sequences using RK4
    x, y, z = generate_lorenz(
        n_steps,
        "rk4",
        key,
        h
    )

    # Extract fractional parts
    x_fraction = x - np.floor(x)
    y_fraction = y - np.floor(y)
    z_fraction = z - np.floor(z)

    # Combine the three sequences
    chaotic_values = np.concatenate((
        x_fraction,
        y_fraction,
        z_fraction
    ))

    # Keep exactly the required number of values
    chaotic_values = chaotic_values[:total_pixels]

    # Sort values and get their original indices
    permutation = np.argsort(chaotic_values, kind="stable")

    return permutation


def apply_permutation(image, permutation):

    height, width, channels = image.shape

    # Flatten image into RGB pixels
    pixels = image.reshape(-1, 3)

    # Rearrange pixel positions
    permuted_pixels = pixels[permutation]

    return permuted_pixels.reshape(
        height, width, channels
    )


def reverse_permutation(permuted_image, permutation):

    height, width, channels = permuted_image.shape

    # Flatten permuted image
    permuted_pixels = permuted_image.reshape(-1, 3)

    # Create space for original pixel order
    original_pixels = np.zeros_like(permuted_pixels)

    # Restore original positions
    original_pixels[permutation] = permuted_pixels

    return original_pixels.reshape(
        height, width, channels
    )
