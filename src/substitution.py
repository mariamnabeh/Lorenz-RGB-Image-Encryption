
import numpy as np

from src.lorenz import generate_lorenz, lorenz_bytes


def encrypt_substitution(image, key, h):

    height, width, channels = image.shape
    total_pixels = height * width

    x, y, z = generate_lorenz(
        total_pixels,
        "rk4",
        key,
        h
    )

    x_bytes, y_bytes, z_bytes = lorenz_bytes(x, y, z)

    pixels = image.reshape(-1, 3).astype(np.int64)

    forward = np.zeros_like(pixels)
    encrypted = np.zeros_like(pixels)

    for i in range(total_pixels):

        previous = (
            forward[i - 1, 2] if i > 0 else 0
        )

        forward[i, 0] = (
            pixels[i, 0] + int(x_bytes[i]) + previous
        ) % 256

        forward[i, 1] = (
            pixels[i, 1] + int(y_bytes[i]) + forward[i, 0]
        ) % 256

        forward[i, 2] = (
            pixels[i, 2] + int(z_bytes[i]) + forward[i, 1]
        ) % 256

    for i in range(total_pixels - 1, -1, -1):

        next_R = encrypted[i + 1, 1] if i < total_pixels - 1 else 0
        next_G = encrypted[i + 1, 2] if i < total_pixels - 1 else 0
        next_B = encrypted[i + 1, 0] if i < total_pixels - 1 else 0

        encrypted[i, 0] = (
            forward[i, 0] + int(x_bytes[i]) + next_R
        ) % 256

        encrypted[i, 1] = (
            forward[i, 1] + int(y_bytes[i]) + next_G
        ) % 256

        encrypted[i, 2] = (
            forward[i, 2] + int(z_bytes[i]) + next_B
        ) % 256

    return encrypted.astype(np.uint8).reshape(
        height, width, 3
    )
