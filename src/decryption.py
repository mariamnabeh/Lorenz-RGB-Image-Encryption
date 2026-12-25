
import numpy as np

from src.lorenz import generate_lorenz, lorenz_bytes


def decrypt_substitution(encrypted_image, key, h):

    height, width, channels = encrypted_image.shape
    total_pixels = height * width

    x, y, z = generate_lorenz(
        total_pixels,
        "rk4",
        key,
        h
    )

    x_bytes, y_bytes, z_bytes = lorenz_bytes(x, y, z)

    encrypted = encrypted_image.reshape(-1, 3).astype(np.int64)

    forward = np.zeros_like(encrypted)
    decrypted = np.zeros_like(encrypted)

    for i in range(total_pixels - 1, -1, -1):

        next_R = encrypted[i + 1, 1] if i < total_pixels - 1 else 0
        next_G = encrypted[i + 1, 2] if i < total_pixels - 1 else 0
        next_B = encrypted[i + 1, 0] if i < total_pixels - 1 else 0

        forward[i, 0] = (
            encrypted[i, 0] - int(x_bytes[i]) - next_R
        ) % 256

        forward[i, 1] = (
            encrypted[i, 1] - int(y_bytes[i]) - next_G
        ) % 256

        forward[i, 2] = (
            encrypted[i, 2] - int(z_bytes[i]) - next_B
        ) % 256

    for i in range(total_pixels):

        previous = (
            forward[i - 1, 2] if i > 0 else 0
        )

        decrypted[i, 0] = (
            forward[i, 0] - int(x_bytes[i]) - previous
        ) % 256

        decrypted[i, 1] = (
            forward[i, 1] - int(y_bytes[i]) - forward[i, 0]
        ) % 256

        decrypted[i, 2] = (
            forward[i, 2] - int(z_bytes[i]) - forward[i, 1]
        ) % 256

    return decrypted.astype(np.uint8).reshape(
        height, width, 3
    )
