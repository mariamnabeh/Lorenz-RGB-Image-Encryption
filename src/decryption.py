
import numpy as np

from src.lorenz import generate_lorenz, lorenz_bytes
from src.substitution import apply_mux


def decrypt_substitution(encrypted_image, key, h):

    height, width, channels = encrypted_image.shape

    total_pixels = height * width

    decrypted_image = np.zeros_like(encrypted_image)

    # Generate the same Lorenz sequences using RK4
    x, y, z = generate_lorenz(
        total_pixels,
        "rk4",
        key,
        h
    )

    # Convert Lorenz values into bytes
    x_bytes, y_bytes, z_bytes = lorenz_bytes(
        x, y, z
    )

    # Flatten encrypted image into RGB pixels
    encrypted_pixels = encrypted_image.reshape(-1, 3)
    decrypted_pixels = decrypted_image.reshape(-1, 3)

    # Initial feedback value
    previous_encrypted = np.array(
        [0, 0, 0],
        dtype=np.uint8
    )

    # Decryption process
    for i in range(total_pixels):

        C_R, C_G, C_B = map(int, encrypted_pixels[i])

        # Multiplex previous encrypted pixel
        mux_R, mux_G, mux_B = apply_mux(
            int(previous_encrypted[0]),
            int(previous_encrypted[1]),
            int(previous_encrypted[2])
        )

        # Recover original pixel using XOR
        original_R = C_R ^ int(x_bytes[i]) ^ mux_R
        original_G = C_G ^ int(y_bytes[i]) ^ mux_G
        original_B = C_B ^ int(z_bytes[i]) ^ mux_B

        # Store decrypted pixel
        decrypted_pixels[i] = [
            original_R,
            original_G,
            original_B
        ]

        # Save current encrypted pixel for feedback
        previous_encrypted = encrypted_pixels[i].copy()

    return decrypted_image
