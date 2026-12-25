
import numpy as np

from src.lorenz import generate_lorenz, lorenz_bytes


def apply_mux(R, G, B):

    selection = (
        ((R & 1) << 2) |
        ((G & 1) << 1) |
        (B & 1)
    )

    mux_table = {
        0: (B, R, G),
        1: (G, B, R),
        2: (R, G, B),
        3: (B, R, G),
        4: (G, B, R),
        5: (R, B, G),
        6: (B, G, R),
        7: (G, R, B)
    }

    return mux_table[selection]


def encrypt_substitution(image, key, h):

    height, width, channels = image.shape

    total_pixels = height * width

    encrypted_image = np.zeros_like(image)

    # Generate Lorenz sequences using RK4 only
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

    # Flatten image into a sequence of RGB pixels
    original_pixels = image.reshape(-1, 3)
    encrypted_pixels = encrypted_image.reshape(-1, 3)

    # Initial feedback value
    previous_encrypted = np.array(
        [0, 0, 0],
        dtype=np.uint8
    )

    # Substitution process
    for i in range(total_pixels):

        R, G, B = map(int, original_pixels[i])

        # Multiplex previous encrypted pixel
        mux_R, mux_G, mux_B = apply_mux(
            int(previous_encrypted[0]),
            int(previous_encrypted[1]),
            int(previous_encrypted[2])
        )

        # XOR current pixel with Lorenz bytes and feedback
        encrypted_R = R ^ int(x_bytes[i]) ^ mux_R
        encrypted_G = G ^ int(y_bytes[i]) ^ mux_G
        encrypted_B = B ^ int(z_bytes[i]) ^ mux_B

        # Store encrypted pixel
        encrypted_pixels[i] = [
            encrypted_R,
            encrypted_G,
            encrypted_B
        ]

        # Delay: save current encrypted pixel
        previous_encrypted = encrypted_pixels[i].copy()

    return encrypted_image
