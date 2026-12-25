
from src.decryption import decrypt_substitution

from src.permutation import (
    generate_permutation,
    reverse_permutation
)


def decrypt_image(encrypted_image, key, h):

    height, width, channels = encrypted_image.shape

    total_pixels = height * width

    # Generate the same permutation indices
    permutation = generate_permutation(
        total_pixels,
        key,
        h
    )

    # First: Reverse Substitution
    permuted_image = decrypt_substitution(
        encrypted_image,
        key,
        h
    )

    # Second: Reverse Permutation
    original_image = reverse_permutation(
        permuted_image,
        permutation
    )

    return original_image
