
from src.permutation import (
    generate_permutation,
    apply_permutation
)

from src.substitution import encrypt_substitution


def encrypt_image(image, key, h):

    height, width, channels = image.shape

    total_pixels = height * width

    # Generate permutation indices
    permutation = generate_permutation(
        total_pixels,
        key,
        h
    )

    # First phase: Permutation
    permuted_image = apply_permutation(
        image,
        permutation
    )

    # Second phase: Substitution
    encrypted_image = encrypt_substitution(
        permuted_image,
        key,
        h
    )

    return encrypted_image, permutation
