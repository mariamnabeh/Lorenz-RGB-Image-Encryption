
import os
import time
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from matplotlib.patches import FancyBboxPatch

from src.lorenz import generate_lorenz
from src.encryption import encrypt_image
from src.full_decryption import decrypt_image
from src.permutation import apply_permutation


IMAGE_PATH = "images/input.png"
RESULTS_DIR = "results"

key = (10, 28, 8 / 3, 1, 1, 1)
h = 0.001

os.makedirs(RESULTS_DIR, exist_ok=True)


def calculate_entropy(image):
    values = []

    for channel in range(3):
        histogram = np.bincount(
            image[:, :, channel].flatten(),
            minlength=256
        )

        probabilities = histogram / histogram.sum()
        probabilities = probabilities[probabilities > 0]

        entropy = -np.sum(
            probabilities * np.log2(probabilities)
        )

        values.append(entropy)

    return values


def calculate_correlation(image):
    results = []

    for channel in range(3):
        data = image[:, :, channel]

        horizontal = np.corrcoef(
            data[:, :-1].flatten(),
            data[:, 1:].flatten()
        )[0, 1]

        vertical = np.corrcoef(
            data[:-1, :].flatten(),
            data[1:, :].flatten()
        )[0, 1]

        diagonal = np.corrcoef(
            data[:-1, :-1].flatten(),
            data[1:, 1:].flatten()
        )[0, 1]

        results.append((horizontal, vertical, diagonal))

    return results


def calculate_npcr(image1, image2):
    return np.mean(image1 != image2) * 100


def calculate_uaci(image1, image2):
    difference = np.abs(
        image1.astype(np.int16) -
        image2.astype(np.int16)
    )

    return np.mean(difference / 255) * 100


def calculate_relative_rmse(reference, approximation):
    reference = np.asarray(reference, dtype=np.float64)
    approximation = np.asarray(approximation, dtype=np.float64)

    length = min(len(reference), len(approximation))

    reference = reference[:length]
    approximation = approximation[:length]

    mse = np.mean((reference - approximation) ** 2)
    rmse = np.sqrt(mse)

    reference_range = np.max(reference) - np.min(reference)

    if reference_range == 0:
        return mse, 0.0

    relative_rmse = rmse / reference_range * 100

    return mse, relative_rmse


def create_figure4(original, permuted, encrypted):
    images = [original, permuted, encrypted]

    titles = [
        "Original Image",
        "Permuted Image",
        "Encrypted Image"
    ]

    colors = ["red", "green", "blue"]
    channels = ["R", "G", "B"]

    fig, axes = plt.subplots(3, 3, figsize=(14, 10))

    for row, image in enumerate(images):
        for col in range(3):
            axes[row, col].hist(
                image[:, :, col].flatten(),
                bins=256,
                range=(0, 256),
                color=colors[col],
                alpha=0.75
            )

            axes[row, col].set_title(
                f"{titles[row]} - {channels[col]}"
            )

            axes[row, col].set_xlim(0, 255)
            axes[row, col].set_xlabel("Pixel Intensity")
            axes[row, col].set_ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(
        f"{RESULTS_DIR}/figure4_rgb_histograms.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def create_figure5(original, encrypted):
    images = [original, encrypted]

    titles = [
        "Original Image",
        "Encrypted Image"
    ]

    colors = ["red", "green", "blue"]
    channels = ["R", "G", "B"]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    for row, image in enumerate(images):
        for col in range(3):
            channel = image[:, :, col]

            x = channel[:, :-1].flatten()
            y = channel[:, 1:].flatten()

            correlation = np.corrcoef(x, y)[0, 1]

            axes[row, col].scatter(
                x,
                y,
                s=1,
                alpha=0.3,
                color=colors[col]
            )

            axes[row, col].set_title(
                f"{titles[row]} - {channels[col]}\n"
                f"Correlation = {correlation:.6f}"
            )

            axes[row, col].set_xlabel("Pixel i")
            axes[row, col].set_ylabel("Pixel i+1")
            axes[row, col].set_xlim(0, 255)
            axes[row, col].set_ylim(0, 255)

    plt.tight_layout()

    plt.savefig(
        f"{RESULTS_DIR}/figure5_pixel_correlation.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def draw_box(ax, x, y, width, height, title, description):
    box = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.15",
        linewidth=2,
        edgecolor="black",
        facecolor="white"
    )

    ax.add_patch(box)

    ax.text(
        x + width / 2,
        y + height * 0.65,
        title,
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold"
    )

    ax.text(
        x + width / 2,
        y + height * 0.28,
        description,
        ha="center",
        va="center",
        fontsize=10
    )


def create_figure6():
    fig, ax = plt.subplots(figsize=(14, 8))

    ax.set_xlim(0, 14)
    ax.set_ylim(0, 9)
    ax.axis("off")

    draw_box(ax, 0.3, 6.5, 2.5, 1.2,
             "Permuted Image", "Input P")

    draw_box(ax, 3.8, 6.5, 2.7, 1.2,
             "Forward Diffusion", "Left to Right")

    draw_box(ax, 7.5, 6.5, 2.7, 1.2,
             "Backward Diffusion", "Right to Left")

    draw_box(ax, 11.2, 6.5, 2.5, 1.2,
             "Cipher Image", "Output C")

    ax.annotate("", xy=(3.8, 7.1), xytext=(2.8, 7.1),
                arrowprops=dict(arrowstyle="->", linewidth=2))

    ax.annotate("", xy=(7.5, 7.1), xytext=(6.5, 7.1),
                arrowprops=dict(arrowstyle="->", linewidth=2))

    ax.annotate("", xy=(11.2, 7.1), xytext=(10.2, 7.1),
                arrowprops=dict(arrowstyle="->", linewidth=2))

    ax.text(3.5, 5.5, "Forward Diffusion",
            ha="center", fontsize=13, fontweight="bold")

    ax.text(3.5, 4.9, "P1 -> P2 -> P3 -> ... -> Pn",
            ha="center", fontsize=11)

    ax.text(3.5, 4.4,
            "Each pixel depends on the previous output.",
            ha="center", fontsize=9)

    ax.text(10.3, 5.5, "Backward Diffusion",
            ha="center", fontsize=13, fontweight="bold")

    ax.text(10.3, 4.9, "Pn -> P(n-1) -> ... -> P2 -> P1",
            ha="center", fontsize=11)

    ax.text(10.3, 4.4,
            "Each pixel depends on the next output.",
            ha="center", fontsize=9)

    ax.text(7, 3.4, "Forward Diffusion Equation",
            ha="center", fontsize=12, fontweight="bold")

    ax.text(
        7, 2.9,
        "F[i,R] = (P[i,R] + X[i] + F[i-1,B]) mod 256",
        ha="center", fontsize=11
    )

    ax.text(7, 2.1, "Backward Diffusion Equation",
            ha="center", fontsize=12, fontweight="bold")

    ax.text(
        7, 1.6,
        "C[i,R] = (F[i,R] + X[i] + C[i+1,G]) mod 256",
        ha="center", fontsize=11
    )

    ax.text(
        7, 0.7,
        "Modular arithmetic keeps pixel values within [0, 255].",
        ha="center", fontsize=10
    )

    plt.savefig(
        f"{RESULTS_DIR}/figure6_bidirectional_diffusion.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def create_figure7():
    n = 10000

    euler_result = generate_lorenz(
        n, "euler", key, h
    )

    rk4_result = generate_lorenz(
        n * 10, "rk4", key, h / 10
    )

    euler_x, euler_y, euler_z = euler_result
    rk4_x, rk4_y, rk4_z = rk4_result

    rk4_x = rk4_x[9::10]
    rk4_y = rk4_y[9::10]
    rk4_z = rk4_z[9::10]

    results = []

    for euler_values, rk4_values in [
        (euler_x, rk4_x),
        (euler_y, rk4_y),
        (euler_z, rk4_z)
    ]:
        mse, relative_rmse = calculate_relative_rmse(
            rk4_values,
            euler_values
        )

        results.append((mse, relative_rmse))

    labels = ["X", "Y", "Z"]
    errors = [item[1] for item in results]

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(labels, errors)

    ax.set_title("Euler vs RK4 Relative RMSE")
    ax.set_xlabel("Lorenz Variables")
    ax.set_ylabel("Relative RMSE (%)")
    ax.set_yscale("log")

    for bar, error in zip(bars, errors):
        ax.annotate(
            f"{error:.6e}%",
            xy=(bar.get_x() + bar.get_width() / 2, error),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=9
        )

    plt.tight_layout()

    plt.savefig(
        f"{RESULTS_DIR}/figure7_euler_rk4_error_percentage.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\n========== Euler vs RK4 Accuracy ==========")

    for label, result in zip(labels, results):
        print(f"{label} MSE: {result[0]}")
        print(f"{label} Relative RMSE (%): {result[1]}")


def main():
    print("Loading image...")

    original = np.array(
        Image.open(IMAGE_PATH).convert("RGB")
    )

    print("Image Information:")
    print("Image Shape:", original.shape)
    print("Image Data Type:", original.dtype)
    print("First Pixel:", original[0, 0])

    print("\nStarting Encryption...")

    start_time = time.time()

    encrypted, permutation = encrypt_image(
        original,
        key,
        h
    )

    encryption_time = time.time() - start_time

    print("\nEncryption completed.")
    print("Encryption Time:", encryption_time)

    print("\nStarting Decryption...")

    start_time = time.time()

    decrypted = decrypt_image(
        encrypted,
        key,
        h
    )

    decryption_time = time.time() - start_time

    print("Decryption completed.")
    print("Decryption Time:", decryption_time)

    correct = np.array_equal(original, decrypted)

    print("Decryption Correct:", correct)

    if not correct:
        print("WARNING: Decrypted image does not match original image.")

    permuted = apply_permutation(
        original,
        permutation
    )

    print("\n========== Image Statistics ==========")

    original_entropy = calculate_entropy(original)
    encrypted_entropy = calculate_entropy(encrypted)

    print("Original Entropy:", original_entropy)
    print("Encrypted Entropy:", encrypted_entropy)

    print("\nOriginal Correlation:")
    print(calculate_correlation(original))

    print("\nEncrypted Correlation:")
    print(calculate_correlation(encrypted))

    print("\n========== Generating Figures ==========")

    create_figure4(original, permuted, encrypted)
    print("Figure 4 saved.")

    create_figure5(original, encrypted)
    print("Figure 5 saved.")

    create_figure6()
    print("Figure 6 saved.")

    create_figure7()
    print("Figure 7 saved.")

    Image.fromarray(encrypted).save(
        f"{RESULTS_DIR}/encrypted_image.png"
    )

    Image.fromarray(decrypted).save(
        f"{RESULTS_DIR}/decrypted_image.png"
    )

    Image.fromarray(permuted).save(
        f"{RESULTS_DIR}/permuted_image.png"
    )

    print("\nAll results saved in results/.")


if __name__ == "__main__":
    main()
