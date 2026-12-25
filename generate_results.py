"""Generate all figures, and test every image found in images/.

Run:  python generate_results.py
"""
import csv
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from PIL import Image

from src.lorenz import generate_lorenz
from src.encryption import encrypt_image
from src.full_decryption import decrypt_image
from src.permutation import apply_permutation


ROOT = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(ROOT, "images")
RESULTS_DIR = os.path.join(ROOT, "results")
EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

key = (10, 28, 8 / 3, 1, 1, 1)
h = 0.001


def calculate_entropy(image):
    values = []
    for channel in range(3):
        histogram = np.bincount(image[:, :, channel].flatten(), minlength=256)
        p = histogram[histogram > 0] / histogram.sum()
        values.append(float(-np.sum(p * np.log2(p))))
    return values


def calculate_correlation(image):
    results = []
    for channel in range(3):
        d = image[:, :, channel]
        results.append(tuple(
            float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
            for a, b in ((d[:, :-1], d[:, 1:]),
                         (d[:-1, :], d[1:, :]),
                         (d[:-1, :-1], d[1:, 1:]))
        ))
    return results


def calculate_npcr(image1, image2):
    return float(np.mean(image1 != image2) * 100)


def calculate_uaci(image1, image2):
    difference = np.abs(image1.astype(np.int16) - image2.astype(np.int16))
    return float(np.mean(difference / 255) * 100)


def calculate_relative_rmse(reference, approximation):
    """RMSE divided by the range of the reference, in percent."""
    assert reference.shape == approximation.shape
    mse = np.mean((reference - approximation) ** 2)
    return mse, np.sqrt(mse) / np.ptp(reference) * 100


def create_figure2():
    """Euler attractors for two nearby initial values of x."""
    n = 50000
    fig = plt.figure(figsize=(12, 5.5))
    for index, x0 in enumerate((1.000, 1.001)):
        x, y, z = generate_lorenz(n, "euler", key[:3] + (x0, 1, 1), h)
        ax = fig.add_subplot(1, 2, index + 1, projection="3d")
        ax.plot(x, y, z, linewidth=0.3)
        ax.set_title("Lorenz Attractor (Euler's Method)\n"
                     f"Initial Conditions: x={x0:.3f}, y=1.000, z=1.000")
        ax.set_xlabel("X Axis")
        ax.set_ylabel("Y Axis")
        ax.set_zlabel("Z Axis")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/figure2_lorenz_attractor.png", dpi=300)
    plt.close()


def create_figure4(original, permuted, encrypted, out_dir):
    images = [original, permuted, encrypted]
    titles = ["Original Image", "Permuted Image", "Encrypted Image"]
    colors = ["red", "green", "blue"]
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    for row, image in enumerate(images):
        for col in range(3):
            ax = axes[row, col]
            ax.hist(image[:, :, col].flatten(), bins=256, range=(0, 256),
                    color=colors[col], alpha=0.75)
            ax.set_title(f"{titles[row]} - {'RGB'[col]}")
            ax.set_xlim(0, 255)
            ax.set_xlabel("Pixel Intensity")
            ax.set_ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/figure4_rgb_histograms.png",
                dpi=300, bbox_inches="tight")
    plt.close()


def create_figure5(original, encrypted, out_dir):
    images = [original, encrypted]
    titles = ["Original Image", "Encrypted Image"]
    colors = ["red", "green", "blue"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for row, image in enumerate(images):
        for col in range(3):
            x = image[:, :-1, col].flatten()
            y = image[:, 1:, col].flatten()
            ax = axes[row, col]
            ax.scatter(x, y, s=1, alpha=0.3, color=colors[col], rasterized=True)
            ax.set_title(f"{titles[row]} - {'RGB'[col]}\n"
                         f"Correlation = {np.corrcoef(x, y)[0, 1]:.6f}")
            ax.set_xlabel("Pixel i")
            ax.set_ylabel("Pixel i+1")
            ax.set_xlim(0, 255)
            ax.set_ylim(0, 255)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/figure5_pixel_correlation.png",
                dpi=300, bbox_inches="tight")
    plt.close()


def create_figure6():
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 70)
    ax.axis("off")

    boxes = [("Permuted Image", "P"), ("Forward Diffusion", "output F"),
             ("Backward Diffusion", "output C"), ("Cipher Image", "C")]
    for k, (title, sub) in enumerate(boxes):
        left = 2 + k * 30.5
        ax.add_patch(FancyBboxPatch((left, 55), 24, 10, boxstyle="round,pad=0.5",
                                    fill=False, linewidth=2))
        ax.text(left + 12, 61.5, title, ha="center", va="center", fontsize=13, weight="bold")
        ax.text(left + 12, 57.5, sub, ha="center", va="center", fontsize=12)
        if k < 3:
            ax.annotate("", xy=(left + 30, 60), xytext=(left + 25, 60),
                        arrowprops=dict(arrowstyle="-|>", linewidth=2))


    def panel(x, title, order, note, equations, boundary):
        ax.text(x, 47, title, ha="center", fontsize=14, weight="bold")
        ax.text(x, 41.5, order, ha="center", fontsize=13)
        ax.text(x, 37, note, ha="center", fontsize=11)
        for k, equation in enumerate(equations):
            ax.text(x - 24, 29 - 5 * k, equation, ha="left", fontsize=12, family="monospace")
        ax.text(x, 12, boundary, ha="center", fontsize=11)


    panel(30, "Forward pass (first to last)",
          "P1 → P2 → ... → Pn   gives   F1 → F2 → ... → Fn",
          "Uses the previous pixel's F. Within a pixel: R, then G, then B.",
          ["F[i,R] = (P[i,R] + X[i] + F[i-1,B]) mod 256",
           "F[i,G] = (P[i,G] + Y[i] + F[i,R])   mod 256",
           "F[i,B] = (P[i,B] + Z[i] + F[i,G])   mod 256"],
          "Start: F[0,B] = 0")
    panel(90, "Backward pass (last to first)",
          "Fn → F(n-1) → ... → F1   gives   Cn → C(n-1) → ... → C1",
          "Input is the forward output F. Uses the next pixel's C.",
          ["C[i,R] = (F[i,R] + X[i] + C[i+1,G]) mod 256",
           "C[i,G] = (F[i,G] + Y[i] + C[i+1,B]) mod 256",
           "C[i,B] = (F[i,B] + Z[i] + C[i+1,R]) mod 256"],
          "Start: C[n+1,R] = C[n+1,G] = C[n+1,B] = 0")
    ax.text(60, 4, "i = 1, ..., n (pixel index). The same byte sequences X, Y, Z are used in both passes.",
            ha="center", fontsize=11)

    plt.savefig(
        f"{RESULTS_DIR}/figure6_bidirectional_diffusion.png",
        dpi=300, bbox_inches="tight"
    )
    plt.close()


def create_figure7():
    n = 1000  # first 1000 steps only: 0 < t <= 1
    reference = [v[9::10] for v in generate_lorenz(n * 10, "rk4", key, h / 10)]
    errors = {}
    print("\n========== Euler vs RK4 Accuracy (0 < t <= 1) ==========")
    for method, label in (("euler", "Euler"), ("rk4", "RK4")):
        values = generate_lorenz(n, method, key, h)
        results = [calculate_relative_rmse(r, v)
                   for r, v in zip(reference, values)]
        errors[label] = [r[1] for r in results]
        for name, (mse, relative) in zip("XYZ", results):
            print(f"{label} {name}: MSE={mse:.6e}  NRMSE={relative:.6e}%")

    fig, ax = plt.subplots(figsize=(10, 6))
    position = np.arange(3)
    for offset, label in ((-0.2, "Euler"), (0.2, "RK4")):
        bars = ax.bar(position + offset, errors[label], 0.4, label=label)
        ax.bar_label(bars, labels=[f"{v:.3g}%" for v in errors[label]], padding=3)
    ax.set_yscale("log")
    ax.set_ylim(min(errors["RK4"]) / 10, max(errors["Euler"]) * 30)
    ax.set_xticks(position, ["x", "y", "z"])
    ax.set_xlabel("Lorenz state variable")
    ax.set_ylabel("Range-normalised RMSE (%), log scale")
    ax.set_title("Euler vs RK4 error, h = 0.001, first 1000 steps (0 < t \u2264 1)\n"
                 "Reference: RK4 with step h/10")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/figure7_euler_rk4_error_percentage.png", dpi=300)
    plt.close()


def process_image(path):
    """Run all tests on one image and return one summary row."""
    name = os.path.splitext(os.path.basename(path))[0]
    # input.png keeps writing to results/; other images get their own folder.
    out_dir = RESULTS_DIR if name == "input" else os.path.join(RESULTS_DIR, name)
    os.makedirs(out_dir, exist_ok=True)

    original = np.array(Image.open(path).convert("RGB"))
    height, width = original.shape[:2]
    print(f"\n========== {os.path.basename(path)} ({width}x{height}) ==========")

    start = time.perf_counter()
    encrypted, permutation = encrypt_image(original, key, h)
    encryption_time = time.perf_counter() - start

    start = time.perf_counter()
    decrypted = decrypt_image(encrypted, key, h)
    decryption_time = time.perf_counter() - start

    correct = np.array_equal(original, decrypted)
    print("Decryption Correct:", correct)
    permuted = apply_permutation(original, permutation)

    create_figure4(original, permuted, encrypted, out_dir)
    create_figure5(original, encrypted, out_dir)
    for filename, image in (("encrypted_image", encrypted),
                            ("decrypted_image", decrypted),
                            ("permuted_image", permuted)):
        Image.fromarray(image).save(f"{out_dir}/{filename}.png")

    original_correlation = np.mean(np.abs(calculate_correlation(original)), axis=0)
    encrypted_correlation = np.mean(np.abs(calculate_correlation(encrypted)), axis=0)

    row = {
        "image": os.path.basename(path), "width": width, "height": height,
        "exact_recovery": correct,
        "entropy_original": np.mean(calculate_entropy(original)),
        "entropy_encrypted": np.mean(calculate_entropy(encrypted)),
    }
    for label, before, after in zip(("h", "v", "d"), original_correlation,
                                    encrypted_correlation):
        row[f"abs_corr_original_{label}"] = before
        row[f"abs_corr_encrypted_{label}"] = after

    # Plaintext sensitivity: +1 in the red value at four positions.
    positions = {"first": (0, 0),
                 "p100": (min(100, height - 1), min(100, width - 1)),
                 "centre": (height // 2, width // 2),
                 "last": (height - 1, width - 1)}
    for label, (r, c) in positions.items():
        modified = original.copy()
        modified[r, c, 0] = (int(modified[r, c, 0]) + 1) % 256
        other = encrypt_image(modified, key, h)[0]
        row[f"npcr_{label}"] = calculate_npcr(encrypted, other)
        row[f"uaci_{label}"] = calculate_uaci(encrypted, other)

    # Key sensitivity: x0 changed by 1e-10.
    other_key = key[:3] + (key[3] + 1e-10,) + key[4:]
    other = encrypt_image(original, other_key, h)[0]
    row["npcr_key"] = calculate_npcr(encrypted, other)
    row["uaci_key"] = calculate_uaci(encrypted, other)
    row["encryption_seconds"] = encryption_time
    row["decryption_seconds"] = decryption_time

    for column, value in row.items():
        print(f"  {column}: {value}")
    return row


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    paths = sorted(os.path.join(IMAGES_DIR, f) for f in os.listdir(IMAGES_DIR)
                   if f.lower().endswith(EXTENSIONS))
    if not paths:
        raise SystemExit("No images found in images/")
    names = [os.path.splitext(os.path.basename(p))[0].lower() for p in paths]
    if len(names) != len(set(names)):
        raise SystemExit("Give every image a different name (not only the extension).")

    create_figure2()
    create_figure6()
    create_figure7()
    print("Figures 2, 6 and 7 saved.")

    rows = [process_image(path) for path in paths]
    with open(f"{RESULTS_DIR}/all_images_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nTested {len(rows)} image(s). Summary: results/all_images_summary.csv")


if __name__ == "__main__":
    main()
