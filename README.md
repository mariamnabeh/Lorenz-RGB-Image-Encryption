# Lorenz-Based RGB Image Encryption

A Python-based RGB image encryption project using the Lorenz chaotic system, pixel permutation, and a proposed bidirectional diffusion technique.

## Features

- Lorenz chaotic sequence generation.
- Euler and Runge-Kutta 4th Order (RK4) numerical methods.
- Chaotic byte generation.
- RGB pixel permutation.
- Forward and backward diffusion.
- Modular arithmetic for reversible encryption.
- Complete image decryption and exact recovery.
- Encryption performance evaluation.

## Encryption Process

1. Generate chaotic sequences using the Lorenz system.
2. Convert chaotic values into byte sequences.
3. Apply pixel permutation.
4. Apply forward diffusion.
5. Apply backward diffusion.

## Decryption Process

1. Reverse backward diffusion.
2. Reverse forward diffusion.
3. Apply inverse pixel permutation.
4. Recover the original RGB image.

## Technologies

- Python 3
- NumPy
- Pillow
- Matplotlib

## Project Structure

Lorenz-Image-Encryption/
├── images/
│   └── input.png
├── src/
│   ├── lorenz.py
│   ├── substitution.py
│   ├── decryption.py
│   ├── permutation.py
│   ├── encryption.py
│   └── full_decryption.py
├── results/
└── Main.py

## Installation

pip install numpy pillow matplotlib

## Run

python Main.py

Run the command from the project root directory.

## Experimental Results

Tested using the USC-SIPI Peppers image (4.2.07), with dimensions of 512 × 512 pixels.

| Metric | Result |
|---|---:|
| Average Entropy | 7.99935 |
| NPCR | 99.8882% |
| UACI | 43.5770% |
| Exact Recovery | True |

The proposed bidirectional diffusion was also compared with an earlier XOR/MUX baseline implementation, showing improved NPCR and UACI in the reported experiment.

## Research Inspiration

Inspired by:

A. G. Radwan, S. H. AbdElHaleem, and S. K. Abd-El-Hafiz,
"Symmetric Encryption Algorithms Using Chaotic and Non-Chaotic Generators: A Review,"
Journal of Advanced Research, 2016.

https://doi.org/10.1016/j.jare.2015.07.002

## Dataset

USC-SIPI Image Database:

https://sipi.usc.edu/database/database.php?volume=misc

## Author

Mariam Nabeh Mohamed
Department of Computer Science, Nile University, Egypt.

## Disclaimer

This is an experimental academic project.
The implementation has not undergone formal cryptographic security analysis.
