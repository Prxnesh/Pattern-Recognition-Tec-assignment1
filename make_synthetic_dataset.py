#!/usr/bin/env python3
"""Generate a synthetic 2D dataset with configurable classes and save to CSV.
Defaults: 4 classes, 150 samples per class, seed 123.
"""
from pathlib import Path
import argparse
import numpy as np

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def generate_synthetic(n_classes: int, samples_per_class: int, seed: int = 123, spread: float = 3.0):
    rng = np.random.default_rng(seed)
    # Place class centers evenly on a circle for variety
    angles = np.linspace(0, 2 * np.pi, n_classes, endpoint=False)
    centers = np.column_stack([np.cos(angles), np.sin(angles)]) * spread

    features_list = []
    labels_list = []

    for label, center in enumerate(centers):
        # create a random small covariance matrix with some correlation
        A = rng.normal(scale=0.6, size=(2, 2))
        cov = np.dot(A, A.T) * 0.3 + np.eye(2) * 0.05
        samples = rng.multivariate_normal(center, cov, size=samples_per_class)
        features_list.append(samples)
        labels_list.append(np.full(samples_per_class, label, dtype=int))

    X = np.vstack(features_list)
    y = np.concatenate(labels_list)
    # shuffle
    indices = rng.permutation(len(X))
    return X[indices], y[indices]


def main():
    parser = argparse.ArgumentParser(description="Make a synthetic 2D dataset and save CSV.")
    parser.add_argument("--classes", "-k", type=int, default=4)
    parser.add_argument("--per-class", "-n", type=int, default=150)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--outfile", type=str, default=None)
    args = parser.parse_args()

    X, y = generate_synthetic(args.classes, args.per_class, seed=args.seed)
    data = np.column_stack([X, y])

    OUTPUT_DIR.mkdir(exist_ok=True)
    outfile = Path(args.outfile) if args.outfile else OUTPUT_DIR / f"synthetic_k{args.classes}_n{args.per_class}_s{args.seed}.csv"
    header = "x,y,label"
    np.savetxt(outfile, data, delimiter=",", header=header, comments="", fmt=["%.6f", "%.6f", "%d"]) 

    print(f"Saved synthetic dataset ({len(data)} rows) to: {outfile}")


if __name__ == "__main__":
    main()
