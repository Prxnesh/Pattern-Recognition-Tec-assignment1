#!/usr/bin/env python3
from pathlib import Path
import argparse
import numpy as np

from pattern_recognition_system import make_dataset, OUTPUT_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and save a seeded CSV dataset from the demo generator.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed to use for dataset generation.")
    parser.add_argument("--outfile", type=str, default=None, help="Optional output CSV path.")
    args = parser.parse_args()

    X, y = make_dataset(seed=args.seed)
    data = np.column_stack([X, y])

    out_dir = OUTPUT_DIR
    out_dir.mkdir(exist_ok=True)
    outfile = Path(args.outfile) if args.outfile else out_dir / f"dataset_seed_{args.seed}.csv"

    header = "x,y,label"
    np.savetxt(outfile, data, delimiter=",", header=header, comments="", fmt=["%.6f", "%.6f", "%d"]) 

    print(f"Saved dataset ({len(data)} rows) to: {outfile}")


if __name__ == "__main__":
    main()
