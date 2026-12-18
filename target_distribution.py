"""
Target distribution bar chart.

Usage:
    python target_distribution.py dataset.csv --target target_column
    python target_distribution.py dataset.csv --target target_column --out target_distribution.png

The script prints the class counts and percentages, and saves a bar chart as a PNG.
"""

import argparse

import matplotlib.pyplot as plt
import pandas as pd


def plot_target_distribution(csv_path, target_col, out_path="target_distribution.png"):
    df = pd.read_csv(csv_path)

    if target_col not in df.columns:
        raise SystemExit(
            f"Column '{target_col}' not found. Available columns: {list(df.columns)}"
        )

    counts = df[target_col].value_counts().sort_index()
    percent = (counts / counts.sum() * 100).round(2)

    print("Class counts:")
    print(counts.to_string())
    print("\nClass percentages (%):")
    print(percent.to_string())

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(counts.index.astype(str), counts.values,
                  color="steelblue", edgecolor="black")
    ax.bar_label(bars, labels=[f"{c}\n({p}%)" for c, p in zip(counts.values, percent.values)],
                 padding=3, fontsize=9)
    ax.set_title(f"Target Distribution ({target_col})")
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    ax.margins(y=0.15)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nChart saved to: {out_path}")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot target distribution as a bar chart.")
    parser.add_argument("csv_path", help="Path to the dataset CSV file")
    parser.add_argument("--target", required=True, help="Name of the target/label column")
    parser.add_argument("--out", default="target_distribution.png", help="Output PNG path")
    args = parser.parse_args()

    plot_target_distribution(args.csv_path, args.target, args.out)
