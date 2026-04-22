"""
Sample Transaction Data Generator
===================================
Generates synthetic credit-card transaction data that mirrors
the structure of the Kaggle Credit Card Fraud dataset.

Use this if you don't want to download the Kaggle dataset.

Usage:
    python generate_sample_data.py
    python generate_sample_data.py --rows 50000 --fraud_rate 0.015
"""

import argparse
import numpy as np
import pandas as pd


def generate_transactions(
    n_rows: int = 10_000,
    fraud_rate: float = 0.01,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Returns a DataFrame with columns: Time, V1–V28, Amount, Class.

    - Normal transactions: low amounts, V-features centered near 0.
    - Fraudulent transactions: higher amounts, shifted V-feature distributions
      (mimicking PCA-transformed real-world fraud signals).
    """
    rng = np.random.default_rng(seed)

    n_fraud  = max(1, int(n_rows * fraud_rate))
    n_normal = n_rows - n_fraud

    # ── Normal transactions ───────────────────
    normal = {
        "Time":  rng.uniform(0, 172_800, n_normal),       # 2-day window (seconds)
        "Amount": rng.exponential(scale=50, size=n_normal),
        "Class": np.zeros(n_normal, dtype=int),
    }
    for i in range(1, 29):
        normal[f"V{i}"] = rng.normal(0.0, 1.0, n_normal)

    # ── Fraudulent transactions ───────────────
    # Deliberately shift a few V-features to simulate learned PCA components
    fraud = {
        "Time":  rng.uniform(0, 172_800, n_fraud),
        "Amount": rng.exponential(scale=200, size=n_fraud),  # higher amounts
        "Class": np.ones(n_fraud, dtype=int),
    }
    fraud_shifts = {
        1: -3.5, 3: -4.0, 4:  2.5,   # strongly shifted features
        7: -2.0, 9: -3.0, 11: 2.0,
        14: 2.5, 16: 1.8, 17: -5.0,
    }
    for i in range(1, 29):
        shift = fraud_shifts.get(i, 0.0)
        fraud[f"V{i}"] = rng.normal(shift, 1.5, n_fraud)

    # ── Combine and shuffle ───────────────────
    df = pd.concat(
        [pd.DataFrame(normal), pd.DataFrame(fraud)],
        ignore_index=True,
    ).sample(frac=1, random_state=seed).reset_index(drop=True)

    # Round money columns
    df["Amount"] = df["Amount"].clip(lower=0.01).round(2)

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic transaction data")
    parser.add_argument("--rows",       type=int,   default=10_000, help="Total rows (default: 10000)")
    parser.add_argument("--fraud_rate", type=float, default=0.01,   help="Fraud fraction (default: 0.01)")
    parser.add_argument("--seed",       type=int,   default=42,     help="Random seed (default: 42)")
    parser.add_argument("--output",     default="sample_transactions.csv")
    args = parser.parse_args()

    print(f"Generating {args.rows:,} transactions  (fraud rate={args.fraud_rate*100:.1f}%) ...")
    df = generate_transactions(args.rows, args.fraud_rate, args.seed)

    fraud_count = df["Class"].sum()
    print(f"  Normal transactions : {len(df) - fraud_count:,}")
    print(f"  Fraud transactions  : {fraud_count:,}")
    print(f"  Columns             : {list(df.columns[:5])} ... + V1–V28, Amount, Class")

    df.to_csv(args.output, index=False)
    print(f"\nSaved → {args.output}")
    print("\nNext step:  python agent.py --data sample_transactions.csv")
