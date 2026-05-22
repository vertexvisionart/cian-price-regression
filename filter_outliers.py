from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter suspicious apartment price outliers.")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("data/listings.csv"),
        help="Source CSV path.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("data/listings_no_outliers.csv"),
        help="Filtered CSV path.",
    )
    parser.add_argument(
        "--profile",
        choices=["suspicious", "aggressive"],
        default="suspicious",
        help="Filtering profile.",
    )
    return parser.parse_args()


def build_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    ppm = df["price"] / df["area_total"].clip(lower=1)
    return {
        "low_ppm_large_area": (ppm < 30_000) & (df["area_total"] > 80),
        "too_cheap_large_area": (df["price"] < 2_000_000) & (df["area_total"] > 80),
        "extreme_area": df["area_total"] > 400,
        "extreme_ppm": ppm > 3_000_000,
    }


def combine_mask(masks: dict[str, pd.Series], profile: str) -> pd.Series:
    suspicious = (
        masks["low_ppm_large_area"]
        | masks["too_cheap_large_area"]
    )
    if profile == "suspicious":
        return suspicious
    return suspicious | masks["extreme_area"] | masks["extreme_ppm"]


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.data_path)
    masks = build_masks(df)
    outlier_mask = combine_mask(masks, args.profile).fillna(False)
    filtered = df.loc[~outlier_mask].copy()

    print(f"Profile: {args.profile}")
    print(f"Rows before: {len(df)}")
    for name, mask in masks.items():
        print(f"{name}: {int(mask.fillna(False).sum())}")
    print(f"Rows removed by profile: {int(outlier_mask.sum())}")
    print(f"Rows after: {len(filtered)}")

    filtered.to_csv(args.output_path, index=False)
    print(f"Saved filtered dataset to: {args.output_path.resolve()}")


if __name__ == "__main__":
    main()
