from __future__ import annotations

import argparse
from pathlib import Path

from tool.modeling import train_and_save_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Path to historical training csv, e.g. with_market_prices.csv")
    parser.add_argument("--outdir", default=str(Path(__file__).resolve().parent), help="Output directory for artifacts")
    args = parser.parse_args()
    metrics = train_and_save_model(args.csv, args.outdir)
    print("Training finished.")
    for k, v in metrics.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
