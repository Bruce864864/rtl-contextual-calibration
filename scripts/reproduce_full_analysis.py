"""Recompute and validate the full analysis on stored historical scores."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from extended_analysis import reproduce as reproduce_extended
from historical_analysis import reproduce as reproduce_historical
from report_analysis import reproduce as reproduce_paper
from verification import verify_extended, verify_paper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/full")
    output = parser.parse_args().output.resolve()
    reproduce_paper(output / "paper")
    verify_paper(output / "paper")
    reproduce_extended(output / "extended")
    verify_extended(output / "extended")
    reproduce_historical(output / "historical")


if __name__ == "__main__":
    main()
