"""Rebuild paper tables, plot, and estimates offline."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from report_analysis import reproduce
from verification import verify_paper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/paper")
    output = parser.parse_args().output.resolve()
    reproduce(output)
    verify_paper(output)


if __name__ == "__main__":
    main()
