"""Score predicted views against held-out reference PNG images."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from veriview3d.evaluation import evaluate_directory, evaluate_premultiplied_directory, json_safe_metrics  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reference_dir", type=Path)
    parser.add_argument("prediction_dir", type=Path)
    parser.add_argument("--output", type=Path, help="write the strict-JSON report to a file")
    parser.add_argument("--premultiplied-rgb", action="store_true", help="gsplat RGB is already alpha-weighted")
    args = parser.parse_args()
    evaluator = evaluate_premultiplied_directory if args.premultiplied_rgb else evaluate_directory
    result = json_safe_metrics(evaluator(args.reference_dir, args.prediction_dir))
    payload = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
