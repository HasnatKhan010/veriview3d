"""Command-line capture-quality report for four or five photos."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from veriview3d.capture_quality import assess_photos  # noqa: E402


def main() -> int:
    try:
        report = assess_photos([Path(arg) for arg in sys.argv[1:]])
    except (OSError, ValueError) as exc:
        print(json.dumps({"status": "error", "message": str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
