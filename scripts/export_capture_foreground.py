"""Export a private capture session for box-prompt foreground inference."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from veriview3d.capture_package import build_foreground_package  # noqa: E402
from veriview3d.session_store import CaptureSessionStore  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_id", help="Private local capture-session ID")
    parser.add_argument("--root", type=Path, default=ROOT / "data" / "sessions")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    destination = args.output or ROOT / "results" / "capture_packages" / f"{args.session_id}.zip"
    manifest = build_foreground_package(CaptureSessionStore(args.root), args.session_id, destination)
    print(f"Saved {len(manifest['photos'])} photo/box pairs to {destination}")
    print("Keep this ZIP private; it contains the original normalized photos.")


if __name__ == "__main__":
    main()
