"""Manage a private local capture session before reconstruction."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from veriview3d.session_store import CaptureSessionStore  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "data" / "sessions")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("create")
    add = commands.add_parser("add")
    add.add_argument("session_id")
    add.add_argument("photo", type=Path)
    report = commands.add_parser("report")
    report.add_argument("session_id")
    delete = commands.add_parser("delete")
    delete.add_argument("session_id")
    args = parser.parse_args()
    store = CaptureSessionStore(args.root)
    if args.command == "create":
        print(store.create())
    elif args.command == "add":
        print(store.add_photo(args.session_id, args.photo.read_bytes()))
    elif args.command == "report":
        print(json.dumps(store.quality_report(args.session_id), indent=2))
    elif args.command == "delete":
        store.delete(args.session_id)
        print("Deleted capture session")


if __name__ == "__main__":
    main()
