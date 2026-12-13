"""Command line: ``python -m promptshield "text"`` or pipe text on stdin."""

import json
import sys

from .guard import Guard


def main() -> None:
    text = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else sys.stdin.read()
    verdict = Guard().check(text)
    print(json.dumps(verdict.to_dict(), ensure_ascii=False))
    sys.exit(2 if verdict.action == "block" else 0)


if __name__ == "__main__":
    main()
