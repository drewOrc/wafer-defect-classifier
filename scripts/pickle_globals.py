"""List every global a pickle would import, without unpickling it (AC1).

pickletools only parses opcodes; no code in the file runs. Review the list,
then pin it as ALLOWED_GLOBALS in src/wm811k/data.py.
Usage: uv run python -I scripts/pickle_globals.py data/LSWMD.pkl
"""

from __future__ import annotations

import pickletools
import sys
from collections import Counter

STRING_OPS = {"SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "SHORT_BINSTRING", "BINSTRING"}


def pickle_globals(path: str) -> Counter[str]:
    found: Counter[str] = Counter()
    recent: list[str] = []
    with open(path, "rb") as f:
        for op, arg, _ in pickletools.genops(f):
            if op.name == "GLOBAL":
                found[str(arg).replace(" ", ".", 1)] += 1
            elif op.name == "STACK_GLOBAL":
                # Usually the two strings just pushed; memo lookups would hide them.
                label = ".".join(recent[-2:]) if len(recent) >= 2 else "?"
                found[f"{label} (STACK_GLOBAL, check)"] += 1
            if op.name in STRING_OPS:
                recent.append(str(arg))
    return found


if __name__ == "__main__":
    for name, count in sorted(pickle_globals(sys.argv[1]).items()):
        print(f"{count:>9}  {name}")
