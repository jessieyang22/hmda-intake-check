"""Fail if any headline number in README.md differs from results/summary.json.

Every headline figure in the README sits right after a hidden HTML comment naming its
path in summary.json (for example the national fallout share follows the marker
national.fallout_pct). This script reads each marker, looks up the path, and checks the
number right after it.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def lookup(d, path):
    for k in path.split("."):
        d = d[k]
    return d


def check(text=None):
    summary = json.loads((ROOT / "results" / "summary.json").read_text())
    if text is None:
        text = (ROOT / "README.md").read_text()
    pairs = re.findall(r"<!--\s*(.+?)\s*-->\s*([0-9][0-9,]*\.?[0-9]*)", text)
    errors = []
    for path, shown in pairs:
        want = lookup(summary, path)
        got = float(shown.replace(",", ""))
        if abs(float(want) - got) > 1e-9:
            errors.append(f"{path}: README shows {shown}, results say {want}")
    return pairs, errors


if __name__ == "__main__":
    pairs, errors = check()
    for e in errors:
        print("MISMATCH", e)
    print(f"checked {len(pairs)} README numbers against results/summary.json, {len(errors)} mismatches")
    sys.exit(1 if errors or not pairs else 0)
