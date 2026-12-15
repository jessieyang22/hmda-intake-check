"""Download the public HMDA inputs for the 2024 filing year.

1. National action-taken totals from the FFIEC HMDA Data Browser aggregation API.
2. The filer list for a seed state (who lent there in 2024).
3. The public Modified LAR (row-level, nationwide) for a fixed random sample of
   those lenders, from the HMDA File API.

All sources are public CFPB/FFIEC endpoints with no login.
"""
import json
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
YEAR = 2024
SEED_STATES = ["CO", "OR", "DE"]
MIN_STATE_APPS = 300          # lender must have at least this many records in a seed state
MAX_STATE_APPS = 5000         # skip the giants (Rocket, UWM, big banks) to keep downloads small
N_LENDERS = 60
SEED = 2024

API = "https://ffiec.cfpb.gov/v2/data-browser-api/view"
MLAR = "https://ffiec.cfpb.gov/file/modifiedLar/year/{year}/institution/{lei}/txt/header"


def get(url, tries=4):
    for i in range(tries):
        try:
            # curl uses the system trust store, which works behind more proxies than Python's
            return subprocess.run(["curl", "-sfL", "--max-time", "600", "-A", "hmda-intake-check/0.1", url],
                                  check=True, capture_output=True).stdout
        except subprocess.CalledProcessError:
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    nat = RAW / f"national_actions_{YEAR}.json"
    if not nat.exists():
        nat.write_bytes(get(f"{API}/nationwide/aggregations?years={YEAR}&actions_taken=1,2,3,4,5,6,7,8"))

    pool = {}
    for st in SEED_STATES:
        f = RAW / f"filers_{st}_{YEAR}.json"
        if not f.exists():
            f.write_bytes(get(f"{API}/filers?years={YEAR}&states={st}"))
        for inst in json.loads(f.read_text())["institutions"]:
            if MIN_STATE_APPS <= inst["count"] <= MAX_STATE_APPS:
                pool[inst["lei"]] = inst["name"]
    leis = sorted(pool)
    random.Random(SEED).shuffle(leis)
    chosen = sorted(leis[:N_LENDERS])
    (RAW / "panel_lenders.json").write_text(json.dumps(
        {"pool_size": len(pool), "seed": SEED, "lenders": {l: pool[l] for l in chosen}}, indent=1))

    mdir = RAW / "mlar"
    mdir.mkdir(exist_ok=True)
    for i, lei in enumerate(chosen, 1):
        out = mdir / f"{lei}.txt"
        if out.exists() and out.stat().st_size > 0:
            continue
        body = get(MLAR.format(year=YEAR, lei=lei))
        out.write_bytes(body)
        print(f"[{i}/{len(chosen)}] {pool[lei][:40]:40s} {len(body)/1e6:6.1f} MB", flush=True)
    print("done", file=sys.stderr)


if __name__ == "__main__":
    main()
