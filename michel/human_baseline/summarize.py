"""Turn the human recordings into a row for the results table (same columns as the stage-8 table).

    python -I michel/human_baseline/summarize.py                 # every player
    python -I michel/human_baseline/summarize.py --player michel --csv michel/human_baseline/summary.csv

Score = mean furthest x over ALL games of a level (as for the agents, who are scored on 30 games per level),
plus how many games reached the flag. "New levels" = mean of the per-level means over 2-1, 3-3, 4-2, 5-1,
6-2, 6-4, 7-1 (shown only when all seven were played). Games given up or aborted count with the x they
reached; leave them out only with --drop-gaveup, and say so next to the number.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recording as R  # noqa: E402

REC_DIR = Path(__file__).resolve().parent / "recordings"
COLS = [("1-1", "plain", "1-1"), ("1-1", "dark_sky", "1-1, black sky"), ("1-2", "plain", "1-2"), ("1-3", "plain", "1-3")]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--player", default="")
    p.add_argument("--drop-gaveup", action="store_true")
    p.add_argument("--csv", type=Path, help="also write one row per game here")
    args = p.parse_args()

    root = REC_DIR / args.player if args.player else REC_DIR
    games = defaultdict(list)          # (player, level, look) -> [result]
    rows = []
    for path in sorted(root.rglob("*.json")):
        rec = R.load(path)
        res = rec["result"]
        rows.append({"file": path.name, "player": rec["player"], "level": rec["level"], "look": rec.get("look", "plain"),
                     "pad": rec.get("pad", ""), **{k: v for k, v in res.items()}})
        if args.drop_gaveup and res["end_reason"] in ("gave_up", "aborted"):
            continue
        games[(rec["player"], rec["level"], rec.get("look", "plain"))].append(res)
    if not rows:
        print("no recordings found")
        return 1

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"{len(rows)} games -> {args.csv}")

    def mean_x(rs):
        return sum(r["max_x"] for r in rs) / len(rs)

    print("\nPer level (all games):")
    print("| Player | Level | Look | Games | Mean furthest x | Best | Flags |")
    print("|---|---|---|---|---|---|---|")
    for (pl, lv, look), rs in sorted(games.items()):
        print(f"| {pl} | {lv} | {look} | {len(rs)} | {mean_x(rs):,.0f} | {max(r['max_x'] for r in rs):,} | "
              f"{sum(r['flag_get'] for r in rs)} of {len(rs)} |")

    print("\nRow for the stage-8 table (mean of the furthest x):")
    print("| Agent | 1-1 | 1-1, black sky | 1-2 | 1-3 | New levels | Games |")
    print("|---|---|---|---|---|---|---|")
    for pl in sorted({k[0] for k in games}):
        cells = []
        for lv, look, _ in COLS:
            rs = games.get((pl, lv, look))
            cells.append(f"{mean_x(rs):,.0f}" if rs else "-")
        new = [games.get((pl, lv, "plain")) for lv in R.NEW_LEVELS]
        cells.append(f"{sum(mean_x(rs) for rs in new) / len(new):,.0f}" if all(new) else
                     f"- ({sum(bool(x) for x in new)} of 7 levels)")
        n = sum(len(v) for k, v in games.items() if k[0] == pl)
        print(f"| Human ({pl}) | " + " | ".join(cells) + f" | {n} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
