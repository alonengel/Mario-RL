"""List the pivotal lines of a late/l30_replay.py output whose greedy action changed (reference -> candidate).
Usage: python work/analysis/lateleft/ll29_l30_changed.py OUTPUT.txt"""
import re
import sys

pat = re.compile(r"\|\s*(\S+)\s*\(\s*[-+0-9.]+\)\s*->\s*(\S+)\s*\(")
n = ch = 0
for line in open(sys.argv[1], encoding="utf-8"):
    m = pat.search(line)
    if m:
        n += 1
        if m.group(1) != m.group(2):
            ch += 1
            print(line.rstrip())
print(f"pivotal lines: {n}, changed: {ch}")
