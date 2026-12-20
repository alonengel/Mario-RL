"""Every random edit of the C1 rounds next to the agent's edit of the same step. Reads the records on `comms`.

    python make_table.py <Mario-RL-comms>/alon/compute/results/to-baruh
"""
import csv
import json
import sys
from pathlib import Path

root, out = Path(sys.argv[1]), Path(__file__).parent
rounds = [("Fable pilot", "2026-12-09_j3-weight-editing")] + \
         [(f"Opus {i}", f"2026-12-11_j3-c1-opus/attempt{i}-a{i + 1}") for i in (1, 2, 3)] + \
         [(f"Fable a{i + 4}", f"2026-12-12_j3-c1-fable/attempt{i}-a{i + 4}") for i in (1, 2, 3)]
rows = []
for name, folder in rounds:
    step3 = root / folder / "step3"
    final_call = json.loads((step3 / "final-agent/summary.json").read_text())["call"]
    for kind in ("scattered", "structured"):
        s = json.loads((step3 / f"random-{kind}/summary.json").read_text())
        for r in s["records"]:
            e = r["edit_size"]
            rows.append({"attempt": name, "kind": kind, "call": r["call"],
                         "agents_final_edit": int(r["call"] == final_call), "kept_as_control": int(r["call"] == s["best_call"]),
                         "weights_changed_7": e["7.weight"]["changed"], "l2_7": round(e["7.weight"]["l2"], 2),
                         "l2_7_bias": round(e["7.bias"]["l2"], 2), "l2_9": round(e["9.weight"]["l2"], 2),
                         "practice_score": r["score"], "decisions_changed": r["action_flips"],
                         "agent_decisions_changed": r["agent_action_flips"]})
with open(out / "random_edits.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
for flag in ("kept_as_control", "agents_final_edit"):
    print(flag)
    for r in rows:
        if r[flag]:
            print("  ", *(r[k] for k in ("attempt", "kind", "call", "weights_changed_7", "l2_7", "practice_score",
                                         "decisions_changed", "agent_decisions_changed")))
