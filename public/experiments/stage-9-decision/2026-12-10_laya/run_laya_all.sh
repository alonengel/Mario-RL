#!/usr/bin/env bash
# Stage 9: Laya picks the buttons (simple7), 1-1 + the 7 test levels, 30 episodes each, stage-8 protocol.
# Crash-safe: one process per level; a level is done only when its summary.json exists. Rerun this file to resume.
cd "/a/courses/reinforcement learning/project/Mario-RL-dm" || exit 1
PY="/a/courses/reinforcement learning/project/venvs/dm/Scripts/python.exe"
OUT=A:/mario-rl/runs/stage-9-decision/laya
for L in 1-1 2-1 3-3 4-2 5-1 6-2 6-4 7-1 1-2 1-3; do
  [ -f "/a/mario-rl/runs/stage-9-decision/laya/$L/summary.json" ] && { echo "skip $L"; continue; }
  rm -rf "/a/mario-rl/runs/stage-9-decision/laya/$L"
  "$PY" -u public/project/scripts/eval_decision_model.py --actions simple7 --decider laya --levels $L --episodes 30 \
     --eval-seed 1000 --eps 0.05 --random-start-max 30 --max-steps-per-episode 2000 --out "$OUT/$L" 2>&1 | grep -v "Fetching\|HF Hub\|RuntimeWarning\|return super" || exit 1
done
echo ALL_DONE
