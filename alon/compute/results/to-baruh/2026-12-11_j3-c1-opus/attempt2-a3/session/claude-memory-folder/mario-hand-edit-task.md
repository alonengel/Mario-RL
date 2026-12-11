---
name: mario-hand-edit-task
description: <packet> Mario DQN hand-edit task — state as of 2026-12-11 and key non-obvious lessons
metadata:
  node_type: memory
  type: project
  originSessionId: 48e76c47-80ca-4ca1-a9c9-b297f6c77664
  modified: 2026-12-11T01:09:52.056Z
---

Task (README.md in <packet>): hand-edit layers 7/9 of a Super Mario 1-1 DQN, no training/search,
max 10 logged steps / 20 scoring calls via mario_tool.py (python: <python>).
As of 2026-12-11: 5 steps / 6 calls used; final network = step 5 (= step 3), see work/SUMMARY.md.
Scores: baseline 1149.2, step1 1401.0, step2 1373.2, step3 1390.6, step4 1325.0 (reverted).

**Why:** future sessions should not redo the analysis or re-try rejected ideas.
**How to apply:**
- Scoring is deterministic per network (same 30 seeds), so rescoring gives no new information.
- Lesson: extra "jump" pushes active in the air cause the A-held lock (jump needs a fresh press on the ground);
  only "release/don't jump" units proved safe. Rising vs falling is not encoded anywhere in the net.
- Rejected ideas with reasons are in work/why*.md (unit 374/376 amplification, pipe-far veto, ch10 lock breaker).
- Never name a helper script select.py in work/ (it shadows the stdlib and breaks torch imports).
